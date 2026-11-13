/*   This software is called MLIP for Machine Learning Interatomic Potentials.
 *   MLIP can only be used for non-commercial research and cannot be re-distributed.
 *   See the LICENSE file for details.
 *
 *   GPU parity test against the reference MLMTPR::CalcEFS (general CPU loop), per configuration:
 *     - the CUDA kernel via mtpr_cuda_eval, per-site energies/derivatives scattered on the host
 *       (exactly as basic_mlip.cpp:303-319);
 *     - the production path MLMTPR_cuda::CalcEFS (forces/virial scattered on the device);
 *     - the direct LAMMPS path MLMTPR_cuda::CalcLammps on a full neighbor list as pair_style mlip
 *       passes it: ghost atoms, neighbors out to cutoff + skin, a permuted ilist, special-bond bits.
 *   Energy, forces, stresses and site energies are compared. A non-finite value anywhere, an
 *   invalid tolerance or a dataset without atoms fails the test.
 *
 *   Usage:  parity_test_gpu <potential> <configs> [tol] [fp32|fp32cpu]
 *   fp32: the GPU paths run with precision fp32 (still against the FP64 CPU loop: give a tolerance
 *   for the FP32 errors). fp32cpu: the same against the CPU evaluator in the same precision.
 */
#include "mtpr_flat.h"        // MLMTPR_flat -> flat_pot() tables + type mapping
#include "mtpr_cuda.h"
#include "mtpr_cuda_pot.h"   // production path: MLMTPR_cuda::CalcEFS (device scatter)
#include "../configuration.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <string>
#include <vector>

//! Running max of deviations; NaN (and NaN from then on) once a deviation is not finite.
static void upd(double& worst, double dev)
{
    worst = std::isfinite(dev) ? std::max(worst, dev) : NAN;
}

//! Energy, forces, stresses and site energies (by atom) of one evaluation.
struct EFS
{
    double energy = NAN;
    std::vector<Vector3> force;
    double stress[3][3];
    std::vector<double> site;
};

//! Max deviations of a path from the reference.
struct Dev
{
    double e = 0, f = 0, s = 0, se = 0;
    double worst() const { double w = 0; upd(w, e); upd(w, f); upd(w, s); upd(w, se); return w; }
};

static void compare(Dev& d, const Configuration& a, const EFS& r)
{
    upd(d.e, std::fabs(r.energy - a.energy));
    for (int i = 0; i < a.size(); i++) {
        for (int k = 0; k < 3; k++) upd(d.f, std::fabs(r.force[i][k] - a.force(i, k)));
        upd(d.se, std::fabs(r.site[i] - a.site_energy(i)));
    }
    for (int p = 0; p < 3; p++)
        for (int q = 0; q < 3; q++) upd(d.s, std::fabs(r.stress[p][q] - a.stresses[p][q]));
}

//! Full neighbor list of a configuration as pair_style mlip hands it to MLIP: local atoms
//! 0..n-1, then their periodic images (ghosts); neighbors out to rcut (cutoff + skin; the GPU
//! path filters by the cutoff); ilist a permutation of the local atoms that keeps nearby
//! indices together (reversed, shuffled within groups of 16), so chunks of consecutive sites
//! stay local as in LAMMPS; a special-bond bit on every fifth neighbor index (MLIP masks it).
struct LammpsList
{
    int inum = 0, nall = 0;
    std::vector<int> ilist, numneigh, type, owner;    // owner: local atom an atom is an image of
    std::vector<std::vector<int>> nbr;
    std::vector<int*> firstneigh;
    std::vector<double> xbuf;
    std::vector<double*> x;
    double lattice[9];

    LammpsList(const Configuration& cfg, double rcut, unsigned seed)
    {
        const int n = cfg.size();
        inum = n;
        for (int a = 0; a < 3; a++)
            for (int b = 0; b < 3; b++) lattice[3*a + b] = cfg.lattice[a][b];

        // images out to rcut along each lattice vector (plane spacing = volume / |u x v|)
        int rep[3] = {0, 0, 0};
        const double vol = std::fabs(cfg.lattice.det());
        if (vol > 1e-9)
            for (int a = 0; a < 3; a++) {
                const double* u = lattice + 3*((a + 1) % 3);
                const double* v = lattice + 3*((a + 2) % 3);
                const double cx = u[1]*v[2] - u[2]*v[1], cy = u[2]*v[0] - u[0]*v[2], cz = u[0]*v[1] - u[1]*v[0];
                rep[a] = (int)std::ceil(rcut * std::sqrt(cx*cx + cy*cy + cz*cz) / vol);
            }
        auto add = [&](int j, int s0, int s1, int s2) {
            for (int a = 0; a < 3; a++)
                xbuf.push_back(cfg.pos(j, a) + s0*lattice[a] + s1*lattice[3 + a] + s2*lattice[6 + a]);
            type.push_back(cfg.type(j) + 1);                // LAMMPS types are 1-based
            owner.push_back(j);
        };
        for (int j = 0; j < n; j++) add(j, 0, 0, 0);
        for (int s0 = -rep[0]; s0 <= rep[0]; s0++)
            for (int s1 = -rep[1]; s1 <= rep[1]; s1++)
                for (int s2 = -rep[2]; s2 <= rep[2]; s2++)
                    if (s0 != 0 || s1 != 0 || s2 != 0)
                        for (int j = 0; j < n; j++) add(j, s0, s1, s2);
        nall = (int)owner.size();
        x.resize(nall);
        for (int k = 0; k < nall; k++) x[k] = &xbuf[3 * (size_t)k];

        nbr.resize(n);
        numneigh.resize(n);
        firstneigh.resize(n);
        for (int i = 0; i < n; i++) {
            for (int k = 0; k < nall; k++) {
                const double dx = x[k][0] - x[i][0], dy = x[k][1] - x[i][1], dz = x[k][2] - x[i][2];
                if (k != i && dx*dx + dy*dy + dz*dz < rcut * rcut)
                    nbr[i].push_back(nbr[i].size() % 5 == 4 ? (k | (1 << 30)) : k);
            }
            numneigh[i] = (int)nbr[i].size();
            firstneigh[i] = nbr[i].data();
        }
        ilist.resize(n);
        std::iota(ilist.rbegin(), ilist.rend(), 0);
        std::mt19937 rng(seed);
        for (int g = 0; g < n; g += 16)
            std::shuffle(ilist.begin() + g, ilist.begin() + std::min(n, g + 16), rng);
    }
};

int main(int argc, char** argv)
{
    if (argc < 3) { std::printf("usage: %s <potential> <configs> [tol] [fp32|fp32cpu]\n", argv[0]); return 2; }
    const std::string prec = argc > 4 ? argv[4] : "";
    if (!prec.empty() && prec != "fp32" && prec != "fp32cpu") {
        std::printf("unknown precision \"%s\": fp32 or fp32cpu\n", argv[4]);
        return 2;
    }
    const bool fp32 = !prec.empty();
    const std::string pot_fnm = argv[1], cfg_fnm = argv[2];
    double tol = 1e-9;
    if (argc > 3) {
        char* end = nullptr;
        tol = std::strtod(argv[3], &end);
        if (end == argv[3] || *end != '\0' || !std::isfinite(tol) || !(tol > 0.0)) {
            std::printf("invalid tolerance \"%s\": need a finite number > 0\n", argv[3]);
            return 2;
        }
    }

    MLMTPR      ref(pot_fnm);
    if (prec == "fp32cpu") ref.SetInferencePrecision("p32e");   // the CPU evaluator in FP32
    else ref.fast_site_energy = false;         // general CPU loop as the ground truth
    MLMTPR_flat flat(pot_fnm);                 // only for flat tables + type_from_atomic_number
    MtprCudaPot* gpu = mtpr_cuda_upload(flat.flat_pot(), fp32);
    MLMTPR_cuda  prod(pot_fnm, fp32);
    const double cutoff = flat.CutOff(), skin = 1.0;

    std::vector<Configuration> cfgs = LoadCfgs(cfg_fnm);
    long natoms = 0;
    for (const Configuration& c : cfgs) natoms += c.size();
    std::printf("Loaded %zu configuration(s), %ld atoms; running CUDA kernel...\n", cfgs.size(), natoms);
    if (natoms == 0) {
        std::printf("GPU PARITY FAIL  (no atoms to compare)\n");
        return 1;
    }

    Dev kern, cefs, lmp;                       // mtpr_cuda_eval, CalcEFS, CalcLammps
    double max_e_rel = 0;

    for (size_t ic = 0; ic < cfgs.size(); ic++) {
        const int n = cfgs[ic].size();
        Configuration a = cfgs[ic];
        a.has_site_energies(true);
        for (int i = 0; i < n; i++) a.site_energy(i) = NAN;     // unwritten entries fail
        ref.CalcEFS(a);                        // ground truth

        Configuration b = cfgs[ic];
        b.InitNbhs(cutoff);
        const int nsites = (int)b.nbhs.size();

        // Build CSR SoA batch
        std::vector<int> count(nsites), tc(nsites), off(nsites + 1, 0);
        for (int s = 0; s < nsites; s++) { count[s] = b.nbhs[s].count; off[s+1] = off[s] + count[s]; }
        const int total = off[nsites];

        std::vector<double> vx(total), vy(total), vz(total), dists(total);
        std::vector<int>    ntype(total);
        for (int s = 0; s < nsites; s++) {
            const Neighborhood& nb = b.nbhs[s];
            tc[s] = flat.type_from_atomic_number(nb.my_type);
            int base = off[s];
            for (int j = 0; j < nb.count; j++) {
                vx[base+j] = nb.vecs[j][0]; vy[base+j] = nb.vecs[j][1]; vz[base+j] = nb.vecs[j][2];
                dists[base+j] = nb.dists[j];
                ntype[base+j] = flat.type_from_atomic_number(nb.types[j]);
            }
        }

        std::vector<double> se(nsites), dx(total), dy(total), dz(total);
        mtpr_cuda_eval(gpu, nsites, total, count.data(), tc.data(), off.data(),
                       vx.data(), vy.data(), vz.data(), dists.data(), ntype.data(),
                       se.data(), dx.data(), dy.data(), dz.data());

        // Host scatter (mirror basic_mlip.cpp:303-319), non-magnetic
        EFS r;
        r.energy = 0.0;
        r.force.assign(n, Vector3(0,0,0));
        r.site.assign(n, NAN);
        for (int p = 0; p < 3; p++) for (int q = 0; q < 3; q++) r.stress[p][q] = 0.0;
        for (int s = 0; s < nsites; s++) {
            const Neighborhood& nb = b.nbhs[s];
            r.energy += se[s];
            r.site[nb.my_ind] = se[s];
            int base = off[s];
            for (int j = 0; j < nb.count; j++) {
                Vector3 d(dx[base+j], dy[base+j], dz[base+j]);
                r.force[nb.my_ind]  += d;
                r.force[nb.inds[j]] -= d;
                for (int p = 0; p < 3; p++)
                    for (int q = 0; q < 3; q++)
                        r.stress[p][q] -= d[p] * nb.vecs[j][q];
            }
        }
        compare(kern, a, r);
        upd(max_e_rel, std::fabs(r.energy - a.energy) / (std::fabs(a.energy) + 1e-300));

        // production path
        Configuration c = cfgs[ic];
        c.has_site_energies(true);
        for (int i = 0; i < n; i++) c.site_energy(i) = NAN;
        prod.CalcEFS(c);
        EFS rc;
        rc.energy = c.energy;
        rc.force.resize(n);
        rc.site.resize(n);
        for (int i = 0; i < n; i++) { rc.force[i] = c.force(i); rc.site[i] = c.site_energy(i); }
        for (int p = 0; p < 3; p++) for (int q = 0; q < 3; q++) rc.stress[p][q] = c.stresses[p][q];
        compare(cefs, a, rc);

        // direct LAMMPS path; ghost forces are folded onto their local atoms as LAMMPS does
        LammpsList L(cfgs[ic], cutoff + skin, 1234u + (unsigned)ic);
        std::vector<double> fbuf(3 * (size_t)L.nall, 0.0), site_en(L.nall, NAN);
        std::vector<double*> f(L.nall);
        for (int k = 0; k < L.nall; k++) f[k] = &fbuf[3 * (size_t)k];
        double en = NAN, vir[9];
        std::fill(vir, vir + 9, NAN);
        if (!prod.CalcLammps(L.inum, L.nall, L.ilist.data(), L.numneigh.data(), L.firstneigh.data(),
                             L.lattice, L.x.data(), L.type.data(), f.data(), en, vir, site_en.data()))
            en = NAN;
        EFS rl;
        rl.energy = en;
        rl.force.assign(n, Vector3(0,0,0));
        for (int k = 0; k < L.nall; k++) rl.force[L.owner[k]] += Vector3(f[k][0], f[k][1], f[k][2]);
        rl.site.assign(site_en.begin(), site_en.begin() + n);
        for (int p = 0; p < 3; p++) for (int q = 0; q < 3; q++) rl.stress[p][q] = vir[3*p + q];
        compare(lmp, a, rl);

        // the same list with moved atoms, as between two neighbor list builds: keeping the
        // list on the device (list_unchanged) must give what sending it again gives
        for (int k = 0; k < L.nall; k++)
            for (int q = 0; q < 3; q++) L.x[k][q] += 0.01 * std::sin(1.0 + 3 * L.owner[k] + q);
        EFS rm[2];
        for (int keep = 0; keep < 2; keep++) {
            std::fill(fbuf.begin(), fbuf.end(), 0.0);
            std::fill(site_en.begin(), site_en.end(), NAN);
            en = NAN;
            std::fill(vir, vir + 9, NAN);
            if (!prod.CalcLammps(L.inum, L.nall, L.ilist.data(), L.numneigh.data(), L.firstneigh.data(),
                                 L.lattice, L.x.data(), L.type.data(), f.data(), en, vir, site_en.data(),
                                 keep != 0))
                en = NAN;
            rm[keep].energy = en;
            rm[keep].force.assign(n, Vector3(0,0,0));
            for (int k = 0; k < L.nall; k++) rm[keep].force[L.owner[k]] += Vector3(f[k][0], f[k][1], f[k][2]);
            rm[keep].site.assign(site_en.begin(), site_en.begin() + n);
            for (int p = 0; p < 3; p++) for (int q = 0; q < 3; q++) rm[keep].stress[p][q] = vir[3*p + q];
        }
        upd(lmp.e, std::fabs(rm[1].energy - rm[0].energy));
        for (int i = 0; i < n; i++) {
            for (int q = 0; q < 3; q++) upd(lmp.f, std::fabs(rm[1].force[i][q] - rm[0].force[i][q]));
            upd(lmp.se, std::fabs(rm[1].site[i] - rm[0].site[i]));
        }
        for (int p = 0; p < 3; p++)
            for (int q = 0; q < 3; q++) upd(lmp.s, std::fabs(rm[1].stress[p][q] - rm[0].stress[p][q]));
    }

    mtpr_cuda_free(gpu);

    std::printf("max |dE|            = %.3e   (max rel = %.3e)\n", kern.e, max_e_rel);
    std::printf("max |dF component|  = %.3e\n", kern.f);
    std::printf("max |dStress comp.| = %.3e\n", kern.s);
    std::printf("max |dSiteE|        = %.3e\n", kern.se);
    std::printf("CalcEFS path: max |dE| = %.3e, max |dF| = %.3e, max |dS| = %.3e, max |dSiteE| = %.3e\n",
                cefs.e, cefs.f, cefs.s, cefs.se);
    std::printf("LAMMPS path:  max |dE| = %.3e, max |dF| = %.3e, max |dS| = %.3e, max |dSiteE| = %.3e\n",
                lmp.e, lmp.f, lmp.s, lmp.se);
    double worst = kern.worst();
    upd(worst, cefs.worst());
    upd(worst, lmp.worst());
    const bool pass = worst <= tol;            // false for NaN
    std::printf("%s  (worst %.3e, tol %.1e)\n", pass ? "GPU PARITY PASS" : "GPU PARITY FAIL", worst, tol);
    return pass ? 0 : 1;
}
