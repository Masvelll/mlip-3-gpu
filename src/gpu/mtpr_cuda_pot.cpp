/*   MLIP is a software for Machine Learning Interatomic Potentials.
 *   Released under the BSD 2-Clause License, see the LICENSE file.
 */
#include "mtpr_cuda_pot.h"
#include "../common/comm.h"

#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <climits>
#include <string>
#include <unistd.h>
#include <vector>

MLMTPR_cuda::MLMTPR_cuda(const std::string& fnm, bool fp32, bool sampling)
    : MLMTPR(fnm), fp32_(fp32), sampling_(sampling)
{
    if (fp32) SetInferencePrecision("p32e");   // the CPU evaluator used after a device failure

    // All ranks participate even when only some nodes have usable devices.
    int local_rank = mpi.rank;
#ifdef MLIP_MPI
    MPI_Comm node_comm;
    MPI_Comm_split_type(mpi.comm, MPI_COMM_TYPE_SHARED, mpi.rank, MPI_INFO_NULL, &node_comm);
    MPI_Comm_rank(node_comm, &local_rank);
    MPI_Comm_free(&node_comm);
#endif
    if (mpi.size == 1) {
        const char* vars[] = {"MPI_LOCALRANKID", "OMPI_COMM_WORLD_LOCAL_RANK",
                              "MV2_COMM_WORLD_LOCAL_RANK", "SLURM_LOCALID"};
        for (const char* v : vars)
            if (const char* val = std::getenv(v)) { local_rank = std::atoi(val); break; }
    }

    local_rank_ = local_rank;
    const int ndev = UploadModel();

    char host[64] = {0};
    gethostname(host, sizeof(host) - 1);
    std::string me = "rank " + std::to_string(mpi.rank) + " -> " + host +
                     (dev_ ? ":GPU" + std::to_string(device_) + "/" + std::to_string(ndev) : ":CPU");
#ifdef MLIP_MPI
    char buf[128] = {0};
    std::strncpy(buf, me.c_str(), sizeof(buf) - 1);
    std::vector<char> all(mpi.rank == 0 ? 128 * (size_t)mpi.size : 1);
    MPI_Gather(buf, 128, MPI_CHAR, all.data(), 128, MPI_CHAR, 0, mpi.comm);
    if (mpi.rank == 0) {
        me.clear();
        for (int r = 0; r < mpi.size; r++) me += std::string(r ? ", " : "") + &all[128 * (size_t)r];
    }
#endif
    Message("MLMTPR_cuda: " + me);

    if (const char* c = std::getenv("MLIP_GPU_CHUNKS"))
        chunks_ = std::atoi(c);
    if (const char* t = std::getenv("MLIP_GPU_TIMING"))
        timing_ = std::atoi(t) != 0;
    if (const char* r = std::getenv("MLIP_GPU_LIST_REUSE"))
        list_reuse_ = std::atoi(r) != 0;
}

MLMTPR_cuda::~MLMTPR_cuda()
{
    mtpr_cuda_free(dev_);
}

void MLMTPR_cuda::Load(const std::string& filename)
{
    // Loading a new selection state replaces the coefficients, basis and
    // atom types. Drop the device copy and any cached neighbor lists first.
    mtpr_cuda_free(dev_);
    dev_ = nullptr;
    flat_ = {};
    ltype_map_.clear();
    raw_types_.clear();
    MLMTPR::Load(filename);
    UploadModel();
}

int MLMTPR_cuda::UploadModel()
{
    // Rank placement was resolved at construction. Reloads need no MPI
    // collectives and follow the same local fallback as initial setup.
    int ndev = 0;
    try {
        if (!GetFlatPot(flat_, flat_aib_, flat_ait_, flat_amm_))
            throw MtprCudaError("potential needs the CPU evaluator (magnetic or unsupported radial basis)");
        const cudaError_t e = cudaGetDeviceCount(&ndev);
        if (e != cudaSuccess || ndev == 0)
            throw MtprCudaError(std::string("no CUDA device available: ") + cudaGetErrorString(e));
        device_ = local_rank_ % ndev;
        SelectDevice();
        dev_ = mtpr_cuda_upload(flat_pot(), fp32_, sampling_);
    } catch (const MtprCudaError& e) {
        DisableGpu(e.what());
    } catch (const std::bad_alloc&) {
        DisableGpu("not enough host memory for CUDA setup");
    }
    return ndev;
}

void MLMTPR_cuda::SelectDevice()
{
    const cudaError_t e = cudaSetDevice(device_);
    if (e != cudaSuccess)
        throw MtprCudaError(std::string("cudaSetDevice failed: ") + cudaGetErrorString(e));
}

void MLMTPR_cuda::DisableGpu(const std::string& why)
{
    mtpr_cuda_free(dev_);  // waits for outstanding work; never throws during recovery
    dev_ = nullptr;
    cudaGetLastError();
    std::fprintf(stderr, "WARNING: CUDA inference on rank %d unavailable (%s); using the CPU\n",
                 mpi.rank, why.c_str());
}

void MLMTPR_cuda::CalcEFS(Configuration& cfg)
{
    if (dev_ != nullptr) {
        try {
            SelectDevice();
            ResetEFS(cfg);
            if (cfg.nbh_cutoff != CutOff())
                cfg.InitNbhs(CutOff());
            if (!CalcEFS_positions(cfg)) {
                if (!warned_explicit_)
                    Warning("MLMTPR_cuda: neighbor vectors are not lattice translates of atom positions; "
                            "using the explicit-vector GPU path for such configurations");
                warned_explicit_ = true;
                CalcEFS_explicit(cfg);
            }
            cfg.features["EFS_by"] = "MultiMTP" + std::to_string(alpha_count);
            return;
        } catch (const MtprCudaError& e) {
            DisableGpu(e.what());
        } catch (const std::bad_alloc&) {
            DisableGpu("not enough host memory for CUDA evaluation");
        }
    }
    // CalcEFS resets all outputs, so no partial GPU result can survive a failed batch.
    MLMTPR::CalcEFS(cfg);
}

//! Inverse of a 3x3 matrix (rows = lattice vectors); false if singular.
static bool invert3(const double m[9], double inv[9])
{
    const double c00 = m[4]*m[8] - m[5]*m[7], c01 = m[5]*m[6] - m[3]*m[8], c02 = m[3]*m[7] - m[4]*m[6];
    const double det = m[0]*c00 + m[1]*c01 + m[2]*c02;
    if (std::fabs(det) < 1e-12) return false;
    const double id = 1.0 / det;
    inv[0] = c00 * id; inv[1] = (m[2]*m[7] - m[1]*m[8]) * id; inv[2] = (m[1]*m[5] - m[2]*m[4]) * id;
    inv[3] = c01 * id; inv[4] = (m[0]*m[8] - m[2]*m[6]) * id; inv[5] = (m[2]*m[3] - m[0]*m[5]) * id;
    inv[6] = c02 * id; inv[7] = (m[1]*m[6] - m[0]*m[7]) * id; inv[8] = (m[0]*m[4] - m[1]*m[3]) * id;
    return true;
}

static double wall()
{
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

bool MLMTPR_cuda::CalcEFS_positions(Configuration& cfg)
{
    const double t0 = timing_ ? wall() : 0.0;
    const int nsites = (int)cfg.nbhs.size();
    const int natoms = cfg.size();
    int total = 0;
    for (int s = 0; s < nsites; s++) {
        if (cfg.nbhs[s].count > INT_MAX - total)
            throw MtprCudaError("neighbor count exceeds CUDA index range");
        total += cfg.nbhs[s].count;
    }

    double lat[9], ilat[9];
    for (int a = 0; a < 3; a++)
        for (int b = 0; b < 3; b++) lat[a*3 + b] = cfg.lattice[a][b];
    const bool have_ilat = invert3(lat, ilat);

    MtprCudaHost H = mtpr_cuda_host(dev_, nsites, total, natoms, lat);
    const double t1 = timing_ ? wall() : 0.0;

    // per-atom data
    if (natoms > 0)
        std::memcpy(H.pos, &cfg.pos(0, 0), sizeof(double) * 3 * natoms);
    atype_.resize(natoms);
    raw_types_.clear();
    for (int i = 0; i < natoms; i++) {
        int t = -1;
        for (int k = 0; k < species_count; k++)
            if (atomic_numbers[k] == cfg.type(i)) { t = k; break; }
        atype_[i] = H.atype[i] = t;
    }
    auto check_type = [&](int atom) {
        if (atype_[atom] < 0) {
            mtpr_cuda_cancel(dev_);
            type_from_atomic_number(cfg.type(atom));    // throws the usual MlipException
        }
    };

    const double t2 = timing_ ? wall() : 0.0;
    double t_submit = 0.0;

    // Per-site / per-neighbor data, handing each chunk of sites to the GPU as soon as it
    // is filled (overlaps host filling with H2D + kernel)
    // ~128 sites per chunk, at most 16 chunks (tuned on an A100, 2-16k atoms)
    const int nchunks = std::max(1, std::min(nsites, chunks_ > 0 ? chunks_ : std::min(16, (nsites + 127) / 128)));
    int chunk_b = 0, chunk = 1;
    int chunk_e = (int)((long)nsites * chunk / nchunks);
    const double* pos = H.pos;
    H.off[0] = 0;
    for (int s = 0; s < nsites; s++) {
        const Neighborhood& nb = cfg.nbhs[s];
        const int c = nb.my_ind;
        const int base = H.off[s];
        check_type(c);
        H.center[s] = c;
        H.off[s + 1] = base + nb.count;
        const double* pc = pos + 3 * (size_t)c;
        for (int j = 0; j < nb.count; j++) {
            const int n = nb.inds[j];
            check_type(n);
            H.nbr[base + j] = n;
            const double* pn = pos + 3 * (size_t)n;
            const Vector3& v = nb.vecs[j];
            if (v[0] == pn[0] - pc[0] && v[1] == pn[1] - pc[1] && v[2] == pn[2] - pc[2]) {
                H.shift[base + j] = MTPR_CUDA_SHIFT0;
                continue;
            }
            // periodic image: find the integer lattice shift and verify the device's
            // reconstruction (pn + shift) - pc reproduces the vector
            bool ok = have_ilat;
            int sh[3] = {0, 0, 0};
            if (ok) {
                const double diff[3] = {v[0] - (pn[0] - pc[0]), v[1] - (pn[1] - pc[1]), v[2] - (pn[2] - pc[2])};
                for (int a = 0; a < 3 && ok; a++) {
                    const double f = diff[0]*ilat[a] + diff[1]*ilat[3 + a] + diff[2]*ilat[6 + a];
                    sh[a] = (int)std::lround(f);
                    ok = std::fabs(f - sh[a]) < 1e-6 && std::abs(sh[a]) <= MTPR_CUDA_SHIFT_MAX;
                }
                for (int a = 0; a < 3 && ok; a++) {
                    const double r = (pn[a] + (sh[0]*lat[a] + sh[1]*lat[3 + a] + sh[2]*lat[6 + a])) - pc[a];
                    ok = std::fabs(r - v[a]) <= 1e-10 * (1.0 + std::fabs(v[a]));
                }
            }
            if (!ok) {
                mtpr_cuda_cancel(dev_);
                return false;
            }
            H.shift[base + j] = mtpr_cuda_pack_shift(sh[0], sh[1], sh[2]);
        }
        if (s + 1 == chunk_e) {
            const double ts = timing_ ? wall() : 0.0;
            mtpr_cuda_submit(dev_, chunk_b, chunk_e);
            if (timing_) t_submit += wall() - ts;
            chunk_b = chunk_e;
            chunk_e = (int)((long)nsites * ++chunk / nchunks);
        }
    }

    // Wait for kernels + on-device force/virial scatter (non-magnetic counterpart of
    // AnyLocalMLIP::CalcEFS, basic_mlip.cpp:303-319)
    const double t3 = timing_ ? wall() : 0.0;
    mtpr_cuda_finish(dev_);
    const double t4 = timing_ ? wall() : 0.0;

    const bool site_e = cfg.has_site_energies();
    for (int s = 0; s < nsites; s++) {
        cfg.energy += H.site_e[s];
        if (site_e) cfg.site_energy(cfg.nbhs[s].my_ind) = H.site_e[s];
    }
    for (int i = 0; i < natoms; i++)
        for (int a = 0; a < 3; a++)
            cfg.force(i, a) += H.force[3*i + a];
    for (int a = 0; a < 3; a++)
        for (int b = 0; b < 3; b++)
            cfg.stresses[a][b] += H.virial[a*3 + b];
    if (timing_) {
        const double t5 = wall();
        std::fprintf(stderr, "MLMTPR_cuda timing [ms]: setup %.3f  atoms %.3f  fill %.3f "
                     "(submit %.3f)  wait %.3f  post %.3f  total %.3f\n",
                     1e3*(t1-t0), 1e3*(t2-t1), 1e3*(t3-t2-t_submit), 1e3*t_submit,
                     1e3*(t4-t3), 1e3*(t5-t4), 1e3*(t5-t0));
    }
    return true;
}

bool MLMTPR_cuda::CalcLammps(int inum, int nall, const int* ilist, const int* numneigh,
                             int* const* firstneigh, const double* lattice, double* const* x,
                             const int* types, double** f, double& en, double* stresses,
                             double* site_en, bool list_unchanged, double build_cutoff_sq, bool forces_only,
                             const MtprCudaGrade* grade)
{
    if (dev_ == nullptr) return false;
    try {
        SelectDevice();
        return CalcLammpsGpu(inum, nall, ilist, numneigh, firstneigh, lattice, x,
                             types, f, en, stresses, site_en, list_unchanged && list_reuse_, build_cutoff_sq, forces_only, grade);
    } catch (const MtprCudaError& e) {
        DisableGpu(e.what());
    } catch (const std::bad_alloc&) {
        DisableGpu("not enough host memory for CUDA evaluation");
    }
    // The device path only touches caller outputs after all CUDA operations succeed.
    return false;
}

bool MLMTPR_cuda::CalcLammpsGpu(int inum, int nall, const int* ilist, const int* numneigh,
                             int* const* firstneigh, const double* lattice, double* const* x,
                             const int* types, double** f, double& en, double* stresses,
                             double* site_en, bool list_unchanged, double build_cutoff_sq, bool forces_only,
                             const MtprCudaGrade* grade)
{
    const double t0 = timing_ ? wall() : 0.0;

    // relative types of all local + ghost atoms (LAMMPS types are 1-based)
    std::vector<int>& at = atype_;
    const bool same_types = nall > 0 && (int)at.size() == nall && (int)raw_types_.size() == nall &&
                            std::memcmp(raw_types_.data(), types, sizeof(int) * nall) == 0;
    if (!same_types) raw_types_.clear();
    at.resize(nall);
    for (int i = 0; i < nall && !same_types; i++) {
        const int t = types[i] - 1;
        if (t < 0) return false;
        if (t >= (int)ltype_map_.size()) {
            const int old = (int)ltype_map_.size();
            ltype_map_.resize(t + 1);
            for (int q = old; q <= t; q++) {
                ltype_map_[q] = -1;
                for (int k = 0; k < species_count; k++)
                    if (atomic_numbers[k] == q) { ltype_map_[q] = k; break; }
            }
        }
        if ((at[i] = ltype_map_[t]) < 0) return false;
    }

    if (!same_types) raw_types_.assign(types, types + nall);

    long total = 0;
    if (site_en) forces_only = false;
    const bool device_list = build_cutoff_sq > 0.0;
    if (!device_list)
        for (int ii = 0; ii < inum; ii++) total += numneigh[ilist[ii]];
    if (total > INT_MAX) throw MtprCudaError("neighbor count exceeds CUDA index range");

    MtprCudaHost H = mtpr_cuda_host(dev_, inum, (int)total, nall, lattice, CutOff(),
                                    list_unchanged, build_cutoff_sq, forces_only, grade);
    if (nall > 0) {
        std::memcpy(H.pos, x[0], sizeof(double) * 3 * nall);
        std::memcpy(H.atype, at.data(), sizeof(int) * nall);
    }
    const double t1 = timing_ ? wall() : 0.0;
    double t_submit = 0.0;

    const int automatic = device_list && flat_.ait_count < 4096 ? 1 : std::min(16, (inum + 127) / 128);
    const int nchunks = std::max(1, std::min(inum, chunks_ > 0 ? chunks_ : automatic));
    if (device_list) {
        if (!mtpr_cuda_submit_list(dev_, nchunks)) return false;
        if (timing_) t_submit = wall() - t1;
    } else {
        int chunk_b = 0, chunk = 1;
        int chunk_e = (int)((long)inum * chunk / nchunks);
        if (!H.list_kept) H.off[0] = 0;
        for (int ii = 0; ii < inum; ii++) {
            if (!H.list_kept) {                    // else the list of the previous call is in place
                const int i = ilist[ii];
                const int n = numneigh[i];
                H.center[ii] = i;
                H.off[ii + 1] = H.off[ii] + n;
                std::memcpy(H.nbr + H.off[ii], firstneigh[i], sizeof(int) * n);   // masked on device
            }
            if (ii + 1 == chunk_e) {
                const double ts = timing_ ? wall() : 0.0;
                mtpr_cuda_submit(dev_, chunk_b, chunk_e);
                if (timing_) t_submit += wall() - ts;
                chunk_b = chunk_e;
                chunk_e = (int)((long)inum * ++chunk / nchunks);
            }
        }
    }
    const double t2 = timing_ ? wall() : 0.0;
    mtpr_cuda_finish(dev_);
    const double t3 = timing_ ? wall() : 0.0;

    en = 0.0;
    if (!forces_only)
        for (int ii = 0; ii < inum; ii++) en += H.site_e[ii];
    if (site_en != nullptr)
        for (int ii = 0; ii < inum; ii++) site_en[device_list ? ii : ilist[ii]] = H.site_e[ii];
    // LAMMPS stores per-atom vectors in one block, as the copy of x[0]
    // above already assumes. Add rows one by one for any other layout.
    if (nall > 0 && f[nall-1] == f[0] + 3*(size_t)(nall-1)) {
        double* __restrict__ sum = f[0];
        const double* __restrict__ add = H.force;
        for (size_t i = 0; i < 3*(size_t)nall; i++) sum[i] += add[i];
    } else {
        for (int i = 0; i < nall; i++)
            for (int a = 0; a < 3; a++)
                f[i][a] += H.force[3*i + a];
    }
    if (!forces_only)
        for (int k = 0; k < 9; k++) stresses[k] = H.virial[k];

    if (timing_) {
        const double t4 = wall();
        std::fprintf(stderr, "MLMTPR_cuda lammps timing [ms]: atoms %.3f  fill %.3f (submit %.3f)  "
                     "wait %.3f  post %.3f  total %.3f\n", 1e3*(t1-t0), 1e3*(t2-t1-t_submit),
                     1e3*t_submit, 1e3*(t3-t2), 1e3*(t4-t3), 1e3*(t4-t0));
    }
    return true;
}

void MLMTPR_cuda::CalcEFS_explicit(Configuration& cfg)
{
    const int nsites = (int)cfg.nbhs.size();
    std::vector<int> count(nsites), tc(nsites), off(nsites + 1, 0);
    for (int s = 0; s < nsites; s++) {
        count[s] = cfg.nbhs[s].count;
        off[s + 1] = off[s] + count[s];
    }
    const int total = off[nsites];

    std::vector<double> vx(total), vy(total), vz(total), dists(total);
    std::vector<int> ntype(total);
    for (int s = 0; s < nsites; s++) {
        const Neighborhood& nb = cfg.nbhs[s];
        tc[s] = type_from_atomic_number(nb.my_type);
        const int base = off[s];
        for (int j = 0; j < nb.count; j++) {
            vx[base + j] = nb.vecs[j][0];
            vy[base + j] = nb.vecs[j][1];
            vz[base + j] = nb.vecs[j][2];
            dists[base + j] = nb.dists[j];
            ntype[base + j] = type_from_atomic_number(nb.types[j]);
        }
    }

    std::vector<double> se(nsites), dx(total), dy(total), dz(total);
    mtpr_cuda_eval(dev_, nsites, total, count.data(), tc.data(), off.data(),
                   vx.data(), vy.data(), vz.data(), dists.data(), ntype.data(),
                   se.data(), dx.data(), dy.data(), dz.data());

    // Host scatter (mirror AnyLocalMLIP::CalcEFS, basic_mlip.cpp:303-319), non-magnetic
    const bool site_e = cfg.has_site_energies();
    for (int s = 0; s < nsites; s++) {
        const Neighborhood& nb = cfg.nbhs[s];
        cfg.energy += se[s];
        if (site_e) cfg.site_energy(nb.my_ind) = se[s];

        const int base = off[s];
        for (int j = 0; j < nb.count; j++) {
            const Vector3 d(dx[base + j], dy[base + j], dz[base + j]);
            cfg.force(nb.my_ind)  += d;
            cfg.force(nb.inds[j]) -= d;
            for (int a = 0; a < 3; a++)
                for (int b = 0; b < 3; b++)
                    cfg.stresses[a][b] -= d[a] * nb.vecs[j][b];
        }
    }
}
