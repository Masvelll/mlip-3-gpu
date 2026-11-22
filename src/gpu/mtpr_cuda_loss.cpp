/*   This software is called MLIP for Machine Learning Interatomic Potentials.
 *   MLIP can only be used for non-commercial research and cannot be re-distributed.
 *   See the LICENSE file for details.
 */
#include "mtpr_cuda_loss.h"
#include "mtpr_cuda_train.h"
#include "mtpr_cuda_train_limits.h"

#include <cuda_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <stdexcept>
#include <climits>
#include <unistd.h>

static double wall()
{
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

#ifdef MLIP_MPI
//! Concatenation of the ranks' arrays on rank 0 of comm (in rank order); counts[r] = size on rank r.
template <class T>
static bool gather_to_leader(const std::vector<T>& mine, std::vector<T>& all, const std::vector<int>& counts,
                             MPI_Datatype type, MPI_Comm comm)
{
    int rank = 0;
    MPI_Comm_rank(comm, &rank);
    std::vector<int> displs(counts.size());
    int tot = 0;
    for (size_t r = 0; r < counts.size(); r++) { displs[r] = tot; tot += counts[r]; }
    int ok = 1;
    if (rank == 0) {
        try { all.resize(tot); }
        catch (const std::exception&) { ok = 0; }
    }
    MPI_Bcast(&ok, 1, MPI_INT, 0, comm);
    if (!ok) return false;
    MPI_Gatherv(const_cast<T*>(mine.data()), (int)mine.size(), type, all.data(),
                const_cast<int*>(counts.data()), displs.data(), type, 0, comm);
    return true;
}
#endif

//! Fingerprint of what the GPU copy of this rank's configurations is built from: per configuration
//! its size, lattice, neighborhood cutoff, atom types and positions, and the number of its
//! neighborhoods including every uploaded neighbor field (FNV-1a over 64-bit words).
static uint64_t set_fingerprint(const std::vector<Configuration>& set)
{
    uint64_t h = 1469598103934665603ULL;
    auto mix = [&h](uint64_t v) { h = (h ^ v) * 1099511628211ULL; };
    auto mixd = [&mix](double d) { uint64_t u; std::memcpy(&u, &d, sizeof(u)); mix(u); };
    for (const Configuration& c : set) {
        mix((uint64_t)c.size());
        mixd(c.nbh_cutoff);
        for (int a = 0; a < 3; a++)
            for (int b = 0; b < 3; b++) mixd(c.lattice[a][b]);
        for (int i = 0; i < c.size(); i++) {
            mix((uint64_t)(int64_t)c.type(i));
            for (int a = 0; a < 3; a++) mixd(c.pos(i, a));
        }
        mix((uint64_t)c.nbhs.size());
        for (const Neighborhood& nbh : c.nbhs) {
            mix((uint64_t)nbh.count);
            mix((uint64_t)(int64_t)nbh.my_ind);
            mix((uint64_t)(int64_t)nbh.my_type);
            for (int j = 0; j < nbh.count; j++) {
                mix((uint64_t)(int64_t)nbh.inds[j]);
                mix((uint64_t)(int64_t)nbh.types[j]);
                for (int a = 0; a < 3; a++) mixd(nbh.vecs[j][a]);
                mixd(nbh.dists[j]);
            }
        }
    }
    return h;
}

MtprCudaLoss::MtprCudaLoss()
{
    if (const char* t = std::getenv("MLIP_GPU_TRAIN_TIMING"))
        timing_ = std::atoi(t) != 0;
    if (const char* t = std::getenv("MLIP_GPU_TRAIN_SETCHECK"))
        always_check_set_ = std::atoi(t) != 0;
}

MtprCudaLoss::~MtprCudaLoss()
{
    mtpr_train_free(dev_);
#ifdef MLIP_MPI
    if (groups_)
        MPI_Comm_free(&gcomm_);
#endif
}

// One group per GPU of the node: node-local rank % GPUs; the group's first rank is its leader.
void MtprCudaLoss::InitGroups()
{
    int lrank = 0;
#ifdef MLIP_MPI
    MPI_Comm node;
    MPI_Comm_split_type(mpi.comm, MPI_COMM_TYPE_SHARED, mpi.rank, MPI_INFO_NULL, &node);
    MPI_Comm_rank(node, &lrank);
#endif
    if (lrank == 0 && cudaGetDeviceCount(&ndev_) != cudaSuccess) {
        ndev_ = 0;
        cudaGetLastError();
    }
#ifdef MLIP_MPI
    MPI_Bcast(&ndev_, 1, MPI_INT, 0, node);
    gpu_ = ndev_ > 0 ? lrank % ndev_ : 0;
    MPI_Comm_split(node, gpu_, lrank, &gcomm_);
    MPI_Comm_rank(gcomm_, &grank_);
    MPI_Comm_size(gcomm_, &gsize_);
    MPI_Comm_free(&node);
#endif
    groups_ = true;
}

// Publish the outcome before any dependent collective or accumulation. A failure disables
// only this group; the caller recomputes this group's local contributions on the CPU.
bool MtprCudaLoss::Finish(int ok, const std::string& why)
{
#ifdef MLIP_MPI
    MPI_Bcast(&ok, 1, MPI_INT, 0, gcomm_);
#endif
    if (!ok) {
        active_ = false;
        slae_ = false;
        if (grank_ == 0) {
            std::fprintf(stderr, "WARNING: GPU training on GPU%d failed (%s); its configurations are evaluated on the CPU\n",
                         gpu_, why.c_str());
            mtpr_train_free(dev_);
            dev_ = nullptr;
            cudaGetLastError();
        }
    }
    return ok != 0;
}

bool MtprCudaLoss::Prepare(MLMTPR& pot, std::vector<Configuration>& set, bool set_unchanged)
{
    const double t_in = timing_ ? wall() : 0.0;
    if (!groups_)
        InitGroups();

    // the same answer on every rank: the potential is the same everywhere
    if (!pot.GetFlatPot(P_, aib_, ait_, amm_)) {
        if (!reported_)
            Message("GPU training supports only non-magnetic MTP with the RBChebyshev[_repuls] radial "
                    "basis; training on the CPU");
        reported_ = true;
        return false;
    }

    // Tables and the atomic-number mapping can change without changing their sizes (e.g.
    // loading another potential into the same object). They determine uploaded graph/type data.
    uint64_t pot_fp = 1469598103934665603ULL;
    auto mix_table = [&pot_fp](const std::vector<int>& v) {
        for (int x : v) pot_fp = (pot_fp ^ (uint64_t)(int64_t)x) * 1099511628211ULL;
    };
    mix_table(aib_); mix_table(ait_); mix_table(amm_); mix_table(pot.atomic_numbers);

    int changed = !set_up_ || fp32_ != fp32_set_ || pot_fp != pot_fp_ || set.data() != set_ptr_ ||
                  set.size() != set_size_ ||
                  ((!set_unchanged || always_check_set_) && set_fingerprint(set) != set_fp_) ||
                  P_.Rsize != Pset_.Rsize || P_.C != Pset_.C || P_.K != Pset_.K || P_.R != Pset_.R ||
                  P_.aib_count != Pset_.aib_count || P_.ait_count != Pset_.ait_count ||
                  P_.alpha_scalar_moments != Pset_.alpha_scalar_moments ||
                  P_.alpha_moments_count != Pset_.alpha_moments_count || P_.max_aib_pow != Pset_.max_aib_pow ||
                  P_.repuls != Pset_.repuls || P_.rb_max != Pset_.rb_max;
#ifdef MLIP_MPI
    int any = 0;
    MPI_Allreduce(&changed, &any, 1, MPI_INT, MPI_MAX, mpi.comm);
    changed = any;
#endif
    if (changed) {
        Setup(pot, set);
        set_fp_ = set_fingerprint(set);     // after Setup, which may rebuild neighborhoods
        pot_fp_ = pot_fp;
    }
    if (!active_)
        return false;

    if (timing_) { t0_ = wall(); t_prep_ = t0_ - t_in; }
    int ok = 1;
    std::string why;
    if (grank_ == 0) {
        try {
            if (!mtpr_train_set_coeffs(dev_, P_)) {
                ok = 0;
                why = "potential structure changed without a new setup";
            }
        } catch (const std::exception& e) { ok = 0; why = e.what(); }
    }
    return Finish(ok, why);
}

// Gathers the group's configurations to the leader and uploads them; collective over mpi.comm.
void MtprCudaLoss::Setup(MLMTPR& pot, std::vector<Configuration>& set)
{
    set_up_ = true;
    fp32_set_ = fp32_;
    set_ptr_ = set.data();
    set_size_ = set.size();
    Pset_ = P_;
    // Release the old set even when packing/count checks below reject its replacement.
    if (grank_ == 0) { mtpr_train_free(dev_); dev_ = nullptr; }

    int pack_ok = 1;
    std::string why;
    size_t nc = 0, ns = 0, nn = 0, nx = 0;
    // Check every count before multiplying or narrowing to MPI's signed int. The group
    // totals are checked separately before the first Gatherv.
    try {
        if (set.size() > (size_t)INT_MAX) pack_ok = 0;
        for (Configuration& cfg : set) {
            if (cfg.nbh_cutoff != pot.CutOff()) cfg.InitNbhs(pot.CutOff());
            if (cfg.nbhs.empty()) continue;
            if (cfg.nbhs.size() != (size_t)cfg.size()) { pack_ok = 0; break; }
            std::vector<bool> seen(cfg.size(), false);
            nc++; ns += cfg.nbhs.size(); nx += 10 + 3 * (size_t)cfg.size();
            if (!mtpr_train_counts_fit(nc, ns, nn, nx, 2 * nx)) { pack_ok = 0; break; }
            for (const Neighborhood& nbh : cfg.nbhs) {
                if (nbh.count < 0 || nbh.my_ind < 0 || nbh.my_ind >= cfg.size() ||
                    pot.type_from_atomic_number(nbh.my_type) < 0) { pack_ok = 0; break; }
                if (seen[nbh.my_ind]) { pack_ok = 0; break; }
                seen[nbh.my_ind] = true;
                nn += (size_t)nbh.count;
                if (!mtpr_train_counts_fit(nc, ns, nn, nx, 2 * nx)) { pack_ok = 0; break; }
                for (int j = 0; j < nbh.count; j++)
                    if (nbh.inds[j] < 0 || nbh.inds[j] >= cfg.size() ||
                        pot.type_from_atomic_number(nbh.types[j]) < 0) { pack_ok = 0; break; }
            }
            if (!pack_ok) break;
        }
        if (!pack_ok) why = "training set exceeds integer count limits or has unsupported atom indices/types";
    } catch (const std::exception& e) { pack_ok = 0; why = e.what(); }
      catch (const MlipException& e) { pack_ok = 0; why = e.What(); }

    // this rank's configurations (those with neighborhoods, as AddLossGrad) in a flat layout
    local_.clear();
    computed_.clear();
    xoff_.clear();
    soff_.clear();
    std::vector<int> c_natoms, c_nsites, s_center, s_type, s_count, n_atom, n_type;
    std::vector<double> n_vec;                          // x, y, z, distance
    int xlen = 0, slen = 0;
    try {
    if (pack_ok) for (int i = 0; i < (int)set.size(); i++) {
        Configuration& cfg = set[i];
        if (cfg.nbh_cutoff != pot.CutOff())
            cfg.InitNbhs(pot.CutOff());
        if (cfg.nbhs.size() == 0)
            continue;
        local_.push_back(i);
        c_natoms.push_back(cfg.size());
        c_nsites.push_back((int)cfg.nbhs.size());
        for (const Neighborhood& nbh : cfg.nbhs) {
            s_center.push_back(nbh.my_ind);
            s_type.push_back(pot.type_from_atomic_number(nbh.my_type));
            s_count.push_back(nbh.count);
            for (int j = 0; j < nbh.count; j++) {
                n_atom.push_back(nbh.inds[j]);
                n_type.push_back(pot.type_from_atomic_number(nbh.types[j]));
                for (int a = 0; a < 3; a++) n_vec.push_back(nbh.vecs[j][a]);
                n_vec.push_back(nbh.dists[j]);
            }
        }
        // the copy that holds the computed energy, forces and stresses (the loss code reads only
        // the number of its neighborhoods, so their contents are dropped)
        computed_.push_back(cfg);
        Configuration& c = computed_.back();
        for (Neighborhood& nbh : c.nbhs) {
            std::vector<int>().swap(nbh.inds);
            std::vector<Vector3>().swap(nbh.vecs);
            std::vector<double>().swap(nbh.dists);
            std::vector<int>().swap(nbh.types);
        }
        c.has_energy(true);
        c.has_forces(true);
        c.has_stresses(true);
        xoff_.push_back(xlen);
        xlen += 10 + 3 * cfg.size();
        soff_.push_back(slen);
        slen += 2 * (10 + 3 * cfg.size());
    }
    if (pack_ok) {
        xbuf_.assign(xlen, 0.0);
        sbuf_.assign(slen, 0.0);
    }
    } catch (const std::exception& e) { pack_ok = 0; why = e.what(); }
      catch (const MlipException& e) { pack_ok = 0; why = e.What(); }
#ifdef MLIP_MPI
    int all_pack_ok = 0;
    MPI_Allreduce(&pack_ok, &all_pack_ok, 1, MPI_INT, MPI_MIN, gcomm_);
    pack_ok = all_pack_ok;
#endif
    if (!pack_ok && why.empty()) why = "a rank cannot pack its GPU training set";

    // gather to the leader (not on nodes without a GPU: the same answer in the whole group)
    const bool leader = grank_ == 0;
    int ok = 0;
    slae_ = false;
    if (ndev_ > 0 && pack_ok) {
        int cnt[5] = {(int)c_natoms.size(), (int)s_center.size(), (int)n_atom.size(), xlen, slen};
        std::vector<int> all(5 * (size_t)gsize_);
#ifdef MLIP_MPI
        MPI_Gather(cnt, 5, MPI_INT, all.data(), 5, MPI_INT, 0, gcomm_);
#else
        for (int k = 0; k < 5; k++) all[k] = cnt[k];
#endif
        int counts_ok = 1;
        if (leader) {
            size_t totals[5] = {};
            for (int r = 0; r < gsize_; r++)
                for (int k = 0; k < 5; k++) totals[k] += (size_t)all[5*r + k];
            counts_ok = mtpr_train_counts_fit(totals[0], totals[1], totals[2], totals[3], totals[4]);
        }
#ifdef MLIP_MPI
        MPI_Bcast(&counts_ok, 1, MPI_INT, 0, gcomm_);
#endif
        if (!counts_ok) why = "GPU group exceeds MPI integer count limits";
        if (counts_ok) {
        std::vector<int> g_natoms, g_nsites, g_center, g_type, g_count, g_atom, g_ntype;
        std::vector<double> g_vec;
#ifdef MLIP_MPI
        std::vector<int> nc(gsize_), ns(gsize_), nn(gsize_), nv(gsize_);
        for (int r = 0; r < gsize_; r++) {
            nc[r] = all[5*r]; ns[r] = all[5*r + 1]; nn[r] = all[5*r + 2]; nv[r] = 4 * all[5*r + 2];
        }
        counts_ok = gather_to_leader(c_natoms, g_natoms, nc, MPI_INT, gcomm_) &&
                    gather_to_leader(c_nsites, g_nsites, nc, MPI_INT, gcomm_) &&
                    gather_to_leader(s_center, g_center, ns, MPI_INT, gcomm_) &&
                    gather_to_leader(s_type, g_type, ns, MPI_INT, gcomm_) &&
                    gather_to_leader(s_count, g_count, ns, MPI_INT, gcomm_) &&
                    gather_to_leader(n_atom, g_atom, nn, MPI_INT, gcomm_) &&
                    gather_to_leader(n_type, g_ntype, nn, MPI_INT, gcomm_) &&
                    gather_to_leader(n_vec, g_vec, nv, MPI_DOUBLE, gcomm_);
        if (!counts_ok) why = "host memory allocation failed while gathering the GPU training set";
#else
        g_natoms = c_natoms; g_nsites = c_nsites; g_center = s_center; g_type = s_type; g_count = s_count;
        g_atom = n_atom; g_ntype = n_type; g_vec = n_vec;
#endif

        if (leader && counts_ok) {
          try {
            xcount_.resize(gsize_);
            xdispl_.resize(gsize_);
            int tot = 0;
            for (int r = 0; r < gsize_; r++) { xcount_[r] = all[5*r + 3]; xdispl_[r] = tot; tot += xcount_[r]; }
            gbuf_.assign(tot, 0.0);
            scount_.resize(gsize_);
            sdispl_.resize(gsize_);
            tot = 0;
            for (int r = 0; r < gsize_; r++) { scount_[r] = all[5*r + 4]; sdispl_[r] = tot; tot += scount_[r]; }
            gsbuf_.assign(tot, 0.0);

            // the group's set: atom indices over the group, the sites of a configuration contiguous
            const int ncfg = (int)g_natoms.size(), nsites = (int)g_center.size(), nnbrs = (int)g_atom.size();
            std::vector<int> atom_off(ncfg + 1, 0), site_off(nsites + 1, 0), site_center(nsites), site_cfg(nsites), nbr_atom(nnbrs);
            for (int c = 0; c < ncfg; c++) atom_off[c + 1] = atom_off[c] + g_natoms[c];
            std::vector<double> vx(nnbrs), vy(nnbrs), vz(nnbrs), dist(nnbrs);
            for (int e = 0; e < nnbrs; e++) {
                vx[e] = g_vec[4*(size_t)e]; vy[e] = g_vec[4*(size_t)e + 1]; vz[e] = g_vec[4*(size_t)e + 2]; dist[e] = g_vec[4*(size_t)e + 3];
            }
            for (int c = 0, s = 0, e = 0; c < ncfg; c++)
                for (int k = 0; k < g_nsites[c]; k++, s++) {
                    site_cfg[s] = c;
                    site_center[s] = atom_off[c] + g_center[s];
                    site_off[s + 1] = site_off[s] + g_count[s];
                    for (int j = 0; j < g_count[s]; j++, e++) nbr_atom[e] = atom_off[c] + g_atom[e];
                }
            gcfg_natoms_ = g_natoms;
            const int natoms = atom_off[ncfg];
            ge_.resize(ncfg); gs_.resize(9 * (size_t)ncfg); gf_.resize(3 * (size_t)natoms);
            gde_.resize(ncfg); gds_.resize(9 * (size_t)ncfg); gdf_.resize(3 * (size_t)natoms);
            grad_.resize(P_.Rsize + P_.C + P_.alpha_scalar_moments);

            {
                MtprTrainSet S;
                S.nsites = nsites; S.nnbrs = nnbrs; S.natoms = natoms; S.ncfgs = ncfg;
                S.site_off = site_off.data(); S.site_center = site_center.data(); S.site_type = g_type.data();
                S.site_cfg = site_cfg.data(); S.vx = vx.data(); S.vy = vy.data(); S.vz = vz.data(); S.dist = dist.data();
                S.nbr_type = g_ntype.data(); S.nbr_atom = nbr_atom.data(); S.cfg_atom_off = atom_off.data();

                char buf[512] = {0};
                if (cudaSetDevice(gpu_) != cudaSuccess) {
                    cudaGetLastError();
                    why = "cudaSetDevice(" + std::to_string(gpu_) + ") failed";
                } else {
                    mtpr_train_free(dev_);
                    dev_ = nullptr;
                    dev_ = mtpr_train_create(P_, buf, sizeof(buf), fp32_);
                    if (dev_ == nullptr)
                        why = buf;
                    else if (!mtpr_train_upload_set(dev_, S, buf, sizeof(buf))) {
                        why = buf;
                        mtpr_train_free(dev_);
                        dev_ = nullptr;
                    } else
                        ok = 1;
                }
            }
        }
          catch (const std::exception& e) {
              why = e.what();
              mtpr_train_free(dev_);
              dev_ = nullptr;
              cudaGetLastError();
          }
        }
        } // counts fit
        int sl = (ok && mtpr_train_slae_ok(dev_)) ? 1 : 0;
#ifdef MLIP_MPI
        MPI_Bcast(&ok, 1, MPI_INT, 0, gcomm_);
        MPI_Bcast(&sl, 1, MPI_INT, 0, gcomm_);
#endif
        slae_ = sl != 0;
    }
    active_ = ok != 0;

    // report (rank 0): how many GPUs serve how many configurations; reasons from the leaders
    if (leader && ndev_ == 0)
        std::fprintf(stderr, "WARNING: no CUDA device available; this group's configurations are evaluated on the CPU\n");
    if (leader && ndev_ > 0 && !ok) {
        char host[64] = {0};
        gethostname(host, sizeof(host) - 1);
        std::fprintf(stderr, "WARNING: GPU training on %s:GPU%d not possible (%s); its configurations are "
                     "evaluated on the CPU\n", host, gpu_, why.c_str());
    }
    int stats[3] = {leader && ok ? 1 : 0, active_ ? (int)local_.size() : 0, (int)local_.size()};
    int tot[3] = {stats[0], stats[1], stats[2]};
#ifdef MLIP_MPI
    MPI_Allreduce(stats, tot, 3, MPI_INT, MPI_SUM, mpi.comm);
#endif
    if (leader && ok && mpi.rank == 0)
        Message(std::string("GPU training: ") + mtpr_train_info(dev_));
    Message("GPU training: loss and gradient of " + std::to_string(tot[1]) + " of " + std::to_string(tot[2]) +
            " configurations on " + std::to_string(tot[0]) + " GPU(s)");
}

void MtprCudaLoss::SetSlaeRows(int i, const double* w, const double* y)
{
    const int rows = 10 + 3 * computed_[i].size();
    double* s = sbuf_.data() + soff_[i];
    for (int r = 0; r < rows; r++) { s[r] = w[r]; s[rows + r] = y[r]; }
}

bool MtprCudaLoss::Slae(std::vector<double>& M, std::vector<double>& v)
{
    const double t0 = timing_ ? wall() : 0.0;
#ifdef MLIP_MPI
    MPI_Gatherv(sbuf_.data(), (int)sbuf_.size(), MPI_DOUBLE, gsbuf_.data(), scount_.data(), sdispl_.data(),
                MPI_DOUBLE, 0, gcomm_);
#else
    gsbuf_ = sbuf_;
#endif
    int ok = 1;
    std::string why;
    if (grank_ == 0) {
      try {
    // rows in the device's order: configurations in group order, each [w (rows), y (rows)] in gsbuf_
    const int nrows = mtpr_train_slae_rows(dev_);
    sw_.resize(nrows);
    sy_.resize(nrows);
    size_t p = 0, r0 = 0;
    for (size_t c = 0; c < gcfg_natoms_.size(); c++) {
        const int rows = 10 + 3 * gcfg_natoms_[c];
        for (int r = 0; r < rows; r++) { sw_[r0 + r] = gsbuf_[p + r]; sy_[r0 + r] = gsbuf_[p + rows + r]; }
        p += 2 * rows;
        r0 += rows;
    }
    const int n = P_.C + P_.alpha_scalar_moments;
    sM_.resize((size_t)n * n);
    sv_.resize(n);
    mtpr_train_slae(dev_, sw_.data(), sy_.data(), sM_.data(), sv_.data());
      } catch (const std::exception& e) { ok = 0; why = e.what(); }
    }
    if (!Finish(ok, why)) return false;
    const int n = P_.C + P_.alpha_scalar_moments;
    if (grank_ == 0) for (int i = 0; i < n; i++) {
        for (int j = i; j < n; j++) M[(size_t)i * n + j] += sM_[(size_t)i * n + j];
        v[i] += sv_[i];
    }
    if (timing_ && mpi.rank == 0)
        std::fprintf(stderr, "GPU training: least squares %.1f ms\n", 1e3 * (wall() - t0));
    return true;
}

bool MtprCudaLoss::Forward()
{
    const bool leader = grank_ == 0;
    int ok = 1;
    std::string why;
    if (leader) {
      try {
        mtpr_train_forward(dev_, ge_.data(), gf_.data(), gs_.data());
        // per configuration in group order: [energy, stresses (9), forces (3 natoms)]
        size_t p = 0, a = 0;
        for (size_t c = 0; c < gcfg_natoms_.size(); c++) {
            gbuf_[p++] = ge_[c];
            for (int q = 0; q < 9; q++) gbuf_[p++] = gs_[9*c + q];
            for (int k = 0; k < 3 * gcfg_natoms_[c]; k++) gbuf_[p++] = gf_[a++];
        }
      } catch (const std::exception& e) { ok = 0; why = e.what(); }
    }
    if (!Finish(ok, why)) return false;
#ifdef MLIP_MPI
    MPI_Scatterv(gbuf_.data(), xcount_.data(), xdispl_.data(), MPI_DOUBLE,
                 xbuf_.data(), (int)xbuf_.size(), MPI_DOUBLE, 0, gcomm_);
#else
    xbuf_ = gbuf_;
#endif
    for (int i = 0; i < (int)computed_.size(); i++) {
        Configuration& cfg = computed_[i];
        // the loss weights read the selection state of the configuration, which may change between
        // trainings without the geometry changing
        const Configuration& orig = set_ptr_[local_[i]];
        if (cfg.fitting_items != orig.fitting_items)
            cfg.fitting_items = orig.fitting_items;
        const double* x = xbuf_.data() + xoff_[i];
        cfg.energy = x[0];
        for (int a = 0; a < 3; a++)
            for (int b = 0; b < 3; b++) cfg.stresses[a][b] = x[1 + 3*a + b];
        for (int k = 0; k < cfg.size(); k++)
            for (int a = 0; a < 3; a++) cfg.force(k, a) = x[10 + 3*k + a];
    }
    if (timing_) { t_fwd_ = wall() - t0_; t_host0_ = wall(); }
    return true;
}

void MtprCudaLoss::SetDers(int i, double dLdE, const std::vector<Vector3>& dLdF, const Matrix3& dLdS)
{
    double* x = xbuf_.data() + xoff_[i];
    x[0] = dLdE;
    for (int a = 0; a < 3; a++)
        for (int b = 0; b < 3; b++) x[1 + 3*a + b] = dLdS[a][b];
    for (int k = 0; k < computed_[i].size(); k++)
        for (int a = 0; a < 3; a++) x[10 + 3*k + a] = dLdF[k][a];
}

bool MtprCudaLoss::Gradient(std::vector<double>& grad)
{
    const double t_host = timing_ ? wall() - t_host0_ : 0.0;
    const double t1 = timing_ ? wall() : 0.0;
#ifdef MLIP_MPI
    MPI_Gatherv(xbuf_.data(), (int)xbuf_.size(), MPI_DOUBLE, gbuf_.data(), xcount_.data(), xdispl_.data(),
                MPI_DOUBLE, 0, gcomm_);
#else
    gbuf_ = xbuf_;
#endif
    int ok = 1;
    std::string why;
    if (grank_ == 0) {
      try {
        size_t p = 0, a = 0;
        for (size_t c = 0; c < gcfg_natoms_.size(); c++) {
            gde_[c] = gbuf_[p++];
            for (int q = 0; q < 9; q++) gds_[9*c + q] = gbuf_[p++];
            for (int k = 0; k < 3 * gcfg_natoms_[c]; k++) gdf_[a++] = gbuf_[p++];
        }
        mtpr_train_grad_begin(dev_);
        mtpr_train_grad(dev_, gde_.data(), gdf_.data(), gds_.data());
        mtpr_train_grad_end(dev_, grad_.data());
      } catch (const std::exception& e) { ok = 0; why = e.what(); }
    }
    if (!Finish(ok, why)) return false;
    if (grank_ == 0)
        for (size_t k = 0; k < grad_.size(); k++) grad[k] += grad_[k];
    if (timing_ && mpi.rank == 0)
        std::fprintf(stderr, "GPU training: forward %.1f ms, loss on the host %.1f ms, gradient %.1f ms, set and potential check %.1f ms\n",
                     1e3 * t_fwd_, 1e3 * t_host, 1e3 * (wall() - t1), 1e3 * t_prep_);
    return true;
}
