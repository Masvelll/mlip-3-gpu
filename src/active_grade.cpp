/* MLIP is released under the BSD 2-Clause License, see the LICENSE file. */
#include "active_grade.h"
#include "mtpr.h"
#ifdef MLIP_CUDA
#include "gpu/mtpr_cuda_pot.h"
#endif
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#if defined(MLIP_MPI) && MPI_VERSION >= 3 && defined(__linux__)
#include <sys/statvfs.h>
#endif

void LammpsFrame::Fill(Configuration& cfg) const
{
    for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 3; ++b)
            cfg.lattice[a][b] = lattice[3*a+b];
    cfg.resize(nall);
    cfg.is_mpi_splited = split;
    if (nall) std::memcpy(&cfg.pos(0, 0), x[0], 3*size_t(nall)*sizeof(double));
    std::vector<bool> owned(nall, false);
    for (int ii = 0; ii < inum; ++ii) owned[ilist ? ilist[ii] : ii] = true;
    for (int i = 0; i < nall; ++i) {
        cfg.type(i) = types[i] - 1;
        if (!owned[i]) cfg.ghost_inds.insert(i);
    }
}

bool ActiveGrade::Supported(MLMTPR& model, const CfgSampling& sampler)
{
    const std::string type = model.p_RadialBasis->GetRBTypeString();
    return model.fast_site_energy && !model.MixedPrecisionInference() && model.mbasis_size == 1 &&
           (type == "RBChebyshev" || type == "RBChebyshev_repuls") &&
           sampler.MV_frc_cmpnts_weight == 0 && sampler.MV_str_cmpnts_weight == 0 &&
           (sampler.MV_nbh_cmpnts_weight != 0 || sampler.MV_ene_cmpnts_weight != 0);
}

ActiveGrade::ActiveGrade(MLMTPR& model, CfgSampling& sampler)
    : model(model), sampler(sampler), by_site(sampler.MV_nbh_cmpnts_weight != 0),
      by_energy(sampler.MV_ene_cmpnts_weight != 0), width(model.CoeffCount())
{
    if (width <= 0 || sampler.maxvol.A.size1 != width)
        ERROR("Incompatible active set and potential");
}

#if defined(MLIP_MPI) && MPI_VERSION >= 3
static std::shared_ptr<double> NodeSnapshot(MPI_Comm node, const double* local, size_t bytes)
{
    int rank, size;
    MPI_Comm_rank(node, &rank);
    MPI_Comm_size(node, &size);
    if (size == 1) return {};
    MPI_Comm_set_errhandler(node, MPI_ERRORS_RETURN);
    double* ptr = nullptr;
    MPI_Win win;
    if (MPI_Win_allocate_shared(rank == 0 ? bytes : 0, sizeof(double), MPI_INFO_NULL,
                                node, &ptr, &win) != MPI_SUCCESS) return {};
    MPI_Win_set_errhandler(win, MPI_ERRORS_RETURN);
    MPI_Aint length;
    int unit, flag, *memory_model;
    int valid = MPI_Win_shared_query(win, 0, &length, &unit, &ptr) == MPI_SUCCESS &&
                ptr && length == MPI_Aint(bytes) && unit == sizeof(double) &&
                MPI_Win_get_attr(win, MPI_WIN_MODEL, &memory_model, &flag) == MPI_SUCCESS &&
                flag && *memory_model == MPI_WIN_UNIFIED;
    int agreed;
    MPI_Allreduce(&valid, &agreed, 1, MPI_INT, MPI_MIN, node);
    if (agreed) {
        // Publish the root's stores before any rank reads the window.
        MPI_Win_lock_all(0, win);
        if (rank == 0) std::memcpy(ptr, local, bytes);
        MPI_Win_sync(win);
        MPI_Barrier(node);
        MPI_Win_sync(win);
        valid = std::memcmp(ptr, local, bytes) == 0;
        MPI_Win_unlock_all(win);
        MPI_Allreduce(&valid, &agreed, 1, MPI_INT, MPI_MIN, node);
    }
    if (!agreed) {
        MPI_Win_free(&win);
        return {};
    }
    return std::shared_ptr<double>(ptr, [win](double*) mutable {
        int finalized;
        MPI_Finalized(&finalized);
        if (!finalized) MPI_Win_free(&win);
    });
}
#endif

bool ActiveGrade::ShareInverse(bool cpu)
{
#if defined(MLIP_MPI) && MPI_VERSION >= 3
    // Every rank projects its own site rows against the same inverse.
    // Share a read-only copy so ranks on one node reuse the same cache
    // lines. Frame-only grading already partitions the inverse by column.
    const size_t bytes = size_t(width)*width*sizeof(double);
    const char* setting = std::getenv("MLIP_SHARED_INVERSE");
    const bool enabled = setting ? std::atoi(setting) != 0 : bytes >= (1u << 20);
    int eligible = cpu && by_site && enabled && !shared_inverse;
#ifdef __linux__
    // Leave room for MPI transport and other windows on small tmpfs mounts.
    struct statvfs space;
    if (eligible && (statvfs("/dev/shm", &space) != 0 ||
                     space.f_bavail * double(space.f_frsize) < 2.0*bytes))
        eligible = 0;
#endif
    // A rank-local override or device fallback must not split a collective.
    int agreed = 0;
    MPI_Allreduce(&eligible, &agreed, 1, MPI_INT, MPI_MIN, mpi.comm);
    if (!agreed) return false;
    MPI_Comm node;
    if (MPI_Comm_split_type(mpi.comm, MPI_COMM_TYPE_SHARED, mpi.rank, MPI_INFO_NULL, &node) != MPI_SUCCESS)
        return false;
    shared_inverse = NodeSnapshot(node, sampler.maxvol.InverseTranspose(), bytes);
    MPI_Comm_free(&node);
    if (shared_inverse) sampler.maxvol.shared_inverse = shared_inverse;
#endif
    return shared_inverse != nullptr;
}

void ActiveGrade::FlushSites(int group)
{
    const int count = counts[group];
    if (!count) return;
    const int base = group*tile;
    const int tail = groups > 1 ? model.Rsize() : 0;
    const int block = tail/groups;
    sampler.maxvol.RowGrades(rows.data() + size_t(base)*width, count, maxima.data(),
                             group*block, block, tail);
    for (int i = 0; i < count; ++i) result[owners[base+i]] = maxima[i];
    counts[group] = 0;
}

void ActiveGrade::CalcSite(const Neighborhood& nbh, int index)
{
    const int center = model.type_from_atomic_number(nbh.my_type);
    if (!model.CalcSiteEnergyDersFlat(nbh, SiteRow(center)))
        ERROR("Unsupported model in active grade calculation");
    FinishSite(center, index);
}

double* ActiveGrade::SiteRow(int center)
{
    const int group = groups > 1 ? center : 0;
    const int row = by_site ? group*tile + counts[group] : 0;
    return rows.data() + size_t(row)*width;
}

void ActiveGrade::FinishSite(int center, int index)
{
    const double* g = SiteRow(center);
    if (by_site) {
        const int group = groups > 1 ? center : 0;
        const int row = group*tile + counts[group];
        owners[row] = index;
        if (++counts[group] == tile) FlushSites(group);
    }
    if (by_energy) {
        double* energy = result.data()+site_count;
        // Compensated sum before normalization. The inverse active matrix
        // can amplify even small changes in the order of the atoms.
        for (int k = 0; k < width; ++k) {
            const double y = g[k] - compensation[k];
            const double sum = energy[k] + y;
            compensation[k] = (sum - energy[k]) - y;
            energy[k] = sum;
        }
    }
}

bool ActiveGrade::Calculate(const LammpsFrame& frame, const int* numneigh, int* const* firstneigh,
                            double** f, double& en, double* stresses, double* site_en,
                            bool list_unchanged, bool forces_only, double build_cutoff_sq)
{
    const int inum = frame.inum;
    // Site maxima followed by the unnormalized energy gradient and count.
    // Mixed states reuse the same row for both operations.
    site_count = by_site ? inum : 0;
    result.assign(size_t(site_count) + (by_energy ? width+1 : 0), 0.0);
    bool on_device = false;
#ifdef MLIP_CUDA
    if (auto* gpu = dynamic_cast<MLMTPR_cuda*>(&model)) {
        const MtprCudaGrade request{by_site ? sampler.maxvol.InverseTranspose() : nullptr,
                                    result.data(), by_energy};
        on_device = gpu->CalcLammps(inum, frame.nall, frame.ilist, numneigh, firstneigh,
                                     frame.lattice, frame.x, frame.types, f, en, stresses, site_en,
                                     list_unchanged, build_cutoff_sq, forces_only, &request);
    }
#endif
    // A CUDA failure can be local to a rank. Do not enter a collective
    // until the local calculation (including any CPU retry) is complete.
    if (!on_device) {
        if (build_cutoff_sq > 0) return false;
        std::fill(result.begin(), result.end(), 0.0);
        if (by_site) {
            // Derivatives with respect to the radial coefficients of other
            // central species are identically zero. Group rows by species
            // to skip those products when a substantial block is absent.
            const int kinds = model.species_count;
            const int saved = model.Rsize() - model.Rsize()/kinds;
            groups = saved > width/4 && kinds <= 524288/width ? kinds : 1;
            tile = std::min(inum, std::min(512, std::max(1, 524288/width/groups)));
            counts.assign(groups, 0);
            owners.resize(groups*tile);
            maxima.resize(tile);
        } else {
            tile = 1;
        }
        if (by_energy) compensation.assign(width, 0.0);
        rows.resize(size_t(groups)*tile*width);
        model.CalcEFSLammpsBySites(inum, frame.nall, frame.ilist, numneigh, firstneigh,
                                    frame.x, frame.types, f, en, forces_only && !site_en ? nullptr : stresses,
                                    site_en, this);
        if (by_site)
            for (int group = 0; group < groups; ++group) FlushSites(group);
    }

    double grade = 0;
    for (int i = 0; i < site_count; ++i) grade = std::max(grade, result[i]);
    if (by_energy) {
        // Reduce the *unscaled* gradient and owned count together, including
        // ranks with no sites. All ranks then have the same energy row.
        double* energy = result.data()+site_count;
        energy[width] = inum;
        if (frame.split) {
            compensation.resize(width+1);
            MPI_Allreduce(energy, compensation.data(), width+1, MPI_DOUBLE, MPI_SUM, mpi.comm);
            energy = compensation.data();
        }
        if (energy[width] > 0) {
            const double scale = sampler.MV_ene_cmpnts_weight /
                                 std::pow(energy[width], sampler.wgt_scale_power/2.0);
            for (int k = 0; k < width; ++k) energy[k] *= scale;
            // Report already reduces the maximum over sites and projections.
            const double projected = frame.split ? sampler.maxvol.SharedRowsLocalMax(energy, 1)
                                                 : sampler.maxvol.RowGrades(energy, 1);
            grade = std::max(grade, projected);
        }
    }
    const auto score = sampler.Report(grade, frame.split);
    if (sampler.SaveRequired(score)) {
        Configuration sample;
        frame.Fill(sample);
        sampler.AttachGrades(sample, score, by_site ? result.data() : nullptr, inum, frame.ilist);
        sampler.Finish(score, frame.split, &sample);
    } else {
        sampler.Finish(score, frame.split, nullptr);
    }
    return true;
}
