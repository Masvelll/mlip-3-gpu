/* MLIP is released under the BSD 2-Clause License, see the LICENSE file. */
// Time the general grade evaluator on a single frame split by LAMMPS.
// Run a CPU input ending with "run 0" and no sampling log.
#include "src/wrapper.h"
#include "lammps.h"
#include "input.h"
#include "atom.h"
#include "domain.h"
#include "force.h"
#include "neigh_list.h"
#include "pair_MLIP.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>

static void check(bool valid, const char* message)
{
    if (valid) return;
    std::fprintf(stderr, "grade_probe: %s\n", message);
    MPI_Abort(MPI_COMM_WORLD, 1);
}

static void probe(LAMMPS_NS::LAMMPS& lmp, int iters)
{
    const MPI_Comm comm = MPI_COMM_WORLD;
    int rank, nranks;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &nranks);
    auto* pair = dynamic_cast<LAMMPS_NS::PairMLIP*>(lmp.force->pair);
    check(pair && pair->list && pair->mlip_wrapper_ptr, "expected pair_style mlip and run 0");
    auto* wrapper = static_cast<Wrapper*>(pair->mlip_wrapper_ptr);
    auto* sampler = wrapper->p_sampler;
    auto* list = pair->list;
    auto* a = lmp.atom;
    auto* d = lmp.domain;
    check(sampler && list->inum == a->nlocal, "enable extrapolation control on all atoms");

    // Prepare the same local and ghost neighborhoods as the general interface.
    const double lattice[9] = {d->xprd, 0, 0, d->xy, d->yprd, 0, d->xz, d->yz, d->zprd};
    const LammpsFrame frame{list->inum, a->nlocal + a->nghost, list->ilist, lattice,
                            a->x, a->type, nranks > 1};
    Configuration cfg;
    cfg.p_void_pair = pair;
    frame.Fill(cfg);
    cfg.nbhs.resize(list->inum);
    cfg.nbh_cutoff = wrapper->p_mlip->CutOff();
    for (int ii = 0; ii < list->inum; ++ii) {
        const int i = list->ilist[ii];
        Neighborhood& nb = cfg.nbhs[ii];
        nb.my_type = a->type[i] - 1;
        nb.my_ind = i;
        nb.count = 0;
        for (int jj = 0; jj < list->numneigh[i]; ++jj) {
            const int j = list->firstneigh[i][jj] & NEIGHMASK;
            const double x = a->x[j][0] - a->x[i][0];
            const double y = a->x[j][1] - a->x[i][1];
            const double z = a->x[j][2] - a->x[i][2];
            const double r = std::sqrt(x*x + y*y + z*z);
            if (r >= cfg.nbh_cutoff) continue;
            ++nb.count;
            nb.inds.emplace_back(j);
            nb.vecs.emplace_back(x, y, z);
            nb.dists.emplace_back(r);
            nb.types.emplace_back(a->type[j] - 1);
        }
    }

    int lo, hi, total;
    MPI_Reduce(&list->inum, &lo, 1, MPI_INT, MPI_MIN, 0, comm);
    MPI_Reduce(&list->inum, &hi, 1, MPI_INT, MPI_MAX, 0, comm);
    MPI_Reduce(&list->inum, &total, 1, MPI_INT, MPI_SUM, 0, comm);
    double grade = sampler->Grade(cfg);
    double minGrade, maxGrade;
    MPI_Allreduce(&grade, &minGrade, 1, MPI_DOUBLE, MPI_MIN, comm);
    MPI_Allreduce(&grade, &maxGrade, 1, MPI_DOUBLE, MPI_MAX, comm);
    check(std::isfinite(grade) && minGrade == maxGrade, "inconsistent global grades");
    check(sampler->Grade(cfg) == grade, "grade changed during warmup");

    double times[5];
    for (double& window : times) {
        MPI_Barrier(comm);
        const double start = MPI_Wtime();
        for (int i = 0; i < iters; ++i)
            check(sampler->Grade(cfg) == grade, "grade changed during timing");
        const double ms = (MPI_Wtime() - start)*1000.0/iters;
        MPI_Reduce(&ms, &window, 1, MPI_DOUBLE, MPI_MAX, 0, comm);
    }
    if (!rank) {
        std::printf("PROBE %d %.17g %d %d", total, grade, lo, hi);
        for (double t : times) std::printf(" %.10g", t);
        std::printf("\n");
    }
}

int main(int argc, char** argv)
{
    MPI_Init(&argc, &argv);
    const char* value = std::getenv("GRADE_ITERS");
    const int iters = value ? std::atoi(value) : 5;
    check(iters > 0, "GRADE_ITERS must be positive");
    {
        LAMMPS_NS::LAMMPS lmp(argc, argv, MPI_COMM_WORLD);
        lmp.input->file();
        probe(lmp, iters);
    }
    MPI_Finalize();
}
