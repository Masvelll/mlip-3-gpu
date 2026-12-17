/* MLIP is released under the BSD 2-Clause License, see the LICENSE file. */
#ifndef MLIP_ACTIVE_GRADE_H
#define MLIP_ACTIVE_GRADE_H

#include "cfg_sampling.h"
#include <memory>

class MLMTPR;

// Non-owning view of a full LAMMPS list. For a device-built list the
// centers are [0, inum) in order, and ilist is null.
struct LammpsFrame
{
    int inum, nall;
    const int* ilist;
    const double* lattice;
    double* const* x;
    const int* types;
    bool split;

    void Fill(Configuration& cfg) const;
};

// Fixed active set, nonmagnetic MTP. One coefficient gradient per owned
// site, produced during the ordinary energy/forces/virial evaluation.
class ActiveGrade
{
    MLMTPR& model;
    CfgSampling& sampler;
    const bool by_site, by_energy;
    const int width;
    int tile = 0, groups = 1, site_count = 0;
    std::vector<int> counts, owners;
    std::vector<double> maxima;
    std::vector<double> rows, compensation, result;
    // The window lives exactly as long as the collective LAMMPS evaluator.
    std::shared_ptr<double> shared_inverse;

    void FlushSites(int group);
    void CalcSite(const Neighborhood& nbh, int index);
    double* SiteRow(int center);
    void FinishSite(int center, int index);
    friend class AnyLocalMLIP;
    friend class MLMTPR;

public:
    static bool Supported(MLMTPR& model, const CfgSampling& sampler);
    ActiveGrade(MLMTPR& model, CfgSampling& sampler);
    ActiveGrade(const ActiveGrade&) = delete;
    ActiveGrade& operator=(const ActiveGrade&) = delete;
    // Called collectively when setting up a fixed-state LAMMPS run.
    bool ShareInverse(bool cpu);
    // False only when a requested device-built list is unavailable. The
    // caller must retry with the ordinary list before this step can finish.
    bool Calculate(const LammpsFrame& frame, const int* numneigh, int* const* firstneigh,
                   double** f, double& en, double* stresses, double* site_en,
                   bool list_unchanged, bool forces_only, double build_cutoff_sq = 0);
};
#endif
