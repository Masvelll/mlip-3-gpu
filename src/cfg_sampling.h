/*   MLIP is a software for Machine Learning Interatomic Potentials.
 *   Released under the BSD 2-Clause License, see the LICENSE file.
 *
 *   This file contributors: Evgeny Podryabinkin
 */

#ifndef MLIP_SAMPLING_H
#define MLIP_SAMPLING_H

#include "basic_mlip.h"
#include "basic_trainer.h"
#include "cfg_selection.h"
#include <functional>

class CfgSampling : public CfgSelection
{
    bool append = false;
    std::ofstream sample_log;
    void Configure(const Settings& settings);

public:
    double threshold_sample = 2.0;
    double threshold_break = 11.0;
    bool add_grade_to_cfg = true;
    // Save a frame split by MPI as one configuration even when the state has
    // only site or force equations. Such a state otherwise saves a fragment
    // per rank, as the original code did.
    bool save_whole_frame = false;
    int cfg_sampled_count = 0;
    int cfg_eval_count = 0;
    std::string sampled_cfgs_fnm;
    // A collective stop is reported through the host MD code when available.
    std::function<void(const std::string&)> on_stop;

    CfgSampling(AnyLocalMLIP* model, std::string filename, const Settings& settings,
                bool model_already_loaded = false);
    CfgSampling(const CfgSelection& selector, const Settings& settings);

    // In site mode keep the grade of the saved fragment separate from the
    // maximum of all owned atoms used to report and stop a distributed step.
    struct Score { double sample, global; };

    // Energy and stress equations are projections of the whole frame.
    bool FrameRows() const { return MV_ene_cmpnts_weight != 0 || MV_str_cmpnts_weight != 0; }
    // All ranks then take one save decision, from the frame maximum.
    bool WholeFrame() const { return save_whole_frame || FrameRows(); }
    bool SaveRequired(const Score& score) const
    {
        return score.sample > threshold_sample && !sampled_cfgs_fnm.empty();
    }
    Score Report(double local, bool split);
    void AttachGrades(Configuration& cfg, const Score& score, const double* site_grades,
                      int sites, const int* ilist = nullptr);
    // The full configuration is needed only for a sample that will be written.
    void Finish(const Score& score, bool split, const Configuration* sample);

    Score Calculate(Configuration& cfg);
    double Grade(Neighborhood& nbh);
    double Grade(Configuration& cfg);
    void Evaluate(Configuration& cfg);

};
#endif
