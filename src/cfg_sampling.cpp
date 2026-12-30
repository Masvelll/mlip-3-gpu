/*   MLIP is a software for Machine Learning Interatomic Potentials.
 *   Released under the BSD 2-Clause License, see the LICENSE file.
 *
 *   This file contributors: Evgeny Podryabinkin
 */

#include "cfg_sampling.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iomanip>
#include <sstream>

using namespace std;

CfgSampling::CfgSampling(const CfgSelection& selector, const Settings& settings) :
    CfgSelection(selector)
{
    if (cfg_added_count > 0)
        ERROR("Configuration selection must finish before sampling");
    // The base copy contains setting connectors and active-row pointers
    // into the source object. The selector may be destroyed immediately.
    InitBySettings::operator=(InitBySettings());
    slct_log.clear();
    last_updated.clear();
    std::map<const Configuration*, Configuration*> copied;
    auto original = selector.selected_cfgs.begin();
    for (auto& cfg : selected_cfgs) copied[&*original++] = &cfg;
    for (auto& link : eqn2cfg_links)
        if (link.p_cfg) link.p_cfg = copied.at(link.p_cfg);
    Configure(settings);
}

CfgSampling::CfgSampling(AnyLocalMLIP* model, string filename, const Settings& settings,
                         bool model_already_loaded)
{
    p_mlip = model;
    if (!filename.empty())
        Load(filename, !model_already_loaded);
    Configure(settings);
}

void CfgSampling::Configure(const Settings& settings)
{
    MakeSetting(threshold_sample, "threshold_save");
    MakeSetting(threshold_break, "threshold_break");
    MakeSetting(sampled_cfgs_fnm, "save_extrapolative_to");
    MakeSetting(add_grade_to_cfg, "add_grade_feature");
    MakeSetting(save_whole_frame, "save_whole_frame");
    MakeSetting(append, "append");
    MakeSetting(slct_log, "log");
    ApplySettings(settings);
    PrintSettings();
    if (threshold_sample < 0.0)
        ERROR("Invalid threshold specified");

    // Do not store cout.rdbuf() here. LAMMPS temporarily redirects it
    // during setup on non-root ranks, then destroys that stream buffer.
    if (!slct_log.empty() && slct_log != "stdout" && slct_log != "stderr") {
        sample_log.open(slct_log + mpi.fnm_ending, append ? ios::app : ios::trunc);
        if (!sample_log) ERROR("Cannot open sampling log " + slct_log + mpi.fnm_ending);
    }

    if (!append && !sampled_cfgs_fnm.empty()) {
        // Only rank zero owns the shared file. Each rank owns its own fragment.
        auto clear_samples = [](const string& path) {
            if (!ifstream(path)) return;
            {
                ofstream probe(path, ios::app);
                if (!probe) ERROR("Cannot open previous samples in " + path);
            }
            if (std::remove(path.c_str()) != 0)
                ERROR("Cannot clear previous samples from " + path);
        };
        if (mpi.rank == 0) clear_samples(sampled_cfgs_fnm);
        if (!mpi.fnm_ending.empty()) clear_samples(sampled_cfgs_fnm + mpi.fnm_ending);
    }
}

double CfgSampling::Grade(Neighborhood& nbh)
{
    if (FrameRows() || MV_frc_cmpnts_weight != 0 || MV_nbh_cmpnts_weight == 0 ||
        cfg_added_count || maxvol.B.size1)
        ERROR("Single-site grading needs a neighborhood-only state with no pending selection");

    vector<double> tmp;
    p_mlip->CalcSiteEnergyGrad(nbh, tmp);
    const double grade = maxvol.RowGrades(tmp.data(), 1);
    if (!std::isfinite(grade)) ERROR("Non-finite neighborhood grade");
    return grade;
}

CfgSampling::Score CfgSampling::Report(double local, bool split)
{
    double global = local;
    if (split)
        MPI_Allreduce(&local, &global, 1, MPI_DOUBLE, MPI_MAX, mpi.comm);
    if (!std::isfinite(global)) {
        const string message = "Non-finite extrapolation grade. Check the configuration and active set";
        if (on_stop) on_stop(message);
        throw MlipException(message);
    }
    ++cfg_eval_count;
    if (!slct_log.empty() && (!split || mpi.rank == 0 || sample_log.is_open())) {
        ostringstream line;
        line << "Sampling: cfg# " << cfg_eval_count << "\tgrade: " << setprecision(16) << global;
        if (split && !FrameRows()) line << "\tlocal_grade: " << local;
        ostream& out = sample_log.is_open() ? sample_log : (slct_log == "stderr" ? cerr : cout);
        out << line.str() << endl;
    }
    return {WholeFrame() ? global : local, global};
}

void CfgSampling::AttachGrades(Configuration& cfg, const Score& score,
                               const double* grades, int sites, const int* ilist)
{
    if (!add_grade_to_cfg) return;
    cfg.features["MV_grade"] = to_string(score.sample);
    if (cfg.is_mpi_splited && !WholeFrame())
        cfg.features["MV_grade_global"] = to_string(score.global);
    if (MV_nbh_cmpnts_weight != 0) {
        cfg.has_nbh_grades(true);
        for (int i = 0; i < cfg.size(); ++i) cfg.nbh_grades(i) = 0;
        for (int i = 0; i < sites; ++i) {
            // Device-built lists enumerate local atoms in index order.
            const int atom = ilist ? ilist[i] : (cfg.nbhs.empty() ? i : cfg.nbhs[i].my_ind);
            cfg.nbh_grades(atom) = grades[i];
        }
    }
}

CfgSampling::Score CfgSampling::Calculate(Configuration& cfg)
{
    if (cfg.nbh_cutoff != p_mlip->CutOff())
        cfg.InitNbhs(p_mlip->CutOff());
    if (cfg_added_count > 0) {
        Warning("Performing multiple selection prior to selection of single configuration");
        Select();
    }
#ifdef MLIP_DEBUG
    if (cfg_added_count || !cfgs_queue.empty() || maxvol.B.size1 ||
        eqn2cfg_links.size() != p_mlip->CoeffCount())
        ERROR("Inconsistent state detected");
#endif

    const char* direct = std::getenv("MLIP_ACTIVE_DIRECT");
    const int rows = PrepareMatrix(cfg, nullptr, !direct || std::atoi(direct) != 0);
    const int sites = int(cfg.nbhs.size());
    // Frame and force rows precede the per-site rows. Include all rows
    // in the maximum and only the trailing rows in the atom array.
    vector<double> grades;
    if (MV_nbh_cmpnts_weight != 0 && add_grade_to_cfg) grades.resize(rows);
    // PrepareMatrix reduces energy and stress rows across the whole frame.
    // Force and site rows belong to individual ranks and need every column.
    const bool shared = cfg.is_mpi_splited && MV_frc_cmpnts_weight == 0 && MV_nbh_cmpnts_weight == 0;
    const double local = shared ? maxvol.SharedRowsLocalMax(maxvol.B.data(), rows)
                                : maxvol.RowGrades(maxvol.B.data(), rows, grades.empty() ? nullptr : grades.data());
    maxvol.B.resize(0, p_mlip->CoeffCount());
    const Score score = Report(local, cfg.is_mpi_splited);
    AttachGrades(cfg, score, grades.empty() ? nullptr : grades.data() + rows - sites, sites);
    return score;
}

double CfgSampling::Grade(Configuration& cfg)
{
    return Calculate(cfg).global;
}

void CfgSampling::Finish(const Score& score, bool split, const Configuration* sample)
{
    if (SaveRequired(score)) {
        if (split && WholeFrame()) {
            sample->AppendToFile(sampled_cfgs_fnm);
        } else {
            // Fragment decisions can differ across ranks. No collective here.
            ofstream ofs(sampled_cfgs_fnm + mpi.fnm_ending, ios::binary | ios::app);
            sample->Save(ofs, mpi.size == 1 ? 0 : Configuration::SAVE_GHOST_ATOMS);
            ofs.close();
            if (!ofs) ERROR("Cannot write sample to " + sampled_cfgs_fnm + mpi.fnm_ending);
        }
        ++cfg_sampled_count;
    }
    if (threshold_break > threshold_sample && score.global > threshold_break) {
        ostringstream message;
        message << "Breaking threshold exceeded (MV-grade: " << setprecision(16) << score.global << ")";
        if (on_stop) on_stop(message.str());
        if (split) MPI_Barrier(mpi.comm);
        throw MlipException(!split || mpi.rank == 0 ? message.str() : "");
    }
}

void CfgSampling::Evaluate(Configuration& cfg)
{
    const Score score = Calculate(cfg);
    Finish(score, cfg.is_mpi_splited, &cfg);
}
