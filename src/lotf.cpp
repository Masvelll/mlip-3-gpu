/*   MLIP is a software for Machine Learning Interatomic Potentials.
 *   Released under the BSD 2-Clause License, see the LICENSE file.
 *
 *   This file contributors: Evgeny Podryabinkin
 */


#include "lotf.h"
#include "external_potential.h"
#include <typeinfo>
#include <sstream>


using namespace std;


const char* LOTF::tagname = {"lotf"};


LOTF::LOTF(AnyPotential * _p_abinitio,
    CfgSampling * _p_selector,
    AnyTrainer * _p_trainer,
    Settings _settings) :
    p_abinitio(_p_abinitio),
    p_selector(_p_selector),
    p_trainer(_p_trainer)
{
    if (p_selector->p_mlip != p_trainer->p_mlip)
        ERROR("p_selector->p_mlip != p_trainer->p_mlip");
    p_mlip = p_selector->p_mlip;
    if (p_selector->sampled_cfgs_fnm.empty())
        ERROR("LOTF requires extrapolation_control:save_extrapolative_to");
    // Reference calculations and retraining read the fragments of a site-only state.
    if (p_selector->save_whole_frame)
        ERROR("extrapolation_control:save_whole_frame is not supported with learn-on-the-fly");

    InitSettings();
    ApplySettings(_settings);
    PrintSettings();
    ClearSamples();

    if (!lotf_log.empty() && lotf_log != "stdout" && lotf_log != "stderr")
    {
        lotf_log += mpi.fnm_ending;
        // clean output files
        std::ofstream ofs(lotf_log);
        if (!ofs.is_open())
            ERROR("Can not open file \""+lotf_log+"\" for output");
    }

    SetTagLogStream("lotf", lotf_log);
}

// The shared file holds assembled configurations. Fragment-mode jobs
// instead write rank files and merge them once per update. Neither file
// is the output of selection and neither may survive into the next batch.
void LOTF::ClearSamples()
{
    const string& base = p_selector->sampled_cfgs_fnm;
    if (mpi.rank == 0 && !ofstream(base, ios::binary | ios::trunc))
        ERROR("Cannot clear " + base);
    if (!mpi.fnm_ending.empty() && !ofstream(base + mpi.fnm_ending, ios::binary | ios::trunc))
        ERROR("Cannot clear " + base + mpi.fnm_ending);
    MPI_Barrier(mpi.comm);
}

void LOTF::Select()
{
    Message("LOTF: Starting configuration selection");
    p_selector->track_changes = true;
    const string& base = p_selector->sampled_cfgs_fnm;
    if (!shared_samples && mpi.size > 1) {
        for (int r = 0; r < mpi.size; ++r) {
            if (r == mpi.rank) {
                ifstream part(base + mpi.fnm_ending, ios::binary);
                if (!part) ERROR("Cannot read " + base + mpi.fnm_ending);
                if (part.peek() != EOF) {
                    ofstream out(base, ios::binary | ios::app);
                    out << part.rdbuf();
                    if (!out) ERROR("Cannot merge samples into " + base);
                }
            }
            MPI_Barrier(mpi.comm);
        }
    }
    const string input = mpi.size == 1 ? base + mpi.fnm_ending : base;
    ifstream ifs(input, ios::binary);
    if (!ifs) ERROR("Cannot read samples from " + input);
    int count = 0;
    for (Configuration cfg; cfg.Load(ifs); ++count) {
        if (count % mpi.size != mpi.rank) continue;
        if (!cfg.features.emplace("is_new", "yes").second)
            ERROR("Feature is_new is reserved for LOTF");
        p_selector->Process(cfg);
    }
    ifs.close();
    if (count % mpi.size && mpi.rank >= count % mpi.size) {
        Configuration empty;
        p_selector->Process(empty);
    }
    p_selector->Select();

    new_cfgs.clear();
    entered.clear();
    for (Configuration& cfg : p_selector->selected_cfgs)
    {
        if (cfg.features["is_new"] == "yes")
        {
            entered.push_back(&cfg);
            new_cfgs.push_back(cfg);
            new_cfgs.back().features.erase("is_new");
        }
        cfg.features.erase("is_new");
    }

    ClearSamples();
    sampled_count = 0;

    Message("LOTF: Selection complete. "+to_string(new_cfgs.size())+" new configurations selected");
}

void LOTF::CalcAbInitio()
{
    if (typeid(*p_abinitio) == typeid(ExternalPotential)) // enables parallel abinitio treatment of configurations
    {
        ExternalPotential*p_external = (ExternalPotential*)p_abinitio;

        { if (mpi.rank==0) ofstream ofs(p_external->input_filename); } // clean output files
        { if (mpi.rank==0) ofstream ofs(p_external->output_filename); } // clean output files

        // writing new configurations to a file
        for (int rnk=0; rnk<mpi.size; rnk++)
        {
            if (mpi.rank == rnk)
                for (Configuration& cfg : new_cfgs)
                {
                    ofstream ofs(p_external->input_filename, ios::binary|ios::app);
                    if (!ofs.is_open())
                        ERROR("Can't open output file \"" + tmp_cfg_fnm + "\"");
                    // Fragment states need the neighboring ghost atoms at
                    // the reference calculation as well as during selection.
                    cfg.Save(ofs, Configuration::SAVE_GHOST_ATOMS);
                }

            MPI_Barrier(mpi.comm);
        }

        int pot_calcs_count_global, pot_calcs_count_local=(int)new_cfgs.size();
        MPI_Allreduce(&pot_calcs_count_local, &pot_calcs_count_global, 1, MPI_INT, MPI_SUM, mpi.comm);

        vector<int> cfgs_per_rank(mpi.size);
        MPI_Allgather(&pot_calcs_count_local, 1, MPI_INT, cfgs_per_rank.data(), 1, MPI_INT, mpi.comm);

        Message("LOTF: Starting abinitio calculations for " +
            to_string(pot_calcs_count_global) +
            " configuratuions");
        pot_calcs_count += pot_calcs_count_global;

        // starting external potential
        if (mpi.rank == 0)
        {
            int res = system(p_external->start_command.c_str());
            if (res != 0)
                Message("LOTF: Abinitio calculation script exits with code " + to_string(res));
        }

        MPI_Barrier(mpi.comm);

        // loading configuration from output file
        ifstream ifs(p_external->output_filename, ios::binary);
        if (!ifs.is_open())
            ERROR("Can not open file \"" + p_external->output_filename + "\" for reading configurations");

        if (!abinitio_changes_cfg)
        {
            Configuration cfg_tmp;
            for (int rnk=0; rnk<mpi.rank; rnk++)
                for (int i=0; i<cfgs_per_rank[rnk]; i++)
                    if (!cfg_tmp.Load(ifs))
                        ERROR("Cannot read configuration");

            for (Configuration& cfg : new_cfgs)
            {
                if (!cfg_tmp.Load(ifs))
                    ERROR("Cannot read configuration");

                string err_fnm = "ERROR.cfg_" + to_string(step_count) + "_" + to_string(mpi.rank);
                if (!p_external->CheckCfgNotChanged(cfg, cfg_tmp, err_fnm))
                    ERROR("Configuration changed after calculation on abinitio model");

                p_external->CopyEFS(cfg_tmp, cfg);
                for (auto feature : cfg_tmp.features)
                    cfg.features[feature.first] = feature.second;
            }
        }
        else
        {
            new_cfgs.clear();
            new_cfgs = MPI_LoadCfgs(p_external->output_filename);
            int pot_calcs_count_global2, pot_calcs_count_local = 0;
            for (const auto& cfg : new_cfgs) pot_calcs_count_local += cfg.size() > 0;
            MPI_Allreduce(&pot_calcs_count_local, &pot_calcs_count_global2, 1, MPI_INT, MPI_SUM, mpi.comm);
            if (pot_calcs_count_global != pot_calcs_count_global2)
                ERROR("The number of configurations changed after abinitio calculation");
        }
        
        Message("LOTF: Reading abinitio data complete");
    }
    else
    {
        for (auto& item : new_cfgs)
        {
            p_abinitio->CalcEFS(item);
            pot_calcs_count++;
        }

        MPI_Barrier(mpi.comm);
    }
}

void LOTF::Retrain()
{
    Message("LOTF: Updating MLIP's parameters");

    if (replace_ts)
    {
        // Reference calculations updated the copies in new_cfgs.
        if (entered.size() != new_cfgs.size())
            ERROR("Cannot align reference data with the active set");
        for (size_t i = 0; i < entered.size(); ++i)
            *entered[i] = new_cfgs[i];
        train_set.assign(p_selector->selected_cfgs.begin(), p_selector->selected_cfgs.end());
    }
    else
    {
        for (Configuration& cfg : new_cfgs)
            train_set.push_back(cfg);
    }

    if (!tmp_cfg_fnm.empty()) // saving and loading the training set to make the configuration distrubuted more equally among processors. Otherwise istribution of configurations among processors is not computationally efficient  
    {
        // This is a snapshot of the entire training set, including old
        // samples. Appending it duplicates earlier frames at every update.
        if (mpi.rank == 0 && !ofstream(tmp_cfg_fnm, ios::binary | ios::trunc))
            ERROR("Cannot clear " + tmp_cfg_fnm);

        for (int rnk=0; rnk<mpi.size; rnk++)
        {
            if (mpi.rank == rnk)
            {
                ofstream ofs(tmp_cfg_fnm, ios::binary | ios::app);
                if (!ofs.is_open())
                    ERROR("Can't open output file \"" + tmp_cfg_fnm + "\"");
                for (Configuration& cfg : train_set)
                    if (cfg.size()) cfg.Save(ofs, Configuration::SAVE_GHOST_ATOMS |
                                                 Configuration::SAVE_NO_LOSS);
            }

            MPI_Barrier(mpi.comm);
        }

        train_set.clear();
        train_set = MPI_LoadCfgs(tmp_cfg_fnm);
    }

    p_trainer->Train(train_set);

    train_count++;

    Message("LOTF: MLIP's parameters update complete");
}

void LOTF::UpdateSelectionState()
{
    Message("LOTF: Updating selection state");

    new_cfgs.clear();
    entered.clear();
    p_selector->Reset();

    // Batch boundaries can involve collectives. A rank with fewer selected
    // configurations must still enter them at the same time as its peers.
    int local = (int)train_set.size(), longest = 0;
    MPI_Allreduce(&local, &longest, 1, MPI_INT, MPI_MAX, mpi.comm);
    Configuration empty;
    for (int i = 0; i < longest; ++i)
        p_selector->Process(i < local ? train_set[i] : empty);

    p_selector->Select();

    if (save_history)
        p_selector->Save(p_trainer->mlip_fitted_fnm + "." + to_string(step_count));
    else
        p_selector->Save(p_trainer->mlip_fitted_fnm);

    Message("LOTF: Selection state updated");
}

void LOTF::WriteCfgToFile(const Configuration& cfg)
{
    const string& base = p_selector->sampled_cfgs_fnm;
    if (shared_samples) {
        cfg.AppendToFile(base);
    } else {
        ofstream ofs(base + mpi.fnm_ending, ios::binary | ios::app);
        cfg.Save(ofs, mpi.size == 1 ? 0 : Configuration::SAVE_GHOST_ATOMS);
        if (!ofs) ERROR("Cannot write " + base + mpi.fnm_ending);
    }
}

void LOTF::UpdateMLIP()
{
    MPI_Allreduce(&sampled_count, &global_sampled_count, 1, MPI_INT, MPI_SUM, mpi.comm);
    if (!global_sampled_count) return;
    Select();

    int local_new_size = (int)new_cfgs.size();
    int global_new_size = 0;
    MPI_Allreduce(&local_new_size, &global_new_size, 1, MPI_INT, MPI_SUM, mpi.comm);
    if (global_new_size == 0)
        return;

    CalcAbInitio();
    Retrain();
    UpdateSelectionState();
}

void LOTF::CalcEFS(Configuration & cfg)
{
    step_count++;

    cfg.features["step"] = to_string(step_count);
    shared_samples = cfg.is_mpi_splited && p_selector->WholeFrame();
    const auto score = p_selector->Calculate(cfg);
    double global_max_grade = score.global;
    if (!cfg.is_mpi_splited && mpi.size > 1) {
        double local = score.sample;
        MPI_Allreduce(&local, &global_max_grade, 1, MPI_DOUBLE, MPI_MAX, mpi.comm);
    }
    if (score.sample < p_selector->threshold_sample)
        interp_cfg_count++;
    else {
        if (!shared_samples || mpi.rank == 0) ++sampled_count;
        ++extrap_cfg_count;
        WriteCfgToFile(cfg);
    }

    if (global_max_grade < p_selector->threshold_break)
    {
        p_mlip->CalcEFS(cfg);
        MTP_calcs_count++;
    }
    else
    {
        Message("LOTF: Maximal grade exceeded at step#" + to_string(step_count) + 
                ". Breaking calculations");
        UpdateMLIP();
        Message("LOTF: Mlip update is complete. Resuming calculations");

        // calculate EFS via mlip if necesary
        if (EFS_via_abinitio || cfg.p_void_pair || !cfg.has_forces())
        {
            p_mlip->CalcEFS(cfg);
            MTP_calcs_count++;
        }
    }

    MPI_Allreduce(&sampled_count, &global_sampled_count, 1, MPI_INT, MPI_SUM, mpi.comm);
    if (global_sampled_count > max_sampled_count)
    {
        Message("LOTF: Sampled configuration limit exceeded at step#" + to_string(step_count) +
                ". Breaking calculations");
        UpdateMLIP();
        Message("LOTF: Mlip update is complete. Resuming calculations");
    }

    std::stringstream logstrm1;
    logstrm1<< "\tLOTF: cfg# "      << p_selector->cfg_eval_count
            << "\tAbinitio_calcs "  << pot_calcs_count
            << "\tMTP_calcs "       << MTP_calcs_count
            << "\tSampled "         << extrap_cfg_count
            << "\tAccumulated "     << sampled_count
            << "\tTrained "         << train_count
            << std::endl;
    MLP_LOG(tagname, logstrm1.str());
}

