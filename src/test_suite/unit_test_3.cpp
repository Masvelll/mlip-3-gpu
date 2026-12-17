#include <fstream>
#include <iostream>
#include <algorithm>
#include <cstdlib>


#include <limits>
#include "../../src/common/utils.h"
#include "../../src/wrapper.h"
#include "../../src/configuration.h"
#include "../../src/drivers/basic_drivers.h"
#include "../../src/mtpr_trainer.h"
#ifdef MLIP_CUDA
#include "../gpu/mtpr_cuda_pot.h"
#endif

  
using namespace std;


#define FAIL(...) \
{std::string str("" __VA_ARGS__); \
std::cout << " failed!" << std::endl; \
if(!str.empty()) std::cout << std::endl << "Error message: " << str << std::endl; \
return false;}


// "MLIP_wrapper test1 (Recording cfgs, EFS via abinitio)"
bool utest_mw1()
{
    {ofstream ofs("temp/Track1.cfg"); }

    Settings settings;
    settings["mlip"] = "false";
    settings["write_cfgs"] = "true";
    settings["write_cfgs:to"] = "temp/Track1.cfg";
    Wrapper wrp(settings);

    CfgReader reader("Li_T450.cfgs", &wrp);
    reader.Run();

    ifstream ifs1("Li_T450.cfgs", ios::binary);
#ifndef MLIP_MPI
    ifstream ifs2("temp/Track1.cfg", ios::binary);
    Configuration cfg1, cfg2;
    while (cfg1.Load(ifs1))
    {
        cfg2.Load(ifs2);
        if (cfg1 != cfg2)
            FAIL();
    }
#else
    string fnm = "temp/Track1.cfg" + mpi.fnm_ending;
    ifstream ifs2(fnm, ios::binary);
    Configuration cfg1, cfg2;
    for( int cntr=0; cfg1.Load(ifs1); cntr++)
    {
        if (cntr%mpi.size == mpi.rank) {
        cfg2.Load(ifs2);
        if (cfg1 != cfg2)
            FAIL();
        }
    }
#endif
    return true;
}

// "MLIP_wrapper test2 (EFS via MTP, Recording cfgs, Error Monitoring)"
bool utest_mw2()
{
    {ofstream ofs("temp/Track2.cfg"); }
    {ofstream ofs("temp/delete_me.tmp"); }

    // update to the latest MTP-format
    //MTP mtp("MTP100_3all.mtp");
    //mtp.Save("MTP100_3all.mtp");

    Settings settings;
    settings["mlip"] = "true";
    settings["mlip:load_from"] = "MTP100_3all.mtp";
    settings["calculate_efs"] = "TRUE";
    settings["write_cfgs"] = "true";
    settings["write_cfgs:to"] = "temp/Track2.cfg";
    settings["check_errors"] = "true";
    settings["check_errors:report_to"] = "temp/errors.txt";
    settings["check_errors:log"] = "temp/errors.log";

    Wrapper wrp(settings);

    CfgReader reader("Li_T450.cfgs", &wrp);
    reader.max_cfg_cnt = 10;
    reader.Run();

    //cout << wrp.errmon.epa_aveabs() << endl << wrp.errmon.frc_aveabs() << endl << wrp.errmon.str_aveabs();
    if (
//      (wrp.errmon.cfg_cntr != 10) ||
        (fabs(wrp.p_errmon->epa_aveabs() - 0.000261901) > 1.0e-9) ||
        (fabs(wrp.p_errmon->frc_aveabs() - 0.00449916) > 1.0e-8) ||
        (fabs(wrp.p_errmon->str_aveabs() - 0.292422) > 1.0e-6)
        )
        FAIL();

    return true;
}

// "MLIP_wrapper test3 (Learning, Recording cfgs, EFS from ab-initio)"
bool utest_mw3()
{
    {ofstream ofs("temp/Track3.cfg"); }
    {ofstream ofs("temp/MTP9fitted.mtp"); }

    {
        Settings settings;
        settings["mlip"] = "true";
        settings["mlip:load_from"] = "MTP9.mtp";
        settings["fit"] = "TRUE";
        settings["fit:save_to"] = "temp/MTP9fitted.mtp";
        settings["fit:energy_weight"] = "1.0";
        settings["fit:force_weight"] = "0.001";
        settings["fit:stress_weight"] = "0.1";
        settings["fit:iteration_limit"] = "10";
        settings["fit:log"] = "temp/fitlog1.txt";
        settings["write_cfgs"] = "true";
        settings["write_cfgs:to"] = "temp/Track3.cfg";

        Wrapper wrp(settings);

        CfgReader reader("5cfgs.cfg", &wrp);
        reader.Run();
    }

    MLMTPR mtp("MTP9.mtp");
    Settings settings;
    settings["energy_weight"] = "1.0";
    settings["force_weight"] = "0.001";
    settings["stress_weight"] = "0.1";
    settings["iteration_limit"] = "10";
    settings["log"] = "temp/fitlog2.txt";

    MTPR_trainer lr(&mtp, settings);
    Configuration cfg;
    int cntr = 0;
    auto ts = MPI_LoadCfgs("5cfgs.cfg");
    lr.Train(ts);
    mtp.Save("temp/MTP9fitted.mtp2");

    ifstream ifs("5cfgs.cfg", ios::binary);
    cfg.Load(ifs);
    cfg.Load(ifs);
    cfg.Load(ifs);
    cfg.Load(ifs);    
    cfg.Load(ifs);
    Configuration cfg1(cfg), cfg2(cfg);
//    mtp.Load("temp/MTP9fitted.mtp2");
    mtp.CalcEFS(cfg1);

    MLMTPR mtp2("temp/MTP9fitted.mtp");
    mtp2.CalcEFS(cfg2);

    if (fabs(cfg1.energy - cfg2.energy) > 1.0e-10)
        FAIL("e1="+to_string(cfg1.energy) + ", e2="+to_string(cfg2.energy));
    if ((cfg1.stresses - cfg2.stresses).MaxAbs() > 1.0e-10)
        FAIL("sdiff="+to_string((cfg1.stresses - cfg2.stresses).MaxAbs()));

    return true;
} 

// "MLIP_wrapper test4 (Selection)"
bool utest_mw4()
{
    {ofstream ofs("temp/TS_9-1.cfg"); }

    Settings settings;
    settings["mlip"] = "true";
    settings["mlip:load_from"] = "MTP9fitted.mtp";
    settings["select"] = "TRUE";
    settings["select:threshold"] = "1.001";
    settings["select:batch_size"] = "999";
    settings["select:swap_limit"] = "10";
    settings["select:site_en_weight"] = "0.0";
    settings["select:energy_weight"] = "1.0";
    settings["select:force_weight"] = "0.0";
    settings["select:stress_weight"] = "0.0";
    settings["select:save_selected_to"] = "temp/TS_9-1.cfg";
    settings["select:weight_scaling"] = "0";

    {
        Wrapper wrp(settings);

        CfgReader reader("126cfgs1type.cfg", &wrp);
        reader.Run();
    }

    MLMTPR mtp("MTP9fitted.mtp");
    settings["threshold"] = "1.001";
    settings["batch_size"] = "999";
    settings["site_en_weight"] = "0.0";
    settings["energy_weight"] = "1.0";
    settings["force_weight"] = "0.0";
    settings["stress_weight"] = "0.0";
    settings["weight_scaling"] = "0";
    CfgSelection mv(&mtp, settings);

    Configuration cfg;
    int cntr = 0;
    for (ifstream ifs("126cfgs1type.cfg", ios::binary); cfg.Load(ifs); cntr++)
        if (cntr%mpi.size==mpi.rank)
            mv.Process(cfg);
    Configuration foo;
    if (cntr%mpi.size!=0 && mpi.rank>=cntr%mpi.size)
        mv.Process(foo);
    mv.Select(10);
    mv.SaveSelected("temp/TS_9-2.cfg");

    if (mpi.rank == 0)
    {
        ifstream ifs1("temp/TS_9-1.cfg", ios::binary);
        ifstream ifs2("temp/TS_9-2.cfg", ios::binary);
        Configuration cfgg1, cfgg2;
        while (cfgg1.Load(ifs1))
        {
            cfgg2.Load(ifs2);
            mtp.CalcEFS(cfgg1);
            mtp.CalcEFS(cfgg2);
            if (cfgg1.energy != cfgg2.energy)
                FAIL();
        }
    }
    return true;
}

// "MLIP_wrapper test5 (Loading selection + Sampling)"
bool utest_mw5()
{
    { ofstream ofs("temp/TS61-1.cfg"+mpi.fnm_ending, ios::binary); }
    { ofstream ofs("temp/TS61-3.cfg"+mpi.fnm_ending, ios::binary); }

    int cntr = 0;
    Configuration cfg;

    Settings settings;
    MLMTPR mtp("MTP61.mtp");
    CfgSelection mv2(&mtp, settings); // default selection settings
    mv2.LoadSelected("TS61-1.cfgs");
    mv2.Save("temp/test.mvs");
    settings["save_extrapolative_to"] = "temp/TS61-3.cfg";
    settings["threshold_save"] = "2.1";
    settings["threshold_break"] = "9999999999.";
    CfgSampling mv(mv2, settings);

    auto cfgs = MPI_LoadCfgs("Ti4MVtest.cfg");
    for (auto& cfg : cfgs)
        mv.Evaluate(cfg);

    {
        Settings settings;
        settings["mlip"] = "true";
        settings["mlip:load_from"] = "temp/test.mvs";
        settings["extrapolation_control"] = "TRUE";
        settings["extrapolation_control:save_extrapolative_to"] = "temp/TS61-1.cfg";
        settings["extrapolation_control:threshold_save"] = "2.1";
        settings["extrapolation_control:threshold_break"] = "9999999999.";

        Wrapper wrp(settings);
        CfgReader reader("Ti4MVtest.cfg", &wrp);
        reader.Run();
    }

#ifdef MLIP_MPI
    ifstream ifs1("temp/TS61-3.cfg"+mpi.fnm_ending, ios::binary);
    ifstream ifs2("temp/TS61-1.cfg"+mpi.fnm_ending, ios::binary);
#else
    ifstream ifs1("temp/TS61-3.cfg", ios::binary);
    ifstream ifs2("temp/TS61-1.cfg", ios::binary);
#endif
    Configuration cfgg1, cfgg2;
    for (int count=1; cfgg1.Load(ifs1); count++) 
    {
        cfgg2.Load(ifs2);
        if (cfgg1 != cfgg2)
            FAIL();
    }
    return true;
}

// "MLIP_wrapper test6 (Breaking treshold test)"
bool utest_mw6()
{
    {ofstream ofs("temp/TS_break.cfgs"); }
    {ofstream ofs("temp/test2.mvs"); }
    //{ofstream ofs("temp/MTP9lotf.mtp"); }
    //{ofstream ofs("temp/delete_me.tmp"); }
    //{ofstream ofs("temp/TS9lotf.cfg"); }

    MLMTPR mtp("MTP9fitted.mtp");

    Settings settings;
    //settings["select:threshold"] = "1.1"; 

    CfgSelection mv(&mtp, settings.ExtractSubSettings("select"));
    ////CfgSelection mv(&mtp, 0.000001, 1.1, 1.000001);
    mv.LoadSelected("B-1.cfgs");
    mv.Save("temp/test2.mvs");

    ////mv.threshold_select = 2.0;
    ////mv.Save("test2.mvs");
    ////mv.SaveSelected("temp/test7.cfg");
    int proc_err = 0;

    settings["mlip:load_from"] = "temp/test2.mvs";
    settings["mlip"] = "true";
    settings["calculate_efs"] = "TRUE";                             // Enables/disables EFS calculation by MTP (disabled learning may be usefull in pure learning/selection regime for best performance)
    settings["extrapolation_control"] = "TRUE";                                    // Activates/deactivates selection (active learning engine)
    settings["extrapolation_control:threshold_save"] = "4.0";                           // Selection threshold - maximum allwed extrapolation level
    settings["extrapolation_control:threshold_break"] = "30.0";                    // Selection threshold - maximum allwed extrapolation level
    settings["extrapolation_control:save_extrapolative_to"] = "temp/TS_break.cfgs";      // Selected configurations will be saved in this file after selection is complete. No configuration saved if not specified
    settings["extrapolation_control:add_grade_feature"] = "true";
    settings["abinitio"] = "FALSE";

    Wrapper wrp(settings);

    CfgReader reader("B.cfgs", &wrp);
    try
    {
        reader.Run();
    }
    catch (MlipException& excp)
    {
        if (excp.What() != (string)"Breaking threshold exceeded (MV-grade: 29.213068)")
        {
            cout << endl << excp.What() << "|" << endl;
            cout << "Breaking threshold exceeded (MV-grade: 29.213068)" << "|" << endl;
            proc_err=1;
        }
    }

    auto cfgs = LoadCfgs("temp/TS_break.cfgs"+mpi.fnm_ending);

    for (int i=0; i<cfgs.size(); i++)
    {
        if (stod(cfgs[i].features["MV_grade"]) < stod(settings["extrapolation_control:threshold_save"]))
            proc_err=1;
        if (stod(cfgs[i].features["MV_grade"]) > stod(settings["extrapolation_control:threshold_break"]) &&
            cfgs[i].features["MV_grade"] != "29.213068")
            proc_err=1;
    }

    int error = proc_err;

    MPI_Allreduce(&proc_err, &error, 1, MPI_INT, MPI_MAX, mpi.comm);

    if (error>0)
        FAIL();

    return true;
}

// "MLIP_wrapper test7 (LOTF)"
bool utest_mw7()
{
    {ofstream ofs("temp/test2.mvs"+mpi.fnm_ending); }
    {ofstream ofs("temp/MTP9lotf.mtp"); }
    {ofstream ofs("temp/ts_temp.cfg"); }
    {ofstream ofs("temp/lotf_sampled.cfg"+mpi.fnm_ending); }
    {ofstream ofs("temp/MTP9lotf_check.mtp"); }
    {ofstream ofs("temp/TS9lotf_check.cfgs"+mpi.fnm_ending); }

    {
        Settings settings;

        settings["mlip"] = "true";
        settings["mlip:load_from"] = "MTP9.mtp";
        settings["calculate_efs"] = "TRUE";                             // Enables/disables EFS calculation by MTP (disabled learning may be usefull in pure learning/selection regime for best performance)
        settings["fit"] = "TRUE";                           // Enables/disables MTP learning
        settings["fit:save_to"] = "temp/MTP9lotf.mtp";            // Output MTP file name (for trained MTP)
        settings["fit:energy_weight"] = "1.0";                      // Weight for energy equation in fitting procedure
        settings["fit:force_weight"] = "0.01";                      // Weight for forces equations in fitting procedure
        settings["fit:stress_weight"] = "0.1";                      // Weight for stresses equations in fitting procedure
        settings["fit:scale_by_force"] = "0.0";                     // Experimental setting. It is recommended to set it 0.0
        settings["fit:iteration_limit"] = "2";                     // Experimental setting. It is recommended to set it 0.0
        settings["select"] = "TRUE";                            // Activates/deactivates selection (active learning engine)
        settings["select:site_en_weight"] = "0.0";                      // Weight for site energy equations in selection procedure
        settings["select:energy_weight"] = "1.0";                       // Weight for energy equation in selection procedure
        settings["select:force_weight"] = "0.0";                        // Weight for forces equations in selection procedure
        settings["select:stress_weight"] = "0.0";                       // Weight for stresses equations in selection procedure
        settings["select:weight_scaling"] = "0.0";                       // Weight for stresses equations in selection procedure
        settings["select:save_selected_to"] = "temp/lotf_selected.cfg";                       // Weight for stresses equations in selection procedure
        settings["extrapolation_control"] = "true";                       // FALSE - pass to driver QM data for EFS when learning occurs, TRUE - only MLIP-calculated data will be passed to driver
        settings["extrapolation_control:threshold_save"] = "2.0";
        settings["extrapolation_control:threshold_break"] = "222.0";
        settings["extrapolation_control:save_extrapolative_to"] = "temp/lotf_sampled.cfg";
        settings["lotf"] = "true";                       // FALSE - pass to driver QM data for EFS when learning occurs, TRUE - only MLIP-calculated data will be passed to driver
        settings["lotf:fit_to_active_set"] = "FALSE";                       // FALSE - pass to driver QM data for EFS when learning occurs, TRUE - only MLIP-calculated data will be passed to driver
        settings["lotf:efs_only_by_mlip"] = "FALSE";                       // FALSE - pass to driver QM data for EFS when learning occurs, TRUE - only MLIP-calculated data will be passed to driver
        settings["lotf:sampling_limit"] = "20";                       // FALSE - pass to driver QM data for EFS when learning occurs, TRUE - only MLIP-calculated data will be passed to driver
        settings["lotf:save_ts_to"] = "temp/ts_temp.cfg";                       // FALSE - pass to driver QM data for EFS when learning occurs, TRUE - only MLIP-calculated data will be passed to driver
        settings["lotf:save_updates"] = "true";                       // FALSE - pass to driver QM data for EFS when learning occurs, TRUE - only MLIP-calculated data will be passed to driver
        settings["abinitio"] = "true";
        settings["abinitio:input_file"] = "foo";
        settings["abinitio:output_file"] = "foo";
        settings["abinitio:start_command"] = "foo";

        Wrapper wrp(settings);
        delete wrp.p_abinitio;
        wrp.p_abinitio = wrp.p_lotf->p_abinitio = new VoidPotential;
        CfgReader reader("B-2.cfgs", &wrp);
        reader.Run();
	}

    MPI_Barrier(mpi.comm); // some process may start reading "temp/MTP9lotf.mtp" until it is written

    MLMTPR mtp1("temp/MTP9lotf.mtp");
    MLMTPR mtp2("MTP9lotf_check.mtp");
    ifstream ifss("B-2.cfgs", ios::binary);
	Configuration cfgg1, cfgg2;
    cfgg1.Load(ifss);
    cfgg2 = cfgg1;
    mtp1.CalcEFS(cfgg1);
    mtp2.CalcEFS(cfgg2);
    if (fabs(cfgg1.energy - cfgg2.energy)/cfgg1.size() > 1.0e-1)
        FAIL();
    
    return true;
}

//// "MLIP_wrapper test8 (LOTF)"
//bool utest_mw8()
//{
//    {ofstream ofs("temp/MTP9state.mtp"); }
//    {ofstream ofs("temp/MTP9lotf.mtp"); }
//    {ofstream ofs("temp/ts_temp.cfg"); }
//    {ofstream ofs("temp/lotf_sampled.cfg"+mpi.fnm_ending); }
//    {ofstream ofs("temp/MTP9lotf_check.mtp"); }
//    {ofstream ofs("temp/TS9lotf_check.cfgs"+mpi.fnm_ending); }
//
//    Settings settings1;
//
//    MLMTPR mtp("MTP9fitted.mtp");
//    settings1["select:site_en_weight"] = "0.0";                      // Weight for site energy equations in selection procedure
//    settings1["select:energy_weight"] = "1.0";                       // Weight for energy equation in selection procedure
//    settings1["select:force_weight"] = "0.0";                        // Weight for forces equations in selection procedure
//    settings1["select:stress_weight"] = "0.0";                       // Weight for stresses equations in selection procedure
//    settings1["select:weight_scaling"] = "0.0";                       // Weight for stresses equations in selection procedure
//    CfgSelection sel(&mtp, settings1.ExtractSubSettings("select"));
//    sel.LoadSelected("B-2.cfgs");
//    sel.Save("temp/MTP9state.mtp");
//
//    Settings settings;
//
//    settings["mlip"] = "true";
//    settings["mlip:load_from"] = "temp/MTP9state.mtp";
//    settings["calculate_efs"] = "TRUE";                             // Enables/disables EFS calculation by MTP (disabled learning may be usefull in pure learning/selection regime for best performance)
//    settings["fit"] = "TRUE";                           // Enables/disables MTP learning
//    settings["fit:energy_weight"] = "1.0";                      // Weight for energy equation in fitting procedure
//    settings["fit:force_weight"] = "0.01";                      // Weight for forces equations in fitting procedure
//    settings["fit:stress_weight"] = "0.1";                      // Weight for stresses equations in fitting procedure
//    settings["fit:scale_by_force"] = "0.0";                     // Experimental setting. It is recommended to set it 0.0
//    settings["fit:iteration_limit"] = "2";                     // Experimental setting. It is recommended to set it 0.0
//    settings["select"] = "TRUE";                            // Activates/deactivates selection (active learning engine)
//    settings["select:batch_size"] = "99999";                            // Activates/deactivates selection (active learning engine)
//    settings["extrapolation_control"] = "true";                       // FALSE - pass to driver QM data for EFS when learning occurs, TRUE - only MLIP-calculated data will be passed to driver
//    settings["extrapolation_control:threshold"] = "2.0";
//    settings["extrapolation_control:threshold_break"] = "222.0";
//    settings["lotf"] = "true";                       // FALSE - pass to driver QM data for EFS when learning occurs, TRUE - only MLIP-calculated data will be passed to driver
//    settings["lotf:fit_to_active_set"] = "FALSE";                       // FALSE - pass to driver QM data for EFS when learning occurs, TRUE - only MLIP-calculated data will be passed to driver
//    settings["lotf:efs_only_by_mlip"] = "FALSE";                       // FALSE - pass to driver QM data for EFS when learning occurs, TRUE - only MLIP-calculated data will be passed to driver
//    settings["lotf:sampling_limit"] = "20";                       // FALSE - pass to driver QM data for EFS when learning occurs, TRUE - only MLIP-calculated data will be passed to driver
//    settings["abinitio"] = "true";
//    settings["abinitio:input_file"] = "foo";
//    settings["abinitio:output_file"] = "foo";
//    settings["abinitio:start_command"] = "foo";
//    settings["check_errors"] = "true";
//    settings["check_errors:report_to"] = "temp/lotf_errep.txt";
//
//    Wrapper wrp(settings);
//    delete wrp.p_abinitio;
//    wrp.p_abinitio = wrp.p_lotf->p_abinitio = new VoidPotential;
//    CfgReader reader("B.cfgs", &wrp);
//    reader.Run();
//    wrp.Release();
//
//    wrp.p_lotf->p_selector->Save("temp/MTP9lotf.mtp");
//
//    MLMTPR mtp1("temp/MTP9lotf.mtp");
//    MLMTPR mtp2("MTP9lotf_check.mtp");
//    ifstream ifss("B-2.cfgs", ios::binary);
//    Configuration cfgg1, cfgg2;
//    cfgg1.Load(ifss);
//    cfgg2 = cfgg1;
//    mtp1.CalcEFS(cfgg1);
//    mtp2.CalcEFS(cfgg2);
//    //if (fabs(cfgg1.energy - cfgg2.energy)/cfgg1.size() > 1.0e-0)
//    //    FAIL();
//
//    return true;
//}


// Exercise two selection updates without external reference calculations.
// An uneven partition also covers ranks holding only ghosts.
bool utest_active_updates()
{
    class RecordingTrainer : public AnyTrainer {
    public:
        int calls = 0;
        bool expect_ghost = false;
        bool valid = true;
        void Train(std::vector<Configuration>& set) override
        {
            ++calls;
            int local = 0, total = 0;
            for (const auto& cfg : set) {
                if (!cfg.size()) continue;
                ++local;
                valid &= cfg.size() == 2 && cfg.has_energy() && cfg.has_forces();
                valid &= cfg.ghost_inds.size() == (expect_ghost ? 1u : 0u);
            }
            MPI_Allreduce(&local, &total, 1, MPI_INT, MPI_SUM, mpi.comm);
            valid &= total == calls;
        }
    };
    MLMTPR model("MTP9fitted.mtp");
    for (bool by_site : {false, true}) {
        for (bool replace : {false, true}) {
            RecordingTrainer trainer;
            trainer.expect_ghost = by_site && mpi.size > 1;
            trainer.p_mlip = &model;
            trainer.mlip_fitted_fnm = "temp/update.mtp";
            Settings options;
            options["save_extrapolative_to"] = "temp/update-samples.cfg";
            options["threshold_save"] = "0.1";
            options["threshold_break"] = "0.5";
            CfgSampling sampler(&model, "", options);
            sampler.MV_ene_cmpnts_weight = by_site ? 0 : 1;
            sampler.MV_nbh_cmpnts_weight = by_site ? 1 : 0;
            sampler.Reset();
            sampler.batch_size = 1;
            Settings training;
            training["fit_to_active_set"] = replace ? "true" : "false";
            if (!replace) training["save_ts_to"] = "temp/update-set.cfg";
            LOTF learner(&model, &sampler, &trainer, training);
            for (double distance : {2.1, 3.2}) {
                Configuration cfg;
                cfg.resize(2);
                cfg.pos(0) = Vector3(0., 0., 0.);
                cfg.pos(1) = Vector3(distance, 0., 0.);
                cfg.type(0) = cfg.type(1) = 0;
                cfg.InitNbhs(model.CutOff());
                cfg.is_mpi_splited = mpi.size > 1;
                for (int i = 1; i >= 0; --i) {
                    if (i % mpi.size == mpi.rank) continue;
                    cfg.ghost_inds.insert(i);
                    cfg.nbhs.erase(cfg.nbhs.begin()+i);
                }
                learner.CalcEFS(cfg);
            }
            learner.UpdateMLIP();  // no new samples
            if (!trainer.valid || trainer.calls != 2) FAIL("Wrong training data after a split update");
        }
    }
    return true;
}

bool utest_site_grade()
{
    // An identity inverse gives one owner for each nonzero column, even
    // when some ranks have no columns or the split has a remainder.
    for (int width : {2, 7}) {
        MaxVol identity(width, 1.0);
        vector<double> rows(2*width, 0.0);
        for (int k = 0; k < width; ++k) {
            rows[k] = 1.0;
            rows[width+k] = -2.0;
            double local = identity.SharedRowsLocalMax(rows.data(), 2);
            double sum = 0;
            MPI_Allreduce(&local, &sum, 1, MPI_DOUBLE, MPI_SUM, mpi.comm);
            if (sum != 2.0) FAIL("Expected one owner of a shared projection column");
            rows[k] = rows[width+k] = 0.0;
        }
    }

    MLMTPR model("MTP9fitted.mtp");
    CfgSampling sampler(&model, "", Settings());
    sampler.MV_ene_cmpnts_weight = 0;
    sampler.MV_nbh_cmpnts_weight = 1;
    sampler.Reset();
    Configuration cfg;
    cfg.resize(2);
    cfg.type(0) = cfg.type(1) = 0;
    cfg.pos(0) = Vector3(0., 0., 0.);
    cfg.pos(1) = Vector3(2., 0., 0.);
    const double grade = sampler.Grade(cfg);
    auto& mv = sampler.maxvol;
    const int n = model.CoeffCount();
    mv.B.resize(cfg.nbhs.size(), n);
    for (size_t i = 0; i < cfg.nbhs.size(); ++i) {
        vector<double> row;
        model.CalcSiteEnergyGrad(cfg.nbhs[i], row);
        copy(row.begin(), row.end(), mv.B.data() + i*n);
    }
    if (fabs(grade - mv.CalcSwapGrade()) > 1.e-12*grade)
        FAIL("Sampling and selection grades disagree");
    mv.B(0,0) = numeric_limits<double>::quiet_NaN();
    if (isfinite(mv.RowGrades(mv.B.data(), mv.B.size1)))
        FAIL("A non-finite row must not be hidden by a finite grade");
    mv.B.resize(0, n);
    for (auto& site : cfg.nbhs) {
        double g = sampler.Grade(site);
        if (!(g > 0) || fabs(g - cfg.nbh_grades(site.my_ind)) > 1.e-9*g)
            FAIL("Individual and batched grades disagree");
    }
    return true;
}

// Compare every coefficient, not only the largest element of a projection.
// Include the frozen region of the repulsive basis and an isolated site.
bool utest_grade_derivatives()
{
    class Probe : public MLMTPR {
    public:
        using MLMTPR::MLMTPR;
        using MLMTPR::CalcSiteEnergyDersFlat;
    };
    for (const char* path : {"MTP9fitted.mtp", "learned.mtp", "PdAg_20g_str.mtp", "sparse_single.mtp"}) {
        Probe model(path);
        Configuration cfg;
        cfg.resize(9);
        cfg.pos(0) = Vector3(0., 0., 0.);
        cfg.pos(1) = Vector3(1.7, 0.1, 0.2);
        cfg.pos(2) = Vector3(0.5, 2.4, -0.3);
        cfg.pos(3) = Vector3(-0.3, -0.7, 2.3);
        cfg.pos(4) = Vector3(1.9, 2.2, 1.4);
        cfg.pos(5) = Vector3(-2.2, 1.9, 0.3);
        cfg.pos(6) = Vector3(3.1, -0.3, 2.2);
        cfg.pos(7) = Vector3(0.7, -2.0, -0.8);
        cfg.pos(8) = Vector3(12., 0., 0.);
        for (int i = 0; i < cfg.size(); ++i)
            cfg.type(i) = model.atomic_numbers[i % model.species_count];

        Array1D energy, reference, fused(model.CoeffCount());
        Array3D forces, stresses, directional;
        model.CalcEFSGrads(cfg, energy, forces, stresses);
        model.CalcStressesGrads(cfg, directional);
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b)
                for (int k = 0; k < model.CoeffCount(); ++k) {
                    const double v = stresses(a,b,k);
                    if (!(fabs(directional(a,b,k)-v) <= 1.e-9*(1+fabs(v))))
                        FAIL("Wrong directional stress derivative");
                }
        for (auto& site : cfg.nbhs) {
            model.CalcSiteEnergyGrad(site, reference);
            if (!model.CalcSiteEnergyDersFlat(site, fused.data())) FAIL("Expected flat evaluator");
            for (int k = 0; k < model.CoeffCount(); ++k)
                if (!(fabs(fused[k]-reference[k]) <= 1.e-10*(1+fabs(reference[k]))))
                    FAIL("Wrong graded site derivative");
        }
    }
    return true;
}

bool utest_mtpr_reload()
{
    MLMTPR reused("fe_mag.mtp");
#ifdef MLIP_CUDA
    MLMTPR_cuda device("MTP9fitted.mtp", false, true);
    const bool active = device.GpuActive();
#endif
    // Alternate models with and without explicit scaling, coefficients
    // and magnetic terms. Keep the same number of neighbors across loads.
    for (const char* path : {"MTP9fitted.mtp", "PdAg_20g_str.mtp", "sparse_single.mtp", "learned.mtp"}) {
        MLMTPR fresh(path);
        reused.Load(path);
        if (reused.p_MagneticBasis || reused.mbasis_size != 1 || reused.scaling != fresh.scaling ||
            reused.atomic_numbers != fresh.atomic_numbers || reused.regression_coeffs != fresh.regression_coeffs)
            FAIL("Reload retained data from an earlier potential");

        Configuration cfg;
        cfg.resize(4);
        for (int i = 0; i < cfg.size(); ++i) {
            cfg.pos(i) = Vector3(2.4*(i%2), 2.5*(i/2), 0.);
            cfg.type(i) = fresh.atomic_numbers[i%fresh.species_count];
        }
        fresh.CalcEFS(cfg);
        Array1D reference, actual;
        fresh.CalcEnergyGrad(cfg, reference);
        reused.CalcEnergyGrad(cfg, actual);
        if (actual != reference) FAIL("Reload changed the energy gradient");
        const double energy = cfg.energy;
        reused.CalcEFS(cfg);
        if (cfg.energy != energy) FAIL("Reload changed the energy");
#ifdef MLIP_CUDA
        device.Load(path);
        const MtprFlatPot& flat = device.flat_pot();
        if (device.GpuActive() != active || flat.C != fresh.species_count ||
            flat.K != fresh.radial_func_count || flat.scaling != fresh.scaling ||
            flat.coeffs != device.Coeff())
            FAIL("Reload retained an old CUDA model");
        device.CalcEFS(cfg);
        if (device.GpuActive() != active || !(fabs(cfg.energy-energy) <= 1.e-9*(1+fabs(energy))))
            FAIL("Reload changed the CUDA energy");
#endif
    }
    return true;
}

bool utest_cpu_site_batches()
{
    // Cover short and partial blocks, a separate atom with no neighbors,
    // mixed types, distances below and at the repulsive minimum, and
    // changes to the potential between calls using the same workspace.
    auto equal = [](double a, double b) {
        return fabs(a-b) <= 1.e-12 * (1 + std::max(fabs(a), fabs(b)));
    };
    for (const char* path : {"MTP9fitted.mtp", "PdAg_20g_str.mtp", "sparse_single.mtp"}) {
        MLMTPR model(path);
        for (int n : {17, 3, 4, 15, 1, 8, 13, 14, 2, 11, 10}) {
            Configuration cfg;
            cfg.resize(n);
            cfg.has_site_energies(true);
            for (int i = 0; i < n; ++i) {
                cfg.type(i) = model.atomic_numbers[(i*5 + n) % model.species_count];
                cfg.pos(i) = Vector3(1.7*(i%3), 1.8*((i/3)%3), 2.1*(i/9));
            }
            if (n > 2) cfg.pos(1) = Vector3(model.p_RadialBasis->min_val, 0., 0.);
            // Both members of the two-site batch must contribute forces.
            if (n != 2) cfg.pos(n-1) = Vector3(14., 0., 0.);
            if (n == 13) cfg.pos(n-1) = Vector3(model.CutOff(), 0., 0.);
            cfg.InitNbhs(model.CutOff());
            std::reverse(cfg.nbhs.begin(), cfg.nbhs.end());
            model.regression_coeffs[0] *= 1.001;
            model.scaling *= 0.999;
            Configuration ref = cfg;
            model.fast_site_energy = false;
            model.CalcEFS(ref);
            model.fast_site_energy = true;
            model.CalcEFS(cfg);
            if (!equal(cfg.energy, ref.energy)) FAIL("Wrong batched energy");
            if (model.buff_se_ders_wrt_magmom_neigh_.size() != size_t(cfg.nbhs.back().count))
                FAIL("Stale final neighborhood");
            for (int i = 0; i < n; ++i) {
                if (!equal(cfg.site_energy(i), ref.site_energy(i))) FAIL("Wrong batched site energy");
                for (int a = 0; a < 3; ++a)
                    if (!equal(cfg.force(i,a), ref.force(i,a))) FAIL("Wrong batched force");
            }
            for (int a = 0; a < 3; ++a)
                for (int b = 0; b < 3; ++b)
                    if (!equal(cfg.stresses[a][b], ref.stresses[a][b])) FAIL("Wrong batched stress");

            // Give the direct LAMMPS path every pair, including the skin,
            // a pair at the cutoff, and a special-bond bit on every index.
            vector<int> ilist(n), types(n), nn(n,n-1);
            vector<vector<int>> edges(n);
            vector<int*> first(n);
            vector<double*> x(n), forces(n);
            vector<Vector3> buf(n, Vector3(1., 1., 1.));
            vector<double> per_site(n);
            double e, str[9];
            for (int i = 0; i < n; ++i) {
                ilist[i] = cfg.nbhs[i].my_ind;
                x[i] = &cfg.pos(i,0);
                types[i] = cfg.type(i)+1;
                forces[i] = &buf[i][0];
                for (int j = 0; j < n; ++j)
                    if (i != j) edges[i].push_back(j | 0x40000000);
                first[i] = edges[i].data();
            }
            if (!model.CalcEFSLammps(n, n, ilist.data(), nn.data(), first.data(), x.data(),
                                     types.data(), forces.data(), e, str, per_site.data()))
                FAIL("Direct LAMMPS evaluation unavailable");
            if (!equal(e, ref.energy)) FAIL("Wrong direct energy");
            if (model.buff_site_energy_ders_.size() != size_t(cfg.nbhs.back().count))
                FAIL("Stale final LAMMPS neighborhood");
            for (int i = 0; i < n; ++i) {
                if (!equal(per_site[i], ref.site_energy(i))) FAIL("Wrong direct site energy");
                for (int a = 0; a < 3; ++a)
                    if (!equal(buf[i][a], 1.+ref.force(i,a))) FAIL("Wrong direct force");
            }
            for (int a = 0; a < 3; ++a)
                for (int b = 0; b < 3; ++b)
                    if (!equal(str[3*a+b], ref.stresses[a][b])) FAIL("Wrong direct stress");

            const int width = model.CoeffCount();
            vector<double> frame(width), rows(size_t(n)*width), total, site;
            model.CalcEnergyGrad(cfg, total);
            for (int mask : {1, 2, 3}) {
                fill(frame.begin(), frame.end(), -5.0);
                fill(rows.begin(), rows.end(), -5.0);
                if (!model.CalcGradeRows(cfg.nbhs, mask&1 ? frame.data() : nullptr,
                                         mask&2 ? rows.data() : nullptr)) {
                    const char* mode = std::getenv("MLIP_FLAT_CHAIN");
                    if (mode && string(mode) == "0") break;
                    FAIL("Expected batched parameter derivatives");
                }
                if (mask&1)
                    for (int k = 0; k < width; ++k)
                        if (!equal(frame[k], total[k])) FAIL("Wrong frame derivative");
                if (mask&2)
                    for (int i = 0; i < n; ++i) {
                        model.CalcSiteEnergyGrad(cfg.nbhs[i], site);
                        for (int k = 0; k < width; ++k)
                            if (!equal(rows[size_t(i)*width+k], site[k])) FAIL("Wrong site derivative");
                    }
            }
        }
    }
    // A custom evaluator must still receive every site.
    struct Custom : MLMTPR {
        using MLMTPR::MLMTPR;
        int calls = 0;
        void CalcSiteEnergyDers(const Neighborhood& nbh) override
        {
            ++calls;
            MLMTPR::CalcSiteEnergyDers(nbh);
        }
    } custom("sparse_single.mtp");
    Configuration cfg;
    cfg.resize(11);
    for (int i = 0; i < cfg.size(); ++i) {
        cfg.type(i) = custom.atomic_numbers[i%custom.species_count];
        cfg.pos(i) = Vector3(2.5*i, 0., 0.);
    }
    custom.CalcEFS(cfg);
    if (custom.calls != cfg.size()) FAIL("Skipped a custom site evaluator");
    vector<double> frame(custom.CoeffCount(), -1);
    if (custom.CalcGradeRows(cfg.nbhs, frame.data(), nullptr) || frame[0] != -1)
        FAIL("Skipped a custom gradient evaluator");
    return true;
}

bool utest_reference_geometry()
{
    Settings settings;
    settings["input_file"] = "unused.in";
    settings["output_file"] = "unused.out";
    settings["start_command"] = "unused";
    ExternalPotential reference(settings);
    const string err = "temp/geometry" + mpi.fnm_ending;
    Configuration a;
    a.resize(2);
    a.type(0) = a.type(1) = 0;
    a.pos(0) = Vector3(0., 0., 0.);
    a.pos(1) = Vector3(2., 0., 0.);
    a.ghost_inds.insert(1);
    Configuration b = a;
    if (!reference.CheckCfgNotChanged(a, b, err)) FAIL("Identical fragments rejected");
    b.pos(1,0) += 0.1;
    if (reference.CheckCfgNotChanged(a, b, err)) FAIL("Displaced ghost accepted");
    a.ghost_inds.clear();
    a.lattice = Matrix3(10.,0.,0., 1.,10.,0., 0.,0.,10.);
    b = a;
    b.pos(1) += Vector3(1.,10.,0.);
    if (!reference.CheckCfgNotChanged(a, b, err)) FAIL("Wrapped coordinate rejected");
    b.pos(1,0) += 0.1;
    if (reference.CheckCfgNotChanged(a, b, err)) FAIL("Displaced atom accepted");
    b.resize(3);
    b.type(2) = 0;
    b.pos(2) = Vector3(3.,0.,0.);
    if (reference.CheckCfgNotChanged(a, b, err)) FAIL("Extra atom accepted");
    return true;
}
