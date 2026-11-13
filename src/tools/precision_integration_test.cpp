// Stage 3: exercise production dispatch against the independently wired Stage 1 evaluator.
#include "precision_mtpr.h"
#include "../mtpr_trainer.h"
#include <cmath>
#include <cstdio>

static void equal(double a, double b) {
    if (!std::isfinite(a) || !std::isfinite(b) || a != b)
        ERROR("Precision dispatch differs from study evaluator (or returned nonfinite output)");
}
static void equal(const Configuration& a, const Configuration& b) {
    equal(a.energy, b.energy);
    for (int i=0; i<a.size(); ++i) for (int k=0;k<3;++k) equal(a.force(i,k),b.force(i,k));
    for (int j=0;j<3;++j) for (int k=0;k<3;++k) equal(a.stresses[j][k],b.stresses[j][k]);
}
int main(int argc, char** argv) {
#ifdef MLIP_MPI
    MPI_Init(&argc,&argv); mpi.InitComm(MPI_COMM_WORLD);
#endif
    int rc=0;
    try {
        if(argc!=3) ERROR("usage: precision_integration_test potential cfgs");
        MLMTPR pot(argv[1]); MLMTPR_prec reference(argv[1]);
        auto cfgs=LoadCfgs(argv[2]);
        if(cfgs.empty()) ERROR("Empty test set");
        if(cfgs.size()>3) cfgs.resize(3);
        const char* modes[]={"64","32","p32e","m2","64"};
        const int variants[]={-1,1,6,3,-1};
        for(int v=0;v<5;++v) {
            pot.SetInferencePrecision(modes[v]); reference.variant=variants[v];
            for(auto cfg:cfgs) {
                Configuration ref=cfg;
                pot.CalcEFS(cfg); reference.CalcEFS(ref); equal(cfg,ref);
            }
        }
        bool rejected=false;
        try { pot.SetInferencePrecision("typo"); } catch(const MlipException&) {rejected=true;}
        if(!rejected) ERROR("Unknown precision accepted");
        pot.fast_site_energy=false; rejected=false;
        try {pot.SetInferencePrecision("m2");} catch(const MlipException&) {rejected=true;}
        if(!rejected) ERROR("Mixed precision accepted without fast evaluator");
        pot.fast_site_energy=true; pot.SetInferencePrecision("p32e"); rejected=false;
        try {pot.CalcEFSForGrad(cfgs[0]);} catch(const MlipException&) {rejected=true;}
        if(!rejected) ERROR("Mixed precision gradient accepted");
        std::printf("PASS production precision dispatch, switching, and guards: %s\n",argv[1]);
    } catch(const MlipException& e) {std::fprintf(stderr,"%s\n",e.What());rc=1;}
#ifdef MLIP_MPI
    MPI_Finalize();
#endif
    return rc;
}
