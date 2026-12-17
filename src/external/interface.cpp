/*   MLIP is a software for Machine Learning Interatomic Potentials
 *   MLIP is released under the "New BSD License", see the LICENSE file.
 *   Contributors: Evgeny Podryabinkin
 */


#include "../wrapper.h"
#ifdef MLIP_CUDA
#include "../gpu/mtpr_cuda_pot.h"
#endif


using namespace std;


// Initilizes MLIP
#ifndef MLIP_MPI
#   define MPI_Comm int
#endif


void* MLIP_init(std::map<std::string, std::string> setup,  // settings filename
                double& rcut,                // MLIP's cutoff radius returned to LAMMPS (may be used for parallelization or acceleration)
                MPI_Comm& world,
                void (*CallbackComm)(void*, double*))
{
    Wrapper* MLIP_wrp = nullptr;

    mpi.InitComm(world);

    mpi.LammpsCallbackComm = CallbackComm;

    SetStreamForOutput(&std::cout);

    Settings settings(setup);

    try
    {
        MLIP_wrp = new Wrapper(settings);
        AnyLocalMLIP* p_mlip = (AnyLocalMLIP*)MLIP_wrp->p_mlip;
        if (p_mlip == nullptr)
            ERROR("Incoorect MLIP initialization");

        rcut = p_mlip->CutOff();

        return static_cast<void*>(MLIP_wrp); 
    }
    catch (MlipException& exception)
    {
        Message(exception.What());
        std::cout.flush();
        exit(9991);
    }
}

void MLIP_SetGradeStop(void* ptr, const std::function<void(const std::string&)>& callback)
{
    CfgSampling* sampler = static_cast<Wrapper*>(ptr)->p_sampler;
    if (sampler) sampler->on_stop = callback;
}

static void lammps_failure(MlipException& error)
{
    const string message = error.What();
    if (!message.empty()) {
#ifdef MLIP_MPI
        cerr << "Rank " << mpi.rank << ", ";
#endif
        cerr << message << endl;
    }
    exit(777);
}

bool MLIP_CanBuildGpuList(void* ptr)
{
#ifdef MLIP_CUDA
    Wrapper* w = static_cast<Wrapper*>(ptr);
    MLMTPR_cuda* gpu = w->GpuDirect();
#ifdef MLIP_MPI
    // The device-list entry point gets the communicator size from MLIP.
    // In a serial library let the ordinary entry check the LAMMPS size.
    if (w->GradeDirect()) gpu = dynamic_cast<MLMTPR_cuda*>(w->p_mlip);
#endif
    return gpu && gpu->GpuActive();
#else
    return false;
#endif
}

// 1 completed, 0 use the LAMMPS list, -1 lost a device list between
// exchanges. Starting an occasional list partway through a skin interval
// would not give it the same displacement bound.
int MLIP_CalcWithGpuList(void* ptr, int nlocal, int nghost, double* lattice,
                         double** x, int* types, double** f, double& en,
                         double* stresses, double* site_en, int ago, double radius_sq, bool forces_only)
{
#ifdef MLIP_CUDA
    Wrapper* w = static_cast<Wrapper*>(ptr);
    if (ago == 0) w->gpu_list_active = false;
    else if (!w->gpu_list_active) return 0;
    if (nlocal > 0 && radius_sq > 0 && MLIP_CanBuildGpuList(ptr)) {
        try {
            const LammpsFrame frame{nlocal, nlocal + nghost, nullptr, lattice, x, types, mpi.size > 1};
            const bool done = w->GradeDirect()
                ? w->GradeDirect()->Calculate(frame, nullptr, nullptr, f, en, stresses, site_en,
                                               ago > 0, forces_only, radius_sq)
                : w->GpuDirect()->CalcLammps(nlocal, nlocal + nghost, nullptr, nullptr, nullptr,
                                              lattice, x, types, f, en, stresses, site_en,
                                              ago > 0, radius_sq, forces_only);
            if (done) {
                w->gpu_list_active = true;
                w->CountDirect();
                return 1;
            }
        } catch (MlipException& error) {
            lammps_failure(error);
        }
    }
    if (w->gpu_list_active) return -1;
#endif
    return 0;
}

void MLIP_CalcCfgForLammps( void* p_void_mlip,      // a pointer to mlip_wrapper stored in lammps
                            void* p_void_pair,      // a pointer to lammps pair object calling this function (required for callback from mlip)
                            int inum,               // input parameter: number of neighborhoods (number of local atoms)
                            int nghost,             // number of ghost atoms
                            int* ilist,                          // input parameter: 
                            int* numneigh,                      // input parameter: number of neighbors in each neighborhood (inum integer numbers)
                            int** firstneigh,                  // input parameter: pointer to the first neighbor
                            double* lattice,                  // input parameter: lattice (9 double numbers)
                            double** x,                      // input parameter: array of coordinates of atoms
                            int* types,                     // input parameter: array of atom types (inum of integer numbers)
                            bool splited,
                            double** f,                    // output parameter: forces on atoms (cartesian, n x 3 double numbers)
                            double& en,                    // output parameter: summ of site energies 
                            double* stresses,              // output parameter: stresses in eV (9 double numbers)
                            double* site_en=nullptr,       // output parameter: array of site energies, indexed by atom like x (LAMMPS eatom). if =nullptr while call no site energy calculation is done
                            double** site_virial=nullptr)  // output parameter: array of site energies (inum double numbers). if =nullptr while call no virial-stress-per-atom calculation is done
{
    try
    {
        Wrapper* MLIP_wrp = static_cast<Wrapper*>(p_void_mlip);

        if (MLIP_wrp == nullptr)
            ERROR("A pointer to the MLIP Wrapper is nullptr");

        if (splited && mpi.size == 1 && MLIP_wrp->p_sampler)
            ERROR("Distributed grading requires MLIP built with the same MPI as LAMMPS");

        bool forces_only = false;
        const bool list_unchanged = MLIP_wrp->TakeListUnchanged(&forces_only);
#ifdef MLIP_CUDA
        // GPU fast path: hand the raw LAMMPS neighbor list to the device (no Configuration)
        if (MLMTPR_cuda* p_gpu = MLIP_wrp->GpuDirect())
            if (p_gpu->CalcLammps(inum, inum + nghost, ilist, numneigh, firstneigh, lattice,
                                  x, types, f, en, stresses, site_en, list_unchanged, 0, forces_only))
            {
                MLIP_wrp->CountDirect();
                return;
            }
#endif

        // CPU fast path: site-by-site evaluation on the LAMMPS neighbor list (no Configuration)
        if (MLIP_wrp->EFSOnly())
            if (((AnyLocalMLIP*)MLIP_wrp->p_mlip)->CalcEFSLammps(inum, inum + nghost, ilist, numneigh,
                                                                firstneigh, x, types, f, en,
                                                                forces_only && !site_en ? nullptr : stresses, site_en))
            {
                MLIP_wrp->CountDirect();
                return;
            }

        const LammpsFrame frame{inum, inum + nghost, ilist, lattice, x, types, splited};
        if (ActiveGrade* grade = MLIP_wrp->GradeDirect()) {
            grade->Calculate(frame, numneigh, firstneigh, f, en, stresses, site_en,
                             list_unchanged, forces_only);
            MLIP_wrp->CountDirect();
            return;
        }

        const size_t NEIGHMASK = 0x3FFFFFFF;
        Configuration cfg;
        cfg.p_void_pair = p_void_pair;
        frame.Fill(cfg);
        cfg.nbhs.resize(inum);
        const double cutoff = MLIP_wrp->p_mlip->CutOff();

        // constructing neighborhoods
        for (int ii=0; ii<inum; ii++)
        {
            int i = ilist[ii];
            double xtmp = x[i][0];
            double ytmp = x[i][1];
            double ztmp = x[i][2];
            int* jlist = firstneigh[i];
            int jnum = numneigh[i];

            Neighborhood& nbh = cfg.nbhs[ii];

            // Constructing neighborgood
            nbh.count = 0;
            nbh.my_type = types[i]-1;
            nbh.my_ind = i;

            for (int jj=0; jj<jnum; jj++)
            {
                int j = jlist[jj];
                j &= NEIGHMASK;

                double delx = x[j][0] - xtmp;
                double dely = x[j][1] - ytmp;
                double delz = x[j][2] - ztmp;
                double r = sqrt(delx*delx + dely*dely + delz*delz);

                if (r < cutoff)
                {
                    nbh.count++;
                    nbh.inds.emplace_back(j);
                    nbh.vecs.emplace_back(delx, dely, delz);
                    nbh.dists.emplace_back(r);
                    nbh.types.emplace_back(types[j]-1);
                }
                // else nbh remain empty with nbh.count=0 (nbh.count=0 is an indicator of ghost neighborhood)
            }
        }
        cfg.nbh_cutoff = cutoff;

        MLIP_wrp->Process(cfg);
            if (site_en != nullptr)
                if (MLIP_wrp->p_mlip != nullptr)
                    for (int i=0; i<cfg.nbhs.size(); i++)
                    {
                        Neighborhood& nbh = cfg.nbhs[i];
                        site_en[nbh.my_ind] = ((AnyLocalMLIP*)MLIP_wrp->p_mlip)->SiteEnergy(nbh);
                    }

        en = cfg.energy;

        if (cfg.has_forces())
            //memcpy(f[0], &cfg.force(0, 0), 3*(inum+nghost)*sizeof(double));
            for (int i = 0; i < (inum + nghost); i++) {
                for (int j = 0; j < 3; j++) {
                    f[i][j] += cfg.force(i,j);
                }
            } 
        else if (cfg.size() > 0)
            ERROR("Forces have not been calculated by mlip for some reason");

        int foo = 0;
        for (int a=0; a<3; a++)
            for (int b=0; b<3; b++)
                stresses[foo++] = cfg.stresses[a][b];
    }
    catch (MlipException& exception)
    {
        lammps_failure(exception);
    }
}


// Optional, before a MLIP_CalcCfgForLammps call: the number of steps since LAMMPS built its
// neighbor lists (Neighbor::ago). If it is not 0, the next call has the same list (and atom
// indices) as the previous one, which the GPU path then does not send to the device again.
// Pair styles that do not call this work as before.
void MLIP_SetNeighAge(void* p_void_mlip, int ago)
{
    if (p_void_mlip != nullptr)
        static_cast<Wrapper*>(p_void_mlip)->SetNeighAge(ago);
}

// Pair styles that know the LAMMPS tally flags can also skip energy and
// virial on a force-only step. Old callers still get the full result.
void MLIP_SetStep(void* ptr, int ago, bool forces_only)
{
    if (ptr) static_cast<Wrapper*>(ptr)->SetNeighAge(ago, forces_only);
}

void MLIP_finalize(void* p_void_mlip)
{
    Wrapper* MLIP_wrp = static_cast<Wrapper*>(p_void_mlip);

    try
    {
        if (MLIP_wrp != nullptr)
            delete MLIP_wrp;
        p_void_mlip = nullptr;
    }
    catch (MlipException& excp)
    {
        Message(excp.What());
        exit(9994);
    }
}

