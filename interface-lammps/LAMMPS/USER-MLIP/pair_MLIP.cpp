/* ----------------------------------------------------------------------
 *   This is the MLIP-LAMMPS interface
 *   MLIP is a software for Machine Learning Interatomic Potentials
 *   MLIP is released under the "New BSD License", see the LICENSE file.
 *   Contributors: Evgeny Podryabinkin

   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   http://lammps.sandia.gov, Sandia National Laboratories
   Steve Plimpton, sjplimp@sandia.gov
   LAMMPS is distributed under a GNU General Public License
   and is not a part of MLIP.
------------------------------------------------------------------------- */

/* ----------------------------------------------------------------------
   Contributing authors: Evgeny Podryabinkin (Skoltech)
------------------------------------------------------------------------- */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <fstream>
#include <functional>
#include <iostream>
#include <streambuf>
#include <vector>
#include <string>
#include <map>
#include "pair_MLIP.h"
#include "atom.h"
#include "force.h"
#include "comm.h"
#include "neighbor.h"
#include "neigh_request.h"
#include "neigh_list.h"
#include "memory.h"
#include "error.h"
#include "domain.h"


extern void MLIP_SetStep(void*, int, bool);
extern void MLIP_SetGradeStop(void*, const std::function<void(const std::string&)>&);
extern bool MLIP_CanBuildGpuList(void*);
extern int MLIP_CalcWithGpuList(void*, int, int, double*, double**, int*, double**,
                                double&, double*, double*, int, double, bool);

using namespace LAMMPS_NS;


#define MAXLINE 1024


namespace {

// MLIP initializes an evaluator on every MPI rank.  Some versions of MLIP
// print initialization warnings directly to std::cout without checking the
// communicator rank, which duplicates those messages in LAMMPS output.
class NullStreamBuffer : public std::streambuf {
 protected:
  int overflow(int c) override { return traits_type::not_eof(c); }
};

class ScopedCoutSilencer {
 public:
  explicit ScopedCoutSilencer(bool silence) : old_buffer(nullptr)
  {
    if (silence) old_buffer = std::cout.rdbuf(&null_buffer);
  }

  ~ScopedCoutSilencer()
  {
    if (old_buffer != nullptr) std::cout.rdbuf(old_buffer);
  }

 private:
  NullStreamBuffer null_buffer;
  std::streambuf *old_buffer;
};

} // namespace


void PairMLIP::CallbackComm(void* p_pair, double* p_arr)
{
  PairMLIP* p_pair_mlip = static_cast<PairMLIP*>(p_pair);
  p_pair_mlip->reverse_comm_callback(p_arr);
}


/* ---------------------------------------------------------------------- */

PairMLIP::PairMLIP(LAMMPS *lmp) : Pair(lmp)
{
  restartinfo = 0;
  manybody_flag = 1;

  single_enable = 0;

  inited = false;
  allocated = 0;

  comm_reverse = 3;
}

/* ----------------------------------------------------------------------
   check if allocated, since class can be destructed when incomplete
------------------------------------------------------------------------- */

PairMLIP::~PairMLIP()
{
  if (copymode) return;

  if (allocated) {
    memory->destroy(setflag);
    memory->destroy(cutsq);
  }
  
  if (inited && mlip_wrapper_ptr != nullptr) {
    ScopedCoutSilencer silence_nonroot(comm->me != 0);
    MLIP_finalize(mlip_wrapper_ptr);
  }

  mlip_wrapper_ptr = nullptr;
}

/* ---------------------------------------------------------------------- */

void PairMLIP::compute(int eflag, int vflag)
{
  if (eflag || vflag) ev_setup(eflag,vflag);
  else evflag = vflag_fdotr = eflag_global = eflag_atom = 0;

  {
    double lattice[9];
    lattice[0] = domain->xprd;
    lattice[1] = 0.0;
    lattice[2] = 0.0;
    lattice[3] = domain->xy;
    lattice[4] = domain->yprd;
    lattice[5] = 0.0;
    lattice[6] = domain->xz;
    lattice[7] = domain->yz;
    lattice[8] = domain->zprd;
                          
    double en = 0.0;
    double virstr[9];
    double *p_site_en = NULL;
    double **p_site_virial = NULL;

    if (eflag_atom) p_site_en = &eatom[0];
    if (vflag_atom) p_site_virial = vatom;
                        
//                                printf("PairMLIP::compute begin\n");
//                                //printf("\tPairMLIP:: CutOff = %f\n", cutoff);
//                                printf("\tPairMLIP:: inum = %d\n", list->inum);
//                                printf("\tPairMLIP:: x[0] = %e %e %e\n", x[0][0], x[0][1], x[0][2]);
//                                printf("\tPairMLIP:: lat = %e %e %e   %e %e %e   %e %e %e\n", lattice[0], lattice[1], lattice[2], lattice[3], lattice[4], lattice[5], lattice[6], lattice[7], lattice[8]);
    
    int device = 0;
    if (list->occasional) {
      // Only a standalone atomic pair style has an unfiltered full list
      // with the same cutoff for every type. Exclusions are set up after
      // init_style(), so check them here.
      double radius_sq = (neighbor->exclude || neighbor->includegroup) ?
                         0.0 : neighbor->cutneighsq[1][1];
      device = MLIP_CalcWithGpuList(mlip_wrapper_ptr, atom->nlocal, atom->nghost, lattice,
                                    atom->x, atom->type, atom->f, en, virstr, p_site_en,
                                    neighbor->ago, radius_sq, !eflag && !vflag);
      if (device < 0)
        error->one(FLERR, "MLIP lost its device neighbor list between rebuilds");
      if (!device) neighbor->build_one(list);
    }
    if (!device) {
      MLIP_SetStep(mlip_wrapper_ptr, neighbor->ago, !eflag && !vflag);
      // With neigh_modify include, omitted local atoms can still occur
      // as neighbors. Size the arrays for every index that can be used.
      MLIP_CalcCfgForLammps(mlip_wrapper_ptr, this, list->inum,
                            atom->nlocal + atom->nghost - list->inum,
                            list->ilist, list->numneigh, list->firstneigh, lattice,
                            atom->x, atom->type, comm->nprocs > 1, atom->f,
                            en, virstr, p_site_en, p_site_virial);
    }
    

//                                  printf("\tPairMLIP:: en = %f\n", en);
//                                  printf("\tPairMLIP:: inum = %d\n", list->inum);
//                                  printf("\tPairMLIP:: x[0] = %f %f %f\n", x[0][0], x[0][1], x[0][2]);
//                                  printf("\tPairMLIP:: f[0] = %f %f %f\n", f[0][0], f[0][1], f[0][2]);
//                                  printf("\tPairMLIP:: lat = %e %e %e   %e %e %e   %e %e %e\n", lattice[0], lattice[1], lattice[2], lattice[3], lattice[4], lattice[5], lattice[6], lattice[7], lattice[8]);
//                                  printf("PairMLIP::compute end\n");

    if (eflag_global) eng_vdwl += en;
    if (vflag_fdotr) 
      virial_fdotr_compute();
    else if (vflag)
    {
      virial[0] += virstr[0];
      virial[1] += virstr[4];
      virial[2] += virstr[8];
      virial[3] += (virstr[1] + virstr[3]) / 2;
      virial[4] += (virstr[2] + virstr[6]) / 2;
      virial[5] += (virstr[5] + virstr[7]) / 2;
    }
  }

}

/* ----------------------------------------------------------------------
   allocate all arrays
------------------------------------------------------------------------- */

void PairMLIP::allocate()
{
  int n = atom->ntypes;

  memory->create(setflag,n+1,n+1,"pair:setflag");
  for (int i = 1; i <= n; i++)
    for (int j = 1; j <= n; j++)
      setflag[i][j] = 1;

  memory->create(cutsq,n+1,n+1,"pair:cutsq");

  allocated = 1;
}

/* ----------------------------------------------------------------------
   global settings
------------------------------------------------------------------------- */

void PairMLIP::settings(int narg, char **arg)
{
  if (narg < 1) 
    error->all(FLERR, "Illegal pair_style command");

  mlip_settings.clear();
  mlip_settings["mlip"] = "true";
  mlip_settings["calculate_efs"] = "true";
  mlip_settings["extrapolation_control:save_extrapolative_to"] = "preselected.cfg";

  for (int i=0; i<narg; i++)
  {
    if (strlen(arg[i]) > 999)
      error->all(FLERR, "MLIP pair_style argument is too long");
    std::string s(arg[i]);
    int count = 0;
    for (int j=0; j<s.size(); j++)
       if (s[j] == '=') count++;
    if (count != 1)
      error->all(FLERR, "MLIP pair_style argument must contain only one \"=\" simbol");

    if (s.substr(0, s.find('=')) == "load_from")
      mlip_settings["mlip:load_from"] = s.substr(s.find('=')+1);
    else
    {
      mlip_settings[s.substr(0, s.find('='))] = s.substr(s.find('=')+1);
      mlip_settings["extrapolation_control:" + s.substr(0, s.find('='))] = s.substr(s.find('=')+1);
    }
  }
}

/* ----------------------------------------------------------------------
   set flags for type pairs
------------------------------------------------------------------------- */

void PairMLIP::coeff(int narg, char **arg)
{
  if (strcmp(arg[0],"*") || strcmp(arg[1],"*") )
    error->all(FLERR, "Incorrect args for pair coefficients");

  if (!allocated) allocate();
}

/* ----------------------------------------------------------------------
   init specific to this pair style
------------------------------------------------------------------------- */

void PairMLIP::init_style()
{
  if (force->newton_pair != 1)
      error->all(FLERR, "Pair style MLIP requires Newton pair on");

  if (inited) {
    ScopedCoutSilencer silence_nonroot(comm->me != 0);
    MLIP_finalize(mlip_wrapper_ptr);
    // LAMMPS reinitializes the pair style at the start of another run.
    // Keep samples already collected by this pair instance.
    mlip_settings["extrapolation_control:append"] = "true";
  }
  
  // Every rank must construct MLIP, but only the LAMMPS partition root should
  // emit its initialization diagnostics.
  {
    ScopedCoutSilencer silence_nonroot(comm->me != 0);
    mlip_wrapper_ptr = MLIP_init(mlip_settings, cutoff, world, CallbackComm);
    // Sampling has already reduced the grade and written any samples.
    // Let LAMMPS unwind collectively, including when called as a library.
    MLIP_SetGradeStop(mlip_wrapper_ptr, [this](const std::string &message) {
      error->all(FLERR, message);
    });
  }

  cutoffsq = cutoff*cutoff;
  int n = atom->ntypes;
  for (int i=1; i<=n; i++)
    for (int j=1; j<=n; j++)
      cutsq[i][j] = cutoffsq;

  inited = true;

  const char* setting = getenv("MLIP_GPU_DEVICE_LIST");
  int use_device = setting && strcmp(setting, "1") == 0 && force->pair == this &&
                   atom->molecular == Atom::ATOMIC && !neighbor->includegroup &&
                   MLIP_CanBuildGpuList(mlip_wrapper_ptr);
  if (comm->nprocs > 1)
    MPI_Allreduce(MPI_IN_PLACE, &use_device, 1, MPI_INT, MPI_MIN, world);
  int flags = NeighConst::REQ_FULL;
  if (use_device) flags |= NeighConst::REQ_OCCASIONAL;
  neighbor->add_request(this, flags);
}

/* ----------------------------------------------------------------------
   init for one type pair i,j and corresponding j,i
------------------------------------------------------------------------- */

double PairMLIP::init_one(int i, int j)
{
  return cutoff;
}


void PairMLIP::reverse_comm_callback(double* p_arr)
{
  comm_arr = p_arr;
  comm->reverse_comm(this);
}


int PairMLIP::pack_reverse_comm(int n, int first, double *buf)
{
  int i,m,last;

  m = 0;
  last = first + n;
  for (i = first; i < last; i++) 
  {
    buf[m++] = comm_arr[3*i+0];
    buf[m++] = comm_arr[3*i+1];
    buf[m++] = comm_arr[3*i+2];
  }
  return m;
}

/* ---------------------------------------------------------------------- */

void PairMLIP::unpack_reverse_comm(int n, int *list, double *buf)
{
  int i,j,m;

  m = 0;
  for (i = 0; i < n; i++) 
  {
    j = list[i];
    comm_arr[3*j+0] += buf[m++];
    comm_arr[3*j+1] += buf[m++];
    comm_arr[3*j+2] += buf[m++];
  }
}
