/*   This software is called MLIP for Machine Learning Interatomic Potentials.
 *   MLIP can only be used for non-commercial research and cannot be re-distributed.
 *   See the LICENSE file for details.
 *
 *   CUDA evaluation of the training loss gradient w.r.t. the MTP coefficients (FP64, or
 *   experimentally FP32 within a site; non-magnetic MTP with an RBChebyshev[_repuls] radial
 *   basis; host API, compiled by nvcc in mtpr_cuda_train.cu).
 *
 *   The training set is uploaded once (per neighbor: vector, distance, type, atom index).
 *   Per loss + gradient evaluation:
 *     mtpr_train_set_coeffs()   the current coefficients (and scaling, radial basis range)
 *     mtpr_train_forward()      site energies, forces, stresses (to the host); keeps each
 *                               site's moments and their site-energy derivatives on the device
 *     mtpr_train_grad_begin() / mtpr_train_grad() / mtpr_train_grad_end()
 *                               gradient of sum_cfg [dLdE*E + sum_atoms dLdF.F + dLdS:S] (what
 *                               AnyLocalMLIP::AccumulateEFSCombinationGrad accumulates) w.r.t.
 *                               all coefficients, summed over the training set
 *   This is the device counterpart of MLMTPR::CalcEFSForGrad + AccumulateEFSCombinationGrad
 *   (AccumulateCombinationGradFlat); results agree with them up to round-off.
 *   For the least-squares steps (MTPR_trainer::LinOptimize), mtpr_train_slae() assembles the system for
 *   the linear coefficients (MTPR_trainer::AddToSLAE over the set) on the device.
 */
#ifndef MLIP_GPU_MTPR_CUDA_TRAIN_H
#define MLIP_GPU_MTPR_CUDA_TRAIN_H

#include "../mtpr_flat_core.h"

//! Host view of a training set. Atom indices run over the whole set; the sites of a configuration
//! are a contiguous range, in configuration order.
struct MtprTrainSet
{
    int nsites = 0, nnbrs = 0, natoms = 0, ncfgs = 0;
    const int* site_off = nullptr;      //!< [nsites+1] CSR offsets into the neighbor arrays
    const int* site_center = nullptr;   //!< [nsites] atom index of the central atom
    const int* site_type = nullptr;     //!< [nsites] relative type of the central atom
    const int* site_cfg = nullptr;      //!< [nsites] configuration index
    const double* vx = nullptr;         //!< [nnbrs] neighbor vectors and distances
    const double* vy = nullptr;
    const double* vz = nullptr;
    const double* dist = nullptr;
    const int* nbr_type = nullptr;      //!< [nnbrs] relative type of the neighbor
    const int* nbr_atom = nullptr;      //!< [nnbrs] atom index of the neighbor
    const int* cfg_atom_off = nullptr;  //!< [ncfgs+1] atom ranges of the configurations (contiguous, in
                                        //!< configuration order); needed by the least squares only
};

struct MtprCudaTrain;

//! CUDA failures throw std::runtime_error. MtprCudaLoss catches them on the group leader
//! and broadcasts failure before any rank consumes an output or enters the next collective.
//! A failed operation may have modified its output buffers; callers must discard them.

//! Upload the potential's tables (host pointers in Phost). Returns nullptr and a reason in
//! `why` if the GPU path does not apply (chain not in dependency order, R too large, ...).
//! fp32 (experimental): the forward and gradient kernels work in FP32 within a site (tables, moments,
//! chain sweeps, per-neighbor derivatives; the per-site moments kept on the device take half the
//! memory). FP64 stay the site energy sum, the sums over the sites (energies, forces, stresses, the
//! gradient) and the least squares. Inputs and outputs of this interface are doubles either way;
//! the results then agree with the FP64 ones to FP32 round-off only.
MtprCudaTrain* mtpr_train_create(const MtprFlatPot& Phost, char* why, int why_len, bool fp32 = false);
void           mtpr_train_free(MtprCudaTrain* T);

//! Upload a training set and size the kernels for it. Returns false (reason in `why`) if the
//! set does not fit in the free device memory, a site does not fit in the device's shared
//! memory (the env variable MLIP_GPU_TRAIN_WS=global then runs with a global-memory workspace
//! instead; slow, for testing), or the kernels cannot be configured for the device.
bool mtpr_train_upload_set(MtprCudaTrain* T, const MtprTrainSet& S, char* why, int why_len);

//! Current coefficients (Phost.coeffs: radial block, then the linear block, as
//! MLMTPR::regression_coeffs) and the scalar parameters that training may change (scaling, radial
//! basis range). Returns false, changing nothing, if the potential's structure (sizes) differs
//! from the one T was created for.
bool mtpr_train_set_coeffs(MtprCudaTrain* T, const MtprFlatPot& Phost);

//! Forward pass over the whole set. Outputs (host): cfg_energy[ncfgs], force[3*natoms]
//! (Configuration::force order), cfg_stress[9*ncfgs] (Configuration::stresses, row-major).
void mtpr_train_forward(MtprCudaTrain* T, double* cfg_energy, double* force, double* cfg_stress);

//! Zero the device gradient accumulator.
void mtpr_train_grad_begin(MtprCudaTrain* T);
//! Accumulate the gradient for the weights dLdE[ncfgs], dLdF[3*natoms], dLdS[9*ncfgs] (host),
//! using the moments of the last mtpr_train_forward().
void mtpr_train_grad(MtprCudaTrain* T, const double* dLdE, const double* dLdF, const double* dLdS);
//! Reduce the accumulator into grad[CoeffCount] (host; overwritten).
void mtpr_train_grad_end(MtprCudaTrain* T, double* grad);

//! One-line description of the kernel configuration (block sizes, shared memory, modes).
const char* mtpr_train_info(MtprCudaTrain* T);

//! Least squares: whether the system for the linear coefficients can be assembled on the device for
//! the uploaded set (needs cfg_atom_off; MLIP_GPU_TRAIN_SLAE=0 disables it).
bool mtpr_train_slae_ok(MtprCudaTrain* T);
//! Number of its rows: per configuration, in set order, the energy, the forces on its atoms (3 per
//! atom, atom-major) and the 9 stresses.
int  mtpr_train_slae_rows(MtprCudaTrain* T);
//! For the current coefficients, with row weights w and targets y (host, mtpr_train_slae_rows()
//! each): M = sum_r w_r x_r x_r^T and v = sum_r w_r y_r x_r, where x_r is the row's dependence on the
//! C + alpha_scalar_moments linear coefficients (MLMTPR::CalcEFSComponents). M is row-major, only its
//! elements with j >= i are set.
void mtpr_train_slae(MtprCudaTrain* T, const double* w, const double* y, double* M, double* v);

//! Profiling builds (-DMLIP_TRAIN_TIMING): clock cycles per kernel phase, summed over the blocks
//! since the last reset (forward, gradient and, if jac != nullptr, least-squares derivative kernel;
//! up to 12 phases each). Returns the number of phases, 0 in normal builds.
int mtpr_train_timing(double* fwd, double* grad, int reset, double* jac = nullptr);

#endif // MLIP_GPU_MTPR_CUDA_TRAIN_H
