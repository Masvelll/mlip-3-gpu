/*   MLIP is a software for Machine Learning Interatomic Potentials.
 *   Released under the BSD 2-Clause License, see the LICENSE file.
 *
 *   Host-callable entry points for the CUDA site evaluator. Compiled by nvcc
 *   (mtpr_cuda.cu); called from ordinary g++ TUs. FP64, non-magnetic (plain MTP).
 *
 *   Two paths:
 *    - mtpr_cuda_host() + mtpr_cuda_submit()/mtpr_cuda_finish(): production path
 *      ("positions mode"). The caller fills pinned staging arrays in place: atom
 *      positions/types once, and per neighbor only its atom index and a packed lattice
 *      shift; the GPU rebuilds vec = (pos[nbr] + shift) - pos[center] and its length.
 *      Chunks of sites are submitted as they are filled, so host filling, H2D copies and
 *      kernels overlap. The kernel evaluates one block per site and scatters forces
 *      (atomicAdd) and the virial on the device; one D2H copy returns site energies,
 *      per-atom forces and the virial.
 *    - mtpr_cuda_eval(): explicit neighbor vectors in, per-neighbor derivatives out
 *      (parity test, and the fallback when vectors are not lattice translates).
 */
#ifndef MLIP_GPU_MTPR_CUDA_H
#define MLIP_GPU_MTPR_CUDA_H

#include "../mtpr_flat_core.h"
#include <stdexcept>

//! Recoverable device failure. Production callers discard the batch and evaluate it on the CPU.
class MtprCudaError : public std::runtime_error
{
public:
    explicit MtprCudaError(const std::string& why) : std::runtime_error(why) {}
};

//! Lattice shift (i, j, k) of a neighbor image, |i|,|j|,|k| <= MTPR_CUDA_SHIFT_MAX, packed
//! in one int. The shift vector is i*lat[0] + j*lat[1] + k*lat[2] (lattice rows).
#define MTPR_CUDA_SHIFT_MAX 511
#define MTPR_CUDA_SHIFT0 ((512) | (512 << 10) | (512 << 20))
inline int mtpr_cuda_pack_shift(int i, int j, int k)
{
    return (i + 512) | ((j + 512) << 10) | ((k + 512) << 20);
}

//! Persistent device-side potential (tables uploaded once) + cached workspace. Opaque.
struct MtprCudaPot;

//! Upload the read-only flat potential tables to the device. `Phost` holds HOST pointers.
//! fp32: evaluate the sites in FP32 (values and arithmetic within a site; the site energy sum, the
//! force scatter and all sums over sites stay FP64), with the FP32 block-kernel variants and the FP32
//! thread-per-site kernel. Errors of ~1e-6 relative in the forces: see fp32_inference_plan.md.
MtprCudaPot* mtpr_cuda_upload(const MtprFlatPot& Phost, bool fp32 = false, bool sampling = false);
void         mtpr_cuda_free(MtprCudaPot* p);

//! Pinned host staging for one batch. Inputs (filled by the caller):
//!   per atom      atype (relative type), pos[3*i .. 3*i+2]
//!   per site      off (CSR prefix sum, nsites+1 entries, off[0] = 0), center (atom index)
//!   per neighbor  nbr (atom index), shift (mtpr_cuda_pack_shift)
//! Outputs: site_e[nsites], force[natoms*3] (sum of -dE/dx), virial[9] (row-major,
//! accumulated like Configuration::stresses: -sum d[a]*vec[b]).
struct MtprCudaHost
{
    int *off, *center, *nbr, *shift, *atype;
    double *pos;
    double *site_e, *force, *virial;
    bool list_kept;     //!< off, center, nbr, shift hold the previous batch's list: do not fill them
};

//! One immutable active set per potential. Return site maxima when the
//! transposed inverse is supplied, followed by the unscaled sum of site
//! gradients when energy is set. Mixed states request both.
struct MtprCudaGrade {
    const double* inverse;
    double* result;
    bool energy;
};

//! Size the staging buffers for a batch and return pointers to them. `lattice` holds the
//! 3 lattice vectors as rows. Contents are not preserved across calls, except that with
//! keep_list the neighbor list (off, center, nbr, shift) of the previous finished batch is
//! reused if that batch had the same sizes and list kind: then list_kept is set, only atype
//! and pos are to be filled, and the list is not copied to the device again.
//! filter_cutoff > 0 selects raw LAMMPS neighbor lists: `nbr` may carry LAMMPS flag bits
//! above NEIGHMASK, `shift` is unused (all images are explicit ghost atoms), and
//! neighbors with distance >= filter_cutoff are skipped on the device (order preserved).
//! When forces_only is set, finish returns only the force array to the caller.
MtprCudaHost mtpr_cuda_host(MtprCudaPot* P, int nsites, int total_nbrs, int natoms,
                            const double lattice[9], double filter_cutoff = 0.0, bool keep_list = false,
                            double build_cutoff_sq = 0.0, bool forces_only = false,
                            const MtprCudaGrade* grade = nullptr);

//! With build_cutoff_sq > 0 and zero host neighbors, construct a full list
//! for centers [0, nsites) at the skin radius and submit it. On false the
//! batch has been canceled and the caller can use the LAMMPS list.
bool mtpr_cuda_submit_list(MtprCudaPot* P, int chunks);

//! Start evaluating sites [b, e). Atom data, off[0..e], center[b..e) and the neighbor
//! entries of those sites must already be filled. Returns immediately; the caller can
//! fill the next sites meanwhile. Chunks must be submitted in order.
void mtpr_cuda_submit(MtprCudaPot* P, int b, int e);

//! Submit any remaining sites, wait, and leave the outputs in the staging buffers.
void mtpr_cuda_finish(MtprCudaPot* P);

//! Abandon the current batch: wait for submitted work and discard it.
void mtpr_cuda_cancel(MtprCudaPot* P);

//! Evaluate a batch of `nsites` neighborhoods given explicit neighbor vectors, returning
//! per-neighbor derivatives. CSR layout: site_off[nsites+1] is the prefix sum of counts;
//! neighbor arrays (vx,vy,vz,dists,ntype) have `total_nbrs = site_off[nsites]` entries.
//! Outputs: out_energy[nsites], and out_der{x,y,z}[total_nbrs] (CSR-aligned).
void mtpr_cuda_eval(MtprCudaPot* P,
                    int nsites, int total_nbrs,
                    const int* count, const int* type_central, const int* site_off,
                    const double* vx, const double* vy, const double* vz,
                    const double* dists, const int* ntype,
                    double* out_energy,
                    double* out_derx, double* out_dery, double* out_derz);

#endif // MLIP_GPU_MTPR_CUDA_H
