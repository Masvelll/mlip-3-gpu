/*   This software is called MLIP for Machine Learning Interatomic Potentials.
 *   MLIP can only be used for non-commercial research and cannot be re-distributed.
 *   See the LICENSE file for details.
 *
 *   GPU evaluation of NonLinearRegression::CalcObjectiveFunctionGrad for an MLMTPR
 *   (`mlp train ... --gpu=true`; CUDA builds; kernels in mtpr_cuda_train.cu).
 *
 *   The ranks of a node are split into one group per GPU (node-local rank % number of GPUs).
 *   The first rank of a group, its leader, keeps the configurations of the whole group on its GPU.
 *   Per loss + gradient evaluation:
 *     Forward   the leader computes the energies, forces and stresses of the group's
 *               configurations on the GPU and sends each rank those of its own configurations;
 *     (caller)  every rank forms the loss and its derivatives w.r.t. energy, forces and stresses
 *               for its configurations with the host code of the CPU path (AddLossDers);
 *     Gradient  the ranks send the derivatives to the leader, which computes the gradient of the
 *               group's loss on the GPU and adds it to its loss_grad_.
 *   The trainer's MPI_Reduce over all ranks then works as before. For the least-squares steps
 *   (MTPR_trainer::LinOptimize) every rank sends the weights and targets of its configurations' rows
 *   and the leader assembles the group's system on the GPU (Slae). Nodes without a GPU, and
 *   potentials the GPU code does not cover, are evaluated on the CPU.
 *   MLIP_GPU_TRAIN_TIMING=1 prints the time of each evaluation's parts (rank 0, stderr).
 */
#ifndef MLIP_GPU_MTPR_CUDA_LOSS_H
#define MLIP_GPU_MTPR_CUDA_LOSS_H

#include "../mtpr.h"
#include "../mtpr_flat_core.h"
#include "../common/comm.h"
#include <cstdint>
#include <string>
#include <vector>

struct MtprCudaTrain;

class MtprCudaLoss
{
public:
    MtprCudaLoss();
    ~MtprCudaLoss();

    //! Collective over mpi.comm. Sets the GPU up (on the first call, and again if the training set
    //! or the potential's structure changed, including configurations changed in place: see
    //! set_fingerprint) and uploads the current coefficients. Returns false if this rank's
    //! configurations are not evaluated on a GPU. set_unchanged: the caller guarantees that the
    //! configurations were not touched since the last Prepare (a trainer inside its own loop), so
    //! the fingerprint, a pass over every neighbor, is not recomputed; it must be the same on every
    //! rank. MLIP_GPU_TRAIN_SETCHECK=1 recomputes it regardless.
    bool Prepare(MLMTPR& pot, std::vector<Configuration>& set, bool set_unchanged = false);

    //! Experimental: FP32 within a site for the loss and its gradient (mtpr_train_create); the least
    //! squares stay FP64. Must be the same on every rank. Takes effect at the next Prepare, which
    //! sets the GPU up again if the precision changed.
    void SetPrecision(bool fp32) { fp32_ = fp32; }

    //! Group operations return false on every group rank after any leader-side CUDA failure.
    //! Outputs/accumulators are committed only on success; the caller can then retry on the CPU.
    //! Collective over the group: computed energies, forces and stresses of this rank's configurations.
    bool Forward();
    int LocalCount() const { return (int)local_.size(); }       //!< this rank's configurations on the GPU
    int LocalIndex(int i) const { return local_[i]; }           //!< their indices in the training set
    Configuration& Computed(int i) { return computed_[i]; }     //!< configuration i with the computed E, F, S
    //! Derivatives of the loss w.r.t. energy, forces and stresses of local configuration i.
    void SetDers(int i, double dLdE, const std::vector<Vector3>& dLdF, const Matrix3& dLdS);
    //! Collective over the group: on the leader, adds the gradient of the group's loss to grad.
    bool Gradient(std::vector<double>& grad);

    //! Whether this rank's group assembles the least-squares system on the GPU (after Prepare).
    bool SlaeAvailable() const { return active_ && slae_; }
    //! Weights and targets of local configuration i's rows: energy, forces (3 per atom, atom-major),
    //! the 9 stresses (1 + 3 natoms + 9 each).
    void SetSlaeRows(int i, const double* w, const double* y);
    //! Collective over the group: on the leader, adds sum_r w_r x_r x_r^T over the group's rows to
    //! M (n x n, row-major, elements with j >= i, n = species + scalar moments) and sum_r w_r y_r x_r to v.
    bool Slae(std::vector<double>& M, std::vector<double>& v);

private:
    bool Finish(int ok, const std::string& why);
    void InitGroups();
    void Setup(MLMTPR& pot, std::vector<Configuration>& set);

    bool groups_ = false;               // groups formed
    int ndev_ = 0;                      // GPUs on this node
    int gpu_ = 0;                       // GPU of this rank's group
    int grank_ = 0, gsize_ = 1;         // rank and size in the group
#ifdef MLIP_MPI
    MPI_Comm gcomm_;
#endif
    bool active_ = false;               // this group's configurations are evaluated on the GPU
    bool slae_ = false;                 // and its least-squares systems assembled there
    bool reported_ = false;
    bool fp32_ = false;                 // precision asked for (SetPrecision)
    bool fp32_set_ = false;             // and that of the setup
    MtprCudaTrain* dev_ = nullptr;      // leader only

    // what the setup is for
    bool set_up_ = false;
    const Configuration* set_ptr_ = nullptr;
    size_t set_size_ = 0;
    uint64_t pot_fp_ = 0;               // potential tables and atomic-number mapping
    uint64_t set_fp_ = 0;               // set_fingerprint at the setup
    MtprFlatPot P_{};                   // the potential's flat view (host), refreshed per Prepare
    std::vector<int> aib_, ait_, amm_;
    MtprFlatPot Pset_{};                // structure at the last setup

    // this rank: configurations on the GPU, their computed copies and the exchange buffer, per
    // configuration [E or dLdE, stresses or dLdS (9), forces or dLdF (3 natoms)]
    std::vector<int> local_;
    std::vector<Configuration> computed_;
    std::vector<int> xoff_;             // offsets into xbuf_ per local configuration
    std::vector<double> xbuf_;
    std::vector<int> soff_;             // least squares: offsets into sbuf_ ([w (rows), y (rows)] per configuration)
    std::vector<double> sbuf_;

    // leader: the group's exchange data (per rank: count, displacement) and its arrays per
    // configuration / atom in group order
    std::vector<int> xcount_, xdispl_;
    std::vector<double> gbuf_;
    std::vector<int> scount_, sdispl_;
    std::vector<double> gsbuf_, sw_, sy_, sM_, sv_;
    std::vector<int> gcfg_natoms_;
    std::vector<double> ge_, gf_, gs_, gde_, gdf_, gds_, grad_;

    bool timing_ = false;
    bool always_check_set_ = false;     // MLIP_GPU_TRAIN_SETCHECK
    double t0_ = 0.0, t_fwd_ = 0.0, t_host0_ = 0.0, t_prep_ = 0.0;
};

#endif // MLIP_GPU_MTPR_CUDA_LOSS_H
