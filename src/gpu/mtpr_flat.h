/*   This software is called MLIP for Machine Learning Interatomic Potentials.
 *   MLIP can only be used for non-commercial research and cannot be re-distributed.
 *   The use of MLIP must be acknowledged by citing approriate references.
 *   See the LICENSE file for details.
 *
 *   MLMTPR plus the read-only flat (SoA) tables of the potential that the CUDA code
 *   uploads to the device (see ../mtpr_flat_core.h). The CPU evaluation itself is the
 *   inherited MLMTPR::CalcSiteEnergyDers, which runs the same flat core.
 *   Non-magnetic (plain MTP) only.
 */
#ifndef MLIP_GPU_MTPR_FLAT_H
#define MLIP_GPU_MTPR_FLAT_H

#include "../mtpr.h"
#include "../mtpr_flat_core.h"
#include <vector>
#include <string>
#include <algorithm>

class MLMTPR_flat : public MLMTPR
{
public:
    explicit MLMTPR_flat(const std::string& fnm) : MLMTPR(fnm) { PrepareFlat(); }

    //! Build the read-only flat tables once from the loaded potential.
    void PrepareFlat()
    {
        // the flat evaluators (CPU core and CUDA kernels) cover exactly this case
        const std::string rb_type = p_RadialBasis->GetRBTypeString();
        if (mbasis_size != 1 || (rb_type != "RBChebyshev" && rb_type != "RBChebyshev_repuls"))
            ERROR("GPU MTP supports only non-magnetic potentials with RBChebyshev or "
                  "RBChebyshev_repuls radial basis");

        const int R = p_RadialBasis->size;
        const int C = species_count;
        const int K = radial_func_count;

        aib_flat_.resize(4 * alpha_index_basic_count);
        for (int i = 0; i < alpha_index_basic_count; i++)
            for (int k = 0; k < 4; k++) aib_flat_[i*4 + k] = alpha_index_basic[i][k];

        ait_flat_.resize(4 * alpha_index_times_count);
        for (int i = 0; i < alpha_index_times_count; i++)
            for (int k = 0; k < 4; k++) ait_flat_[i*4 + k] = alpha_index_times[i][k];

        amm_flat_.resize(alpha_scalar_moments);
        for (int i = 0; i < alpha_scalar_moments; i++) amm_flat_[i] = alpha_moment_mapping[i];

        int max_pow = 0;
        for (int i = 0; i < alpha_index_basic_count; i++)
            max_pow = std::max(max_pow,
                alpha_index_basic[i][1] + alpha_index_basic[i][2] + alpha_index_basic[i][3]);

        P_.coeffs = regression_coeffs.data();
        P_.aib    = aib_flat_.data();
        P_.ait    = ait_flat_.data();
        P_.amm    = amm_flat_.data();
        P_.Rsize  = Rsize();
        P_.C = C; P_.K = K; P_.R = R;
        P_.aib_count = alpha_index_basic_count;
        P_.ait_count = alpha_index_times_count;
        P_.alpha_scalar_moments = alpha_scalar_moments;
        P_.alpha_moments_count  = alpha_moments_count;
        P_.max_aib_pow = max_pow + 1;
        P_.scaling    = scaling;
        P_.rb_min     = p_RadialBasis->min_val;
        P_.rb_max     = p_RadialBasis->max_val;
        P_.rb_scaling = p_RadialBasis->scaling;
        P_.repuls     = (rb_type == "RBChebyshev_repuls") ? 1 : 0;
    }

    const MtprFlatPot& flat_pot() const { return P_; }

private:
    MtprFlatPot P_{};
    std::vector<int> aib_flat_, ait_flat_, amm_flat_;
};

#endif // MLIP_GPU_MTPR_FLAT_H
