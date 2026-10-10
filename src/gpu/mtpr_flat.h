/*   This software is called MLIP for Machine Learning Interatomic Potentials.
 *   MLIP can only be used for non-commercial research and cannot be re-distributed.
 *   The use of MLIP must be acknowledged by citing approriate references.
 *   See the LICENSE file for details.
 *
 *   Phase 1: MLMTPR-derived evaluator that reproduces CalcSiteEnergyDers from flat
 *   SoA arrays (see mtpr_flat_core.h). Only CalcSiteEnergyDers is overridden, so the
 *   inherited CalcEFS drives ResetEFS / InitNbhs / force+stress scatter identically to
 *   the reference path — isolating the numerics we will move to CUDA.
 *   Non-magnetic (plain MTP) only.
 */
#ifndef MLIP_GPU_MTPR_FLAT_H
#define MLIP_GPU_MTPR_FLAT_H

#include "../mtpr.h"
#include "mtpr_flat_core.h"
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
        P_.repuls     = (p_RadialBasis->GetRBTypeString() == "RBChebyshev_repuls") ? 1 : 0;

        rb_vals_.resize(R);
        rb_ders_.resize(R);
        dpow_.resize(P_.max_aib_pow);
        cpow_.resize(3 * P_.max_aib_pow);
        moment_vals_.resize(alpha_moments_count);
        se_ders_.resize(alpha_moments_count);
    }

    const MtprFlatPot& flat_pot() const { return P_; }

protected:
    void CalcSiteEnergyDers(const Neighborhood& nbh) override
    {
        const int count = nbh.count;
        ensure_scratch(count);

        const int type_central = type_from_atomic_number(nbh.my_type);
        for (int j = 0; j < count; j++) {
            vx_[j] = nbh.vecs[j][0];
            vy_[j] = nbh.vecs[j][1];
            vz_[j] = nbh.vecs[j][2];
            dists_[j] = nbh.dists[j];
            ntype_[j] = type_from_atomic_number(nbh.types[j]);
        }

        MtprFlatScratch S;
        S.rb_vals = rb_vals_.data();
        S.rb_ders = rb_ders_.data();
        S.dpow = dpow_.data();
        S.cpow = cpow_.data();
        S.moment_vals = moment_vals_.data();
        S.se_ders = se_ders_.data();
        S.jac = jac_.data();

        double energy = 0.0;
        mtpr_flat_site(P_, S, count, type_central,
                       vx_.data(), vy_.data(), vz_.data(), dists_.data(), ntype_.data(),
                       &energy, derx_.data(), dery_.data(), derz_.data());

        buff_site_energy_ = energy;
        buff_site_energy_ders_.resize(count);
        for (int j = 0; j < count; j++)
            buff_site_energy_ders_[j] = Vector3(derx_[j], dery_[j], derz_[j]);

        // non-magnetic: keep magmom buffers well-defined
        buff_se_ders_wrt_magmom_neigh_.assign(count, 0.0);
        buff_se_ders_wrt_magmom_central_ = 0.0;
    }

private:
    void ensure_scratch(int count)
    {
        if (count <= max_count_) return;
        max_count_ = count;
        vx_.resize(count); vy_.resize(count); vz_.resize(count);
        dists_.resize(count); ntype_.resize(count);
        derx_.resize(count); dery_.resize(count); derz_.resize(count);
        jac_.resize((size_t)alpha_index_basic_count * count * 3);
    }

    MtprFlatPot P_{};
    std::vector<int> aib_flat_, ait_flat_, amm_flat_;
    std::vector<double> rb_vals_, rb_ders_, dpow_, cpow_, moment_vals_, se_ders_, jac_;
    std::vector<double> vx_, vy_, vz_, dists_, derx_, dery_, derz_;
    std::vector<int> ntype_;
    int max_count_ = 0;
};

#endif // MLIP_GPU_MTPR_FLAT_H
