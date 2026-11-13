/*   This software is called MLIP for Machine Learning Interatomic Potentials.
 *   MLIP can only be used for non-commercial research and cannot be re-distributed.
 *   See the LICENSE file for details.
 *
 *   MLMTPR whose site evaluation runs mtpr_flat_site_prec in a chosen precision variant
 *   (mtpr_flat_core_prec.h), for the precision study tools precision_test and smoothness_test.
 */
#ifndef MLIP_TOOLS_PRECISION_MTPR_H
#define MLIP_TOOLS_PRECISION_MTPR_H

#include "../mtpr.h"
#include "../mtpr_flat_core_prec.h"

#include <string>
#include <vector>

class MLMTPR_prec : public MLMTPR
{
public:
    int variant = -1;                       //!< -1: production path, otherwise an index into kVariants
    std::vector<MtprPrecDiag> diags;        //!< per site of the last CalcEFS, when collect_diag
    std::vector<double> lin_energy;         //!< per site: sum_i c_i B_i (site energy minus the type constant)
    bool collect_diag = false;

    explicit MLMTPR_prec(const std::string& fnm) : MLMTPR(fnm)
    {
        if (!GetFlatPot(P_, aib_, ait_, amm_))
            ERROR("precision_test supports only non-magnetic potentials with the RBChebyshev[_repuls] basis");
    }

protected:
    void CalcSiteEnergyDers(const Neighborhood& nbh) override
    {
        if (variant < 0) { MLMTPR::CalcSiteEnergyDers(nbh); return; }
        const int count = nbh.count;
        vx_.resize(count); vy_.resize(count); vz_.resize(count); types_.resize(count);
        dx_.resize(count); dy_.resize(count); dz_.resize(count);
        for (int j = 0; j < count; j++) {
            vx_[j] = nbh.vecs[j][0]; vy_[j] = nbh.vecs[j][1]; vz_[j] = nbh.vecs[j][2];
            types_[j] = type_from_atomic_number(nbh.types[j]);
        }
        const int tc = type_from_atomic_number(nbh.my_type);
        MtprPrecDiag dg;
        MtprPrecDiag* pd = collect_diag ? &dg : nullptr;
        double e = 0.0;
#define MLIP_PREC_CALL(PR, S) mtpr_flat_site_prec<PR>(P_, S, count, tc, vx_.data(), vy_.data(), vz_.data(), \
            nbh.dists.data(), types_.data(), &e, dx_.data(), dy_.data(), dz_.data(), pd); break
        switch (variant) {
            case 0: MLIP_PREC_CALL(MtprPrecP64, s64_);
            case 1: MLIP_PREC_CALL(MtprPrecP32, s32_);
            case 2: MLIP_PREC_CALL(MtprPrecM1, sm1_);
            case 3: MLIP_PREC_CALL(MtprPrecM2, sm2_);
            case 4: MLIP_PREC_CALL(MtprPrecTab32, st_);
            case 5: MLIP_PREC_CALL(MtprPrecChain32, sc_);
            default: MLIP_PREC_CALL(MtprPrecP32e, se_);
        }
#undef MLIP_PREC_CALL
        buff_site_energy_ = e;
        buff_site_energy_ders_.resize(count);
        for (int j = 0; j < count; j++)
            buff_site_energy_ders_[j] = Vector3(dx_[j], dy_[j], dz_[j]);
        buff_se_ders_wrt_magmom_neigh_.assign(count, 0.0);
        buff_se_ders_wrt_magmom_central_ = 0;
        if (collect_diag) {
            diags.push_back(dg);
            lin_energy.push_back(e - regression_coeffs[Rsize() + tc]);
        }
    }

private:
    MtprFlatPot P_{};
    std::vector<int> aib_, ait_, amm_;
    std::vector<double> vx_, vy_, vz_, dx_, dy_, dz_;
    std::vector<int> types_;
    MtprPrecScratch<MtprPrecP64> s64_;
    MtprPrecScratch<MtprPrecP32> s32_;
    MtprPrecScratch<MtprPrecM1> sm1_;
    MtprPrecScratch<MtprPrecM2> sm2_;
    MtprPrecScratch<MtprPrecTab32> st_;
    MtprPrecScratch<MtprPrecChain32> sc_;
    MtprPrecScratch<MtprPrecP32e> se_;
};

static const char* kVariants[] = { "P64", "P32", "M1", "M2", "Tab32", "Chain32", "P32e" };
static const int kNumVariants = 7;

//! Index of a variant name in kVariants, -1 if unknown.
inline int prec_variant_index(const std::string& name)
{
    for (int v = 0; v < kNumVariants; v++)
        if (name == kVariants[v]) return v;
    return -1;
}

#endif // MLIP_TOOLS_PRECISION_MTPR_H
