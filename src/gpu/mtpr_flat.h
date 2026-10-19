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
        if (!GetFlatPot(P_, aib_flat_, ait_flat_, amm_flat_))
            ERROR("GPU MTP supports only non-magnetic potentials with RBChebyshev or "
                  "RBChebyshev_repuls radial basis");
    }

    const MtprFlatPot& flat_pot() const { return P_; }

private:
    MtprFlatPot P_{};
    std::vector<int> aib_flat_, ait_flat_, amm_flat_;
};

#endif // MLIP_GPU_MTPR_FLAT_H
