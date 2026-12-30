/*   MLIP is a software for Machine Learning Interatomic Potentials.
 *   Released under the BSD 2-Clause License, see the LICENSE file.
 */

#include <memory>
#include "basic_mlip.h"
#include "common/multidimensional_arrays.h"
#include "mtpr_flat_core.h"
#include "mtpr_flat_core_prec.h"

#ifndef MLIP_MTPR_H
#define MLIP_MTPR_H

class MLMTPR : virtual public AnyLocalMLIP
{
    // Only the nonlinear fitting loop knows how long the basis is fixed.
    friend class MTPR_trainer;
    void ReleaseBasis();
    void SaveCheckpoint(const std::string& filename, std::string* indices);
    void WriteMomentIndices(std::ostream& out) const;

protected:
    int alpha_moments_count;                        //  /=================================================================================================
    int alpha_index_basic_count;                    //  |                                                                                                |
    int(*alpha_index_basic)[4] = nullptr;           //  |   Internal representation of Moment Tensor Potential basis                                     |
    int alpha_index_times_count;                    //  |   These items is required for calculation of basis functions values and their derivatives      |
    int(*alpha_index_times)[4] = nullptr;           //  |                                                                                                |
    int *alpha_moment_mapping = nullptr;            //  \=================================================================================================
    std::string pot_desc;
    std::string rbasis_type;                        //radial basis type (Chebyshev/Shapeev/Taylor polynomials + Chebyshev_repuls for artificial repulsion to min_dist)
    std::string mbasis_type = "";                   //magnetic basis type

    std::vector<double> moment_vals; //!< Array of basis function values calculated for certain atomic neighborhood
    Array3D moment_ders;//!< Array of basis function derivatives w.r.t. motion of neighboring atoms calculated for certain atomic neighborhood
    std::vector<double> basis_vals; //!< Array of the basis functions values calculated for certain neighbor    hood of the certain configuration
    Array3D basis_ders; //!< Array derivatives w.r.t. each atom in neighborhood of the basis functions values calculated for certain neighborhood of the certain configuration

    Array3D moment_jacobian_;                                               //Temporary vector for site_energy calculation
    std::vector<double> site_energy_ders_wrt_moments_;                      //Temporary vector for site_energy calculation
    std::vector<double> dist_powers_;                                       //Temporary vector for site_energy calculation
    std::vector<Vector3> coords_powers_;                                    //Temporary vector for site_energy calculation
    void CalcSiteEnergyDers(const Neighborhood& nbh) override;              //Site_energy calculation

    int inference_precision_ = 0; // 0: production FP64, 1: P32e, 2: M2, 3: P32; CPU inference only
    MtprPrecScratch<MtprPrecP32> precision_p32_;
    MtprPrecScratch<MtprPrecP32e> precision_p32e_;
    MtprPrecScratch<MtprPrecM2> precision_m2_;
    // The radial layout only depends on the basic moment indices. Keep
    // coefficients, basis parameters and neighbor data live at every call.
    std::vector<int> flat_offsets_, flat_mus_, flat_slots_;
    void BuildFlatPlan();
    MtprFlatPlan FlatPlan() const { return {flat_offsets_.data(), flat_mus_.data(), flat_slots_.data()}; }
    bool FlatView(MtprFlatPot& P);
    MtprFlatChain FlatChain() const;
    struct FlatWork {
        std::vector<double> storage;
        std::vector<int> types;
    };
    FlatWork flat_work_;
    MtprFlatSite BindFlatSite(const Neighborhood& nbh, const MtprFlatPot& P, const MtprFlatPlan& plan,
                              bool grade, FlatWork& work, MtprFlatScratch& scratch);
    std::vector<FlatWork> flat_batch_;
    std::vector<double> flat_batch_chain_;
    bool CanBatch(MtprFlatPot& P);
    // Keep the class layout independent of library build flags, including
    // when an external C++ driver uses the installed headers.
    struct CPUDispatch;
    struct CPUDispatchCache {
        std::shared_ptr<CPUDispatch> state;
        CPUDispatchCache() = default;
        // Scratch, loader handles and timing decisions belong to one
        // instance. Copying a cache always starts with an empty state.
        CPUDispatchCache(const CPUDispatchCache&) {}
        CPUDispatchCache& operator=(const CPUDispatchCache& other) {
            if (this != &other) state.reset();
            return *this;
        }
    } cpu_cache_;
    bool TryGeneratedCPU(const MtprFlatPot& P, const Neighborhood* sites, SiteResult* results);
    struct BatchOutput {
        SiteResult* results;   // MD and CalcEFS
        ActiveGrade* grade;    // optional fused MD grading
        double* energy_row;    // standalone grading
        double* site_rows;
    };
    template<int B, bool Forces>
    void CalcFlatBatch(const MtprFlatPot& P, const Neighborhood* sites, int count,
                       int first, const BatchOutput& out);
    bool CalcSiteBatch(const Neighborhood* sites, int count, int first,
                       ActiveGrade* grade, SiteResult* results) override;
    std::vector<double> grad_scratch_;                                      //Work arrays of AccumulateCombinationGradFlat
    bool AccumulateCombinationGradFlat(const Neighborhood& nbh,             //Non-magnetic fast path of AccumulateCombinationGrad; returns false if not applicable
                                       std::vector<double>& out_grad_accumulator,
                                       const double se_weight,
                                       const Vector3* se_ders_weights);
    friend class ActiveGrade;
    bool CalcSiteEnergyDersFlat(const Neighborhood& nbh, double* gradient = nullptr);                   //Non-magnetic fast path of CalcSiteEnergyDers; returns false if not applicable

    std::vector<double> grad_cache_;                                        //Per site: moments and their site energy derivatives, kept by CalcEFSForGrad for the next AccumulateEFSCombinationGrad
    std::vector<int> grad_cache_count_;                                     //Per site: neighbor count of the cached site, -1 if not cached
    std::vector<Neighborhood> grad_cache_nbhs_;                             //Exact input snapshot, indexed by central atom rather than traversal order
    std::vector<int> grad_cache_model_ints_;                                //Potential structure and atom type mapping used by the cached forward pass
    std::vector<double> grad_cache_model_doubles_;                          //Coefficients and radial parameters (publicly mutable, so a version counter is insufficient)
    bool GradCacheModelState(std::vector<int>& ints, std::vector<double>& doubles);
    const Configuration* grad_cache_cfg_ = nullptr;                         //Configuration the cache belongs to
    bool grad_cache_fill_ = false;                                          //CalcSiteEnergyDersFlat stores into the cache
    bool grad_cache_use_ = false;                                           //AccumulateCombinationGradFlat may read the cache
    bool grad_training_ = false;                                            //Called from AccumulateEFSCombinationGrad: buff_site_energy_ and buff_site_energy_ders_ are not needed
    bool chain_ordered_ = false;                                            //Every moment is complete before alpha_index_times uses it as a factor (set by Load)
    std::vector<int> flat_chain_ints_;                                      //alpha_index_times in gather form (BuildFlatChain): forward groups and destinations, then backward; empty if not applicable
    std::vector<MtprChainTerm> flat_chain_terms_;                           //Its terms, forward then backward
    std::vector<uint32_t> flat_chain_pq_;                                   //Or the compact form of the terms: indices,
    std::vector<uint8_t> flat_chain_ci_;                                    //multiplicities as indices into
    std::vector<double> flat_chain_ctab_;                                   //this table
    int flat_chain_n_[4] = {0, 0, 0, 0};                                    //Forward groups, destinations and terms, backward groups
    void BuildFlatChain();                                                  //Fills the above from alpha_index_times (Load)

    Array2D moment_jacobian_wrt_magmom_neigh; //!<Temporary vector for calculation of site energy  derivatives w.r.t. magnetic moments of neighboring atoms  
    Array1D moment_jacobian_wrt_magmom_central; //!<Temporary vector for calculation of site energy  derivatives w.r.t. magnetic moments of central atom

public:
    // Experimental Stage 3 CPU inference. Never changes the trained coefficients.
    void SetInferencePrecision(const std::string& precision);
    bool MixedPrecisionInference() const { return inference_precision_ != 0; }
    void MemAlloc();                                //Memory allocation
    double scaling = 1.0;                           //How to scale moments
    std::vector<double> regression_coeffs;          //Regression coefficients
    Array3D radial_coeffs;                          //Array of radial coefficients found by BFGS
    int mbasis_size = 1;
    bool fast_site_energy = true;                   //Use the fast paths where they apply: site energy and derivatives (non-magnetic MTP with RBChebyshev[_repuls] radial basis; identical results) and gradients w.r.t. coefficients (non-magnetic MTP; results equal up to round-off). false forces the general loops

    bool inited = false;                                //Whether potential has already been trained

    std::vector<int> atomic_numbers;                    // Array of atomic numbers present in current potential. These can be relative and absolute ones

    std::vector<double> energy_cmpnts;                  // Energy components for SLAE matrix
    Array3D forces_cmpnts;                              // Force components for SLAE matrix
    Array3D stress_cmpnts;                              // Stress components for SLAE matrix

    void CalcBasisFuncs(Neighborhood& Neighborhood, std::vector<double>& bf_vals); //Linear basic functions calculation
    void CalcBasisFuncsDers(const Neighborhood& Neighborhood);      //Linear basic functions and their derivatives calculation
    void CalcEFSComponents(Configuration& cfg);                     //Calculate the components for linear regression matrix
    void CalcEComponents(Configuration& cfg);           //Calculate the components for linear regression matrix
    void CalcEFS(Configuration& cfg) override
    {
        AnyLocalMLIP::CalcEFS(cfg);
        cfg.features["EFS_by"] = "MultiMTP" + to_string(alpha_count);
    }
    void CalcEFSForGrad(Configuration& cfg) override;                       //CalcEFS keeping the moments of each site for the next AccumulateEFSCombinationGrad
    // Paired evaluation for the final training report and energy-only selection.
    void CalcEFSAndEnergyGrad(Configuration& cfg, std::vector<double>& gradient);
    bool CalcGradeRows(const std::vector<Neighborhood>& sites, double* energy_row, double* site_rows) override;
    void AccumulateEFSCombinationGrad(Configuration& cfg,                   //Skips the site energies and their derivatives, and reuses the moments kept by CalcEFSForGrad
                                      double ene_weight,
                                      const std::vector<Vector3>& frc_weights,
                                      const Matrix3& str_weights,
                                      Array1D& out_grads_accumulator) override;

    bool CalcEFSLammps(int inum, int nall, const int* ilist, const int* numneigh, int* const* firstneigh,     //EFS straight from a LAMMPS neighbor list (see AnyLocalMLIP)
                       double* const* x, const int* types, double** f, double& en, double* stresses, double* site_en) override
    {
        CalcEFSLammpsBySites(inum, nall, ilist, numneigh, firstneigh, x, types, f, en, stresses, site_en);
        return true;
    }

    void AccumulateCombinationGrad( const Neighborhood& nbh,
                                    std::vector<double>& out_grad_accumulator,
                                    const double se_weight = 0.0,
                                    const Vector3* se_ders_weights = nullptr) override;
    MLMTPR():
        AnyLocalMLIP() {
    }
    MLMTPR(const std::string& mtpfnm) : MLMTPR() {
        Load(mtpfnm);
    }

    ~MLMTPR();

    void Load(const std::string& filename) override;                //Load potential from the file
    void Save(const std::string& filename) override;                //Save potential to the file
	
    int CoeffCount() //!< number of coefficients
    {
        return (int)regression_coeffs.size();
    }
    double* Coeff() //!< coefficients themselves
    {
        return &regression_coeffs[0];
    }
	int Rsize()  //<! returns the amount of radial coefficients in a regression_coeffs array
	{
		return p_RadialBasis->size*mbasis_size*mbasis_size*species_count*species_count*radial_func_count;
	}
	int LinSize()  //<! amount of linear coefficients in a regression_coeffs array
	{
		return CoeffCount() - Rsize();
	}
	inline double& linear_coeffs(int ind) //!< Pointer to linear coefficients (inside the global coefficients vector) found by SLAE solving
    {
        return regression_coeffs[Rsize()+ind];
    }
    int Get_RB_size() 
    {
        return p_RadialBasis->size;
    }
    int type_from_atomic_number(int a_num) {                //!< returns the relative type (0,1,2,..) in the potential of the atomic number (33,47,..). Returns -1 if the atomic number is not present
        for (int i = 0; i < species_count; i++)
        {
            if (atomic_numbers[i] == a_num)
                return i;
        }
            
        throw MlipException("Atomic number "+to_string(a_num) +" is not present in the MTP potential!");                    
    }

    void AddPenaltyGrad(const double coeff, 
                        double& out_penalty_accumulator, 
                        Array1D* out_penalty_grad_accumulator = nullptr) override;     //!< add the penalty and its gradient to the loss function

    //! The tables of the flat evaluators (mtpr_flat_core.h, the GPU code): fills P with pointers to
    //! regression_coeffs and to aib, ait, amm (alpha_index_basic, alpha_index_times and
    //! alpha_moment_mapping, flattened here). False if they do not apply: magnetic potential or a
    //! radial basis other than RBChebyshev[_repuls].
    bool GetFlatPot(MtprFlatPot& P, std::vector<int>& aib, std::vector<int>& ait, std::vector<int>& amm);

    int alpha_count;                            //!< Basis functions count 
    int alpha_scalar_moments;                   //!< = alpha_count-1 (MTP-basis except constant function)
    int radial_func_count;                      //!< number of radial basis functions used
    int species_count;                          //!< number of components present in the potential

    std::vector<double> reg_vector;             //!< this will be added to the diagonal of SLAE matrix during training
    void Orthogonalize();                       //!<Orthogonalize the basic functions
    std::vector<int> LinBasisDegrees() const;   //!< Number of radial factors in each linear basis function (0 for the species constants); empty if they are not homogeneous in the radial functions

    void AddSpecies(std::set<int> species, bool init_random=true);
};



#endif
