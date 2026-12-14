/*   MLIP is a software for Machine Learning Interatomic Potentials.
 *   Released under the BSD 2-Clause License, see the LICENSE file.
 *
 *   This file contributors: Alexander Shapeev, Evgeny Podryabinkin, Ivan Novikov
 */


#include "basic_mlip.h"
#include "active_grade.h"


using namespace std;


void AnyLocalMLIP::InitMagMomBasis(Configuration& cfg)
{
    //cfg_magnetic_basis_val.set(0);
    //cfg_magnetic_basis_der.set(0);
    if (p_MagneticBasis != nullptr && cfg.has_magmom()) {
        cfg.has_en_der_wrt_magmom(true);
        memset(&cfg.en_der_wrt_magmom(0, 0), 0, cfg.size() * sizeof(Vector3));
        cfg_magnetic_basis_val.resize((int)cfg.nbhs.size(), p_MagneticBasis->size);
        cfg_magnetic_basis_der.resize((int)cfg.nbhs.size(), p_MagneticBasis->size);
        for (int i = 0; i < cfg.nbhs.size(); i++) {
            p_MagneticBasis->Calc(cfg.magmom(i)[0]);
            p_MagneticBasis->CalcDers(cfg.magmom(i)[0]);
            for (int j = 0; j < p_MagneticBasis->size; j++) {
                cfg_magnetic_basis_val(i, j) = p_MagneticBasis->vals[j];
                cfg_magnetic_basis_der(i, j) = p_MagneticBasis->ders[j];
            }
        }
    }
    else {
        cfg_magnetic_basis_val.resize((int)cfg.nbhs.size(), 1);
        cfg_magnetic_basis_der.resize((int)cfg.nbhs.size(), 1);
        for (int i = 0; i < cfg.nbhs.size(); i++) {
            cfg_magnetic_basis_val(i, 0) = 1;
            cfg_magnetic_basis_der(i, 0) = 0;
        }
    }
}

void AnyLocalMLIP::Save(const std::string& filename)        //!< Saves MLIP's data to file
{
    Warning("AnyLocalMLIP: Save method is not implemented for this MLIP");
}

void AnyLocalMLIP::Load(const std::string& filename)        //!< Loads MLIP from file 
{
    Warning("AnyLocalMLIP: Load method is not implemented for this MLIP");
}

double AnyLocalMLIP::SiteEnergy(const Neighborhood & nbh)   //!< 
{
    CalcSiteEnergyDers(nbh);
    return buff_site_energy_;
}

// Must update buff_site_energy_ and buff_site_energy_ders_
void AnyLocalMLIP::CalcSiteEnergyDers(const Neighborhood& nbh)
{
    buff_site_energy_ = 0;
    FillWithZero(buff_site_energy_ders_);    
    AccumulateCombinationGrad(nbh, tmp_grad_accumulator_, 0.0, nullptr);
}

//! Must calculate gradient of site energy w.r.t. coefficients and add it to second argument array
void AnyLocalMLIP::AddSiteEnergyGrad(const Neighborhood& nbh, 
                                     std::vector<double>& out_se_grad_accumulator) 
{
    AccumulateCombinationGrad(nbh, out_se_grad_accumulator, 1.0, nullptr);
}

// Calculate gradient of site energy w.r.t. coefficients and write them in second argument
void AnyLocalMLIP::CalcSiteEnergyGrad(const Neighborhood& nbh, std::vector<double>& out_se_grad)
{
    out_se_grad.resize(CoeffCount());
    FillWithZero(out_se_grad);

    AddSiteEnergyGrad(nbh, out_se_grad);
}

void AnyLocalMLIP::CalcForcesGrad(Configuration& cfg, Array3D& out_frc_grad)
{
    // calculating EFS components
    if (cfg.nbh_cutoff != CutOff())
        cfg.InitNbhs(CutOff());

    out_frc_grad.resize((int)cfg.size(), 3, CoeffCount());
    out_frc_grad.set(0);

    InitMagMomBasis(cfg);

    std::vector<Vector3> dir;

    for (Neighborhood& nbh : cfg.nbhs)
    {
        dir.resize(nbh.count);

        for (int j=0; j<nbh.count; j++)
            for (int a=0; a<3; a++)
            {
                FillWithZero(dir);
                dir[j][a] = 1;
                FillWithZero(tmp_grad_accumulator_);
                AccumulateCombinationGrad(nbh, tmp_grad_accumulator_, 0, &dir[0]);
                for (int k=0; k<CoeffCount(); k++)
                {
                    out_frc_grad(nbh.my_ind, a, k) += tmp_grad_accumulator_[k];
                    out_frc_grad(nbh.inds[j], a, k) -= tmp_grad_accumulator_[k];
                }
            }
    }

    // Not optimal implementation from the performance point of view
    // it is caused by LAMMPS limitation on the array size for reverse communication.
    // now this limit is set to comm_reverse=3 (i.e. array size limit is 3*cfg.size())
    // However we need in communication of the array with comm_reverse=3*CoeffCount() (i.e. array size limit is 3*cfg.size()*CoeffCount())
    // It is nessessary to think and study how to _properly_ avoid such inefficient way
    if (cfg.p_void_pair && mpi.LammpsCallbackComm)
    {
        Array2D tmp((int)cfg.size(), 3);

        for (int k=0; k<CoeffCount(); k++)
        {
            for (int i=0; i<cfg.size(); i++)
                for (int a=0; a<3; a++)
                    tmp(i, a) = out_frc_grad(i, a, k);

            mpi.LammpsCallbackComm(cfg.p_void_pair, (cfg.size()==0) ? nullptr : &tmp(0, 0));

            for (int i=0; i<cfg.size(); i++)
                for (int a=0; a<3; a++)
                    out_frc_grad(i, a, k) = tmp(i, a);
        }
    }
}

void AnyLocalMLIP::CalcStressesGrads(Configuration & cfg, Array3D & out_str_grad)
{
    out_str_grad.resize(3, 3, CoeffCount());
    out_str_grad.set(0);

    // calculating EFS components
    if (cfg.nbh_cutoff != CutOff())
        cfg.InitNbhs(CutOff());

    InitMagMomBasis(cfg);

    // A strain component weights all bond derivatives at once. There
    // are nine directions per site irrespective of the neighbor count.
    vector<Vector3> dir;
    for (const Neighborhood& nbh : cfg.nbhs) {
        if (!nbh.count) continue;
        dir.resize(nbh.count);
        for (int a = 0; a < 3; ++a) {
            FillWithZero(dir);
            for (int b = 0; b < 3; ++b) {
                for (int j = 0; j < nbh.count; ++j) dir[j][a] = -nbh.vecs[j][b];
                FillWithZero(tmp_grad_accumulator_);
                AccumulateCombinationGrad(nbh, tmp_grad_accumulator_, 0, dir.data());
                for (int k = 0; k < CoeffCount(); ++k)
                    out_str_grad(a, b, k) += tmp_grad_accumulator_[k];
            }
        }
    }
}

void AnyLocalMLIP::CalcEFSGrads(Configuration & cfg, 
                                Array1D & out_ene_grad, 
                                Array3D & out_frc_grad, 
                                Array3D & out_str_grad)
{
    // calculating EFS components
    if (cfg.nbh_cutoff != CutOff())
        cfg.InitNbhs(CutOff());

    out_ene_grad.resize(CoeffCount());
    FillWithZero(out_ene_grad);
    out_frc_grad.resize((int)cfg.size(), 3, CoeffCount());
    out_frc_grad.set(0);
    out_str_grad.resize(3, 3, CoeffCount());
    out_str_grad.set(0);

    vector<Vector3> dir;

    InitMagMomBasis(cfg);

    for (Neighborhood& nbh : cfg.nbhs)
    {
        dir.resize(nbh.count);
        AccumulateCombinationGrad(nbh, out_ene_grad, 1, nullptr);
        
        for (int j=0; j<nbh.count; j++)
        {
            for (int a=0; a<3; a++)
            {
                FillWithZero(dir);
                dir[j][a] = 1;
                FillWithZero(tmp_grad_accumulator_);
                AccumulateCombinationGrad(nbh, tmp_grad_accumulator_, 0, &dir[0]);
                for (int k=0; k<CoeffCount(); k++)
                {
                    out_frc_grad(nbh.my_ind, a, k) += tmp_grad_accumulator_[k];
                    out_frc_grad(nbh.inds[j], a, k) -= tmp_grad_accumulator_[k];
                    
                    for (int b=0; b<3; b++)
                        out_str_grad(a, b, k) -= tmp_grad_accumulator_[k] * nbh.vecs[j][b];
                }
            }
        }
    }

    // Not optimal implementation from the performance point of view
    // it is caused by LAMMPS limitation on the array size for reverse communication.
    // now this limit is set to comm_reverse=3 (i.e. array size limit is 3*cfg.size())
    // However we need in communication of the array with comm_reverse=3*CoeffCount() (i.e. array size limit is 3*cfg.size()*CoeffCount())
    // It is nessessary to think and study how to _properly_ avoid such inefficient way
    if (cfg.p_void_pair && mpi.LammpsCallbackComm)
    {
        Array2D tmp((int)cfg.size(), 3);

        for (int k=0; k<CoeffCount(); k++)
        {
            for (int i=0; i<cfg.size(); i++)
                for (int a=0; a<3; a++)
                    tmp(i, a) = out_frc_grad(i, a, k);

            mpi.LammpsCallbackComm(cfg.p_void_pair, (cfg.size()==0) ? nullptr : &tmp(0, 0));

            for (int i=0; i<cfg.size(); i++)
                for (int a=0; a<3; a++)
                    out_frc_grad(i, a, k) = tmp(i, a);
        }
    }
}

//! Function implementing soft constraints on coefficients (e.g., so that the norm of the radial function is 1) or regularization implementing as penalty to training procedure
void AnyLocalMLIP::AddPenaltyGrad(  const double coeff, 
                                    double & out_penalty_accumulator, 
                                    Array1D * out_penalty_grad_accumulator) 
{
}

AnyLocalMLIP::AnyLocalMLIP(double _min_val, double _max_val, int _radial_basis_size)
{
    p_RadialBasis = new Basis_Shapeev(_min_val, _max_val, _radial_basis_size);
    //p_RadialBasis = new RB_Chebyshev(_min_val, _max_val, _radial_basis_size);
    //p_RadialBasis = new Basis_Chebyshev(_min_val, _max_val, _radial_basis_size);
    rb_owner = true;
}

AnyLocalMLIP::AnyLocalMLIP(AnyBasis* p_radial_basis, AnyBasis* p_magnetic_basis)
{
    p_RadialBasis = p_radial_basis;
    p_MagneticBasis = p_magnetic_basis;
    rb_owner = false;
}

AnyLocalMLIP::~AnyLocalMLIP()
{
    if (rb_owner && p_RadialBasis != nullptr)
        delete p_RadialBasis;
    if (rb_owner && p_MagneticBasis != nullptr)
        delete p_MagneticBasis;
}

void AnyLocalMLIP::CalcE(Configuration& cfg)
{
    cfg.energy = 0;

    // calculating EFS components
    if (cfg.nbh_cutoff != CutOff())
        cfg.InitNbhs(CutOff());

    InitMagMomBasis(cfg);

    for (const Neighborhood& nbh : cfg.nbhs)
        cfg.energy += SiteEnergy(nbh);

    cfg.has_energy(true);
}

void AnyLocalMLIP::EvaluateSite(const Neighborhood& nbh, const SiteResult* prepared,
                                 ActiveGrade* grade, int index)
{
    buff_site_energy_ders_.resize(nbh.count);
    if (prepared) {
        buff_site_energy_ = prepared->energy;
        for (int j = 0; j < nbh.count; ++j)
            buff_site_energy_ders_[j] = prepared->derivative(j);
    } else {
        buff_site_energy_ = 0;
        if (grade) grade->CalcSite(nbh, index);
        else CalcSiteEnergyDers(nbh);
    }
}

void AnyLocalMLIP::CalcEFSLammpsBySites(int inum, int nall, const int* ilist, const int* numneigh, int* const* firstneigh,
                                        double* const* x, const int* types, double** f, double& en, double* stresses, double* site_en, ActiveGrade* grade)
{
    const int NEIGHMASK = 0x3FFFFFFF;
    const double cutoff = CutOff();

    // no magnetic moments come from LAMMPS (same state as InitMagMomBasis() sets for a configuration without them)
    if (cfg_magnetic_basis_val.size2 != 1) {
        cfg_magnetic_basis_val.resize(1, 1);
        cfg_magnetic_basis_der.resize(1, 1);
        cfg_magnetic_basis_val(0, 0) = 1;
        cfg_magnetic_basis_der(0, 0) = 0;
    }

    lammps_forces_.resize(nall);
    if (nall > 0)
        memset(&lammps_forces_[0], 0, nall * sizeof(Vector3));
    double energy = 0.0;
    Matrix3 strs;
    memset(&strs[0][0], 0, sizeof(Matrix3));

    auto resize_neighbors = [](Neighborhood& nbh, int n) {
        nbh.inds.resize(n);
        nbh.vecs.resize(n);
        nbh.dists.resize(n);
        nbh.types.resize(n);
    };
    if (lammps_nbhs_.empty()) lammps_nbhs_.resize(max_site_batch);
    SiteResult results[max_site_batch];
    for (int first = 0; first < inum; ) {
        const int count = std::min<int>(max_site_batch, inum-first);
        for (int s = 0; s < count; ++s) {
            Neighborhood& nbh = lammps_nbhs_[s];
            const int i = ilist[first+s];
            const double xtmp = x[i][0];
            const double ytmp = x[i][1];
            const double ztmp = x[i][2];
            const int* jlist = firstneigh[i];
            const int jnum = numneigh[i];

            if (nbh.types.size() < size_t(jnum)) resize_neighbors(nbh, jnum);
            int valid = 0;
            nbh.my_type = types[i] - 1;
            nbh.my_ind = i;

            for (int jj = 0; jj < jnum; jj++)
            {
                const int j = jlist[jj] & NEIGHMASK;

                const double delx = x[j][0] - xtmp;
                const double dely = x[j][1] - ytmp;
                const double delz = x[j][2] - ztmp;
                const double r = sqrt(delx*delx + dely*dely + delz*delz);

                // Compact the full list in order. A neighbor in the skin
                // leaves this slot free for the next one (valid <= jj).
                nbh.inds[valid] = j;
                nbh.vecs[valid] = Vector3(delx, dely, delz);
                nbh.dists[valid] = r;
                nbh.types[valid] = types[j] - 1;
                valid += r < cutoff;
            }
            nbh.count = valid;
        }

        const bool prepared = CalcSiteBatch(lammps_nbhs_.data(), count, first, grade, results);
        for (int s = 0; s < count; ++s) {
            Neighborhood& nbh = lammps_nbhs_[s];
            const int i = nbh.my_ind;
            // Preserve exact vector sizes for single-site implementations.
            if (!prepared) resize_neighbors(nbh, nbh.count);
            // Scatter directly from the batch. Only the last site's
            // derivatives need to survive in the public buffers.
            if (prepared && first+s+1 < inum)
                buff_site_energy_ = results[s].energy;
            else
                EvaluateSite(nbh, prepared ? results+s : nullptr, grade, first+s);
            if (site_en != nullptr)
                site_en[i] = buff_site_energy_;
            energy += buff_site_energy_;

            auto derivative = [&](int j) {
                return prepared ? results[s].derivative(j) : buff_site_energy_ders_[j];
            };
            for (int j = 0; j < nbh.count; j++) {
                const Vector3 force = derivative(j);
                lammps_forces_[i] += force;
                lammps_forces_[nbh.inds[j]] -= force;
            }

            if (stresses)
                for (int j = 0; j < nbh.count; j++) {
                    const Vector3 force = derivative(j);
                    for (int a = 0; a < 3; a++)
                        for (int b = 0; b < 3; b++)
                            strs[a][b] -= force[a] * nbh.vecs[j][b];
                }
        }
        first += count;
    }

    en = energy;
    for (int i = 0; i < nall; i++)
        for (int a = 0; a < 3; a++)
            f[i][a] += lammps_forces_[i][a];
    if (stresses)
        for (int a = 0; a < 3; a++)
            for (int b = 0; b < 3; b++)
                stresses[3*a+b] = strs[a][b];
}

void AnyLocalMLIP::CalcEFS(Configuration& cfg)
{
    ResetEFS(cfg);

    if (cfg.nbh_cutoff != CutOff())
        cfg.InitNbhs(CutOff());

    InitMagMomBasis(cfg);

    SiteResult results[max_site_batch];
    for (size_t first = 0; first < cfg.nbhs.size(); ) {
        const int count = int(std::min<size_t>(max_site_batch, cfg.nbhs.size()-first));
        const bool prepared = !cfg.has_en_der_wrt_magmom() &&
            CalcSiteBatch(&cfg.nbhs[first], count, int(first), nullptr, results);
        for (int s = 0; s < count; ++s) {
            const Neighborhood& nbh = cfg.nbhs[first+s];
            EvaluateSite(nbh, prepared ? results+s : nullptr, nullptr, int(first)+s);

            if (cfg.has_site_energies())
                cfg.site_energy(nbh.my_ind) = buff_site_energy_;
            cfg.energy += buff_site_energy_;

            for (int j = 0; j < nbh.count; j++) {
                cfg.force(nbh.my_ind) += buff_site_energy_ders_[j];
                cfg.force(nbh.inds[j]) -= buff_site_energy_ders_[j];
                if (cfg.has_en_der_wrt_magmom())
                    cfg.en_der_wrt_magmom(nbh.inds[j])[0] += buff_se_ders_wrt_magmom_neigh_[j];
            }
            if (cfg.has_en_der_wrt_magmom())
                cfg.en_der_wrt_magmom(nbh.my_ind)[0] += buff_se_ders_wrt_magmom_central_;

            for (int j = 0; j < nbh.count; j++)
                for (int a = 0; a < 3; a++)
                    for (int b = 0; b < 3; b++)
                        cfg.stresses[a][b] -= buff_site_energy_ders_[j][a] * nbh.vecs[j][b];
        }
        first += count;
    }

    // Transfer en_der_wrt_magmom from ghost to original atoms (LAMMPS may do it second time)
    if (cfg.p_void_pair && mpi.LammpsCallbackComm && cfg.has_en_der_wrt_magmom())
    {
        double* comm_arr = (cfg.has_en_der_wrt_magmom() ? &cfg.en_der_wrt_magmom(0, 0) : nullptr);
        mpi.LammpsCallbackComm(cfg.p_void_pair, comm_arr);

        // make data on ghost atoms equal zero to prevent errors after second communication that may be attemped by LAMMPS
        for (int i=0; i<cfg.size(); i++)
            if (cfg.ghost_inds.count(i) != 0)
            {
                cfg.en_der_wrt_magmom(i, 0) = 0.0;
                cfg.en_der_wrt_magmom(i, 1) = 0.0;
                cfg.en_der_wrt_magmom(i, 2) = 0.0;
            }
    }
}

// Calculate gradient of energy w.r.t. coefficients and write them in second argument
void AnyLocalMLIP::CalcEnergyGrad(Configuration & cfg, std::vector<double>& out_energy_grad)
{
    out_energy_grad.resize(CoeffCount());
    FillWithZero(out_energy_grad);

    if (cfg.nbh_cutoff != CutOff())
        cfg.InitNbhs(CutOff());

    InitMagMomBasis(cfg);

    for (const Neighborhood& nbh : cfg.nbhs)
        AddSiteEnergyGrad(nbh, out_energy_grad);
}

void AnyLocalMLIP::AccumulateEFSCombinationGrad(Configuration &cfg,
                                                double ene_weight,
                                                const std::vector<Vector3>& frc_weights,
                                                const Matrix3& str_weights,
                                                std::vector<double>& out_grads_accumulator)
{
    out_grads_accumulator.resize(CoeffCount());

    if (cfg.nbh_cutoff != CutOff())
        cfg.InitNbhs(CutOff());

    /*    InitMagMomBasis(cfg); */

    for (Neighborhood& nbh : cfg.nbhs)
    {
        tmp_se_ders_weights_.resize(nbh.count);
        FillWithZero(tmp_se_ders_weights_);

        for (int j = 0; j < nbh.count; j++) {
            tmp_se_ders_weights_[j] += frc_weights[nbh.my_ind];
            tmp_se_ders_weights_[j] -= frc_weights[nbh.inds[j]];
        }

        for (int j = 0; j < nbh.count; j++)
            for (int a = 0; a < 3; a++)
                for (int b = 0; b < 3; b++)
                    tmp_se_ders_weights_[j][a] += str_weights[a][b] * nbh.vecs[j][b];

        bool grad_zero = true;
        for (int i=0; i<3*tmp_se_ders_weights_.size(); i++)
            if (tmp_se_ders_weights_[i/3][i%3] != 0.0)
            {
                grad_zero = false;
                break;
            }

        if (grad_zero)
        {
            AccumulateCombinationGrad(  nbh,
                                        out_grads_accumulator,
                                        ene_weight,
                                        nullptr);
        }
        else
        {
            AccumulateCombinationGrad(  nbh, 
                                        out_grads_accumulator, 
                                        ene_weight, 
                                        &tmp_se_ders_weights_[0]);
        }
    }
}
