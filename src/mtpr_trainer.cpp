/*   MLIP is a software for Machine Learning Interatomic Potentials.
 *   Released under the BSD 2-Clause License, see the LICENSE file.
 */


#include "mtpr_trainer.h"
#include <sstream>
#include <algorithm>
#include <chrono>
#include <cstring>
#include <typeinfo>
#ifdef MLIP_CUDA
#include "gpu/mtpr_cuda_loss.h"
#endif


using namespace std;


std::stringstream logstrm1; 					  //stream for output

void MTPR_trainer::ClearSLAE()
{
    const int n = p_mlmtpr->alpha_count - 1 + p_mlmtpr->species_count;    // Matrix size

    lin_vector.resize(n); FillWithZero(lin_vector);
    lin_matrix.resize(n*n); FillWithZero(lin_matrix);

    lin_eqn_count = 0;
    lin_scalar = 0.0;
}

void MTPR_trainer::SymmetrizeSLAE()
{
    const int n = p_mlmtpr->alpha_count + p_mlmtpr->species_count - 1;        // Matrix size

    for (int i = 0; i < n; i++)
        for (int j = i + 1; j < n; j++)
            lin_matrix[j*n + i] = lin_matrix[i*n + j];
}

void MTPR_trainer::SolveSLAE(int TS_size)
{
    SymmetrizeSLAE();

    int n = p_mlmtpr->alpha_count - 1 + p_mlmtpr->species_count;        // Matrix size

    if (!reg_init)       //checking the condition of changing the regularization
        for (int i=0; i<n; i++) // TODO: why __max, not std::max?
            if ((p_mlmtpr->reg_vector[i] < 1e-2 * reg_param * __max(1, lin_matrix[i*n + i])/TS_size)
                || (p_mlmtpr->reg_vector[i] > 1e2 * reg_param * __max(1, lin_matrix[i*n + i])/TS_size))
            {
                reg_init=true;
                logstrm1 << "Regularization parameters updated. Hessian in BFGS is reset"  << endl;
                MLP_LOG("fit", logstrm1.str()); logstrm1.str("");
                break;
            }

    if (reg_init)    //if we need to change the regularization
        for (int i=0; i<n; i++)
            p_mlmtpr->reg_vector[i] = reg_param*__max(1, lin_matrix[i*n + i])/TS_size; //assigning a regularization proportional to the matrix element size

    // Regularization 
    for (int i=0; i<n; i++)
        lin_matrix[i*n + i] += p_mlmtpr->reg_vector[i]*TS_size;

    // Gaussian Elimination with leading row swaps
    for (int i=0; i<n-1; i++)
    {
        double& m_ii = lin_matrix[i*n + i];
        // find row j0 with maximal in modulus element max_el in i-th column
        int j0 = i;
        double max_el = m_ii;
        for (int j=i+1; j<n; j++)
        {
            double foo = fabs(lin_matrix[j*n + i]);
            if (foo > max_el)
            {
                max_el = foo;
                j0 = j;
            }
        }

        // Gaussian elimination
        for (int j=i+1; j<n; j++) {
            double ratio = lin_matrix[j*n + i] / m_ii;
            for (int k=i; k<n; k++)
                lin_matrix[j*n + k] -= ratio * lin_matrix[i*n + k];
            lin_vector[j] -= ratio * lin_vector[i];
        }
    }

    //solving the SLAE
    p_mlmtpr->linear_coeffs(n - 1) = lin_vector[n - 1] / lin_matrix[(n - 1)*n + (n - 1)];
    for (int i = (n - 2); i >= 0; i--) {
        double temp = lin_vector[i];
        for (int j = (i + 1); j < n; j++) {
            temp -= (lin_matrix[i*n + j] * p_mlmtpr->linear_coeffs(j));
        }
        p_mlmtpr->linear_coeffs(i) = temp / lin_matrix[i*n + i];
    }
}

// TODO: remove weight?
void MTPR_trainer::AddToSLAE(Configuration& cfg, double weight)
{
    if (cfg.nbh_cutoff != p_mlip->CutOff())
        cfg.InitNbhs(p_mlip->CutOff());

    if (cfg.nbhs.size() == 0)         //ignore empty configurations      
        return;

    int n = p_mlmtpr->alpha_count - 1 + p_mlmtpr->species_count;        // Matrix size

    p_mlmtpr->CalcEFSComponents(cfg);		//calculate the values necessary for the SLAE formation

    logstrm1.precision(8);

    int fn = norm_by_forces;	//this makes the weights of different forces different (if fn==1)
    double d = 0.1;
    double avef = 0;

    if (cfg.has_forces())
        for (int ind = 0; ind < cfg.nbhs.size(); ind++)
            avef += cfg.force(ind).NormSq() / cfg.nbhs.size();

    // The weights are evaluated once per equation instead of once per matrix element, and
    // the matrix is filled row by row over contiguous copies of the components. Every
    // element still receives the same terms, computed by the same operations, in the same
    // order (energy; forces by atom, then component; stresses by a, then b), so the SLAE
    // is bit-identical to the element-by-element loops.
    const double den = d + fn*avef;
    const int N = cfg.nbhs.size();

    if (cfg.has_energy()) {
        const double we = weight * wgt_energy(cfg);
        const double* e = &p_mlmtpr->energy_cmpnts[0];

        for (int i = 0; i < n; i++) {
            double* row = &lin_matrix[i*n];
            const double ci = we * e[i];
            for (int j = i; j < n; j++)
                row[j] += ci * e[j] * d / den;
        }

        for (int i = 0; i < n; i++)
            lin_vector[i] += we * e[i] * cfg.energy*d / den;

        lin_scalar += we * cfg.energy * cfg.energy *d / den;

        lin_eqn_count += (weight > 0) ? 1 : ((weight < 0) ? -1 : 0);
    }

    if ((wgt_eqtn_forces > 0) && (cfg.has_forces())) {
        slae_wgt_.resize(3*N);
        for (int ind = 0; ind < N; ind++)
            for (int a = 0; a < 3; a++)
                slae_wgt_[3*ind + a] = weight * wgt_forces(cfg, ind, a);

        // blocks of atoms: their 3*B component rows stay in cache while each matrix row is updated
        const int B = 8;
        slae_rows_.resize(3*B*n);
        for (int ind0 = 0; ind0 < N; ind0 += B) {
            const int nr = 3 * std::min(B, N - ind0);
            for (int r = 0; r < nr; r++) {
                const int ind = ind0 + r/3;
                const int a = r % 3;
                for (int k = 0; k < n; k++)
                    slae_rows_[r*n + k] = p_mlmtpr->forces_cmpnts(cfg.nbhs[ind].my_ind, k, a);
            }
            for (int i = 0; i < n; i++) {
                double* row = &lin_matrix[i*n];
                for (int r = 0; r < nr; r++) {
                    const double* f = &slae_rows_[r*n];
                    const double ci = slae_wgt_[3*ind0 + r] * f[i];
                    for (int j = i; j < n; j++)
                        row[j] += ci * f[j]*d / den;
                }
            }
        }

        for (int ind = 0; ind < cfg.size(); ind++) {
            for (int i = 0; i < n; i++)
                for (int a = 0; a < 3; a++)
                    lin_vector[i] += slae_wgt_[3*ind + a] * p_mlmtpr->forces_cmpnts(cfg.nbhs[ind].my_ind, i, a) * cfg.force(cfg.nbhs[ind].my_ind, a)*d / den;

            for (int a = 0; a < 3; a++)
                lin_scalar += slae_wgt_[3*ind + a] * cfg.force(ind, a) * cfg.force(ind, a) *d / den;

            lin_eqn_count += 3 * ((weight > 0) ? 1 : ((weight < 0) ? -1 : 0));
        }
    }

    if ((wgt_eqtn_stress > 0) && (cfg.has_stresses())) {
        double ws[9];
        for (int a = 0; a < 3; a++)
            for (int b = 0; b < 3; b++)
                ws[3*a + b] = weight * wgt_stress(cfg, a, b);

        slae_rows_.resize(9*n);
        for (int ab = 0; ab < 9; ab++)
            for (int k = 0; k < n; k++)
                slae_rows_[ab*n + k] = p_mlmtpr->stress_cmpnts(k, ab/3, ab%3);

        for (int i = 0; i < n; i++) {
            double* row = &lin_matrix[i*n];
            for (int ab = 0; ab < 9; ab++) {
                const double* s = &slae_rows_[ab*n];
                const double ci = ws[ab] * s[i];
                for (int j = i; j < n; j++)
                    row[j] += ci * s[j];
            }
        }

        for (int i = 0; i < n; i++)
            for (int a = 0; a < 3; a++)
                for (int b = 0; b < 3; b++)
                    lin_vector[i] += ws[3*a + b] * p_mlmtpr->stress_cmpnts(i, a, b) * cfg.stresses[a][b];

        for (int a = 0; a < 3; a++)
            for (int b = 0; b < 3; b++)
                lin_scalar += ws[3*a + b] * cfg.stresses[a][b] * cfg.stresses[a][b];

        lin_eqn_count += 6 * ((weight > 0) ? 1 : ((weight < 0) ? -1 : 0));
    }
}

// Assembles the SLAE of the training set for the current coefficients: after it rank 0 holds the
// system summed over the cores (upper triangle, not regularized). Returns the set size over all cores.
int MTPR_trainer::BuildSLAE(vector<Configuration>& training_set)
{
    ClearSLAE();

    if (!(use_gpu && AddToSLAEGpu(training_set)))
        for (auto& cfg : training_set)
            AddToSLAE(cfg);

    int m = (int)training_set.size(); // train set size on the current core
    int K = m;                     		// train set size over all cores

#ifdef MLIP_MPI
    MPI_Allreduce(&m, &K, 1, MPI_INT, MPI_SUM, mpi.comm);
#endif

#ifdef MLIP_MPI
    double scalar = 0;

    int n = p_mlmtpr->alpha_count - 1 + p_mlmtpr->species_count;        // Matrix size

    if (mpi.rank == 0)
    {
        // TODO: get rid of new
        lin_matrix_mpi.resize(n*n);
        lin_vector_mpi.resize(n);
        std::fill(lin_matrix_mpi.begin(), lin_matrix_mpi.end(), 0);
        std::fill(lin_vector_mpi.begin(), lin_vector_mpi.end(), 0);
    }

    MPI_Reduce(&lin_matrix[0], &lin_matrix_mpi[0], n*n, MPI_DOUBLE, MPI_SUM, 0, mpi.comm);
    MPI_Reduce(&lin_vector[0], &lin_vector_mpi[0], n, MPI_DOUBLE, MPI_SUM, 0, mpi.comm);
    MPI_Reduce(&lin_scalar, &scalar, 1, MPI_DOUBLE, MPI_SUM, 0, mpi.comm);

    if (mpi.rank == 0) //we solve the SLAE in serial and then broadcast the results
    {
        memcpy(&lin_matrix[0], &lin_matrix_mpi[0], n*n * sizeof(double));
        memcpy(&lin_vector[0], &lin_vector_mpi[0], n * sizeof(double));
        lin_scalar = scalar;
    }
#endif
    return K;
}

// Solves the assembled SLAE (rank 0) and spreads the results to all cores
void MTPR_trainer::SolveAndSpreadSLAE(int K)
{
#ifdef MLIP_MPI
    if (mpi.rank == 0) //we solve the SLAE in serial and then broadcast the results
#endif
        SolveSLAE(K);
#ifdef MLIP_MPI                //spread the results to all cores
    MPI_Bcast(&p_mlmtpr->Coeff()[0], p_mlmtpr->CoeffCount(), MPI_DOUBLE, 0, mpi.comm);
    MPI_Bcast(&p_mlmtpr->reg_vector[0], (int)p_mlmtpr->reg_vector.size(), MPI_DOUBLE, 0, mpi.comm);
    MPI_Bcast(&reg_init, 1, MPI_C_BOOL, 0, mpi.comm);
#endif
}

void MTPR_trainer::LinOptimize(vector<Configuration>& training_set)
{
    p_mlmtpr->Orthogonalize();      //orthogonalize the radial functions

    int K = BuildSLAE(training_set);

    // keep the system and what it was assembled for (see LinOptimizeRescaled)
    slae_base_radial_.assign(p_mlmtpr->regression_coeffs.begin(), p_mlmtpr->regression_coeffs.begin() + p_mlmtpr->Rsize());
    slae_base_scaling_ = p_mlmtpr->scaling;
    slae_base_min_ = p_mlmtpr->p_RadialBasis->min_val;
    slae_base_max_ = p_mlmtpr->p_RadialBasis->max_val;
    slae_base_set_ = training_set.data();
    slae_base_set_size_ = training_set.size();
    slae_base_K_ = K;
    if (mpi.rank == 0) {
        slae_base_matrix_ = lin_matrix;
        slae_base_vector_ = lin_vector;
    }

    SolveAndSpreadSLAE(K);
}

// LinOptimize for a potential that differs from the one of the last LinOptimize only in `scaling`.
// `scaling` multiplies every radial function, so a basis function with k radial factors is
// multiplied by (scaling ratio)^k and the system is D*M*D, D*v of the kept one, D = diag(ratio^k):
// no pass over the training set. Returns false, having done nothing, if the kept system is not
// for these radial coefficients and this set; the caller then uses LinOptimize. Environment
// MLIP_RESCALE_DIAG: 0 always returns false; "check" also assembles the system and reports the
// largest deviation (rank 0, stderr).
bool MTPR_trainer::LinOptimizeRescaled(vector<Configuration>& training_set)
{
    const char* env = std::getenv("MLIP_RESCALE_DIAG");
    const std::string mode = (env != nullptr) ? env : "";
    if (mode == "0")
        return false;

    const int n = p_mlmtpr->alpha_count - 1 + p_mlmtpr->species_count;        // Matrix size

    if (slae_degree_.empty())
        slae_degree_ = p_mlmtpr->LinBasisDegrees();

    int ok = (int)slae_degree_.size() == n
        && slae_base_scaling_ != 0
        && slae_base_set_ == training_set.data() && slae_base_set_size_ == training_set.size()
        && slae_base_min_ == p_mlmtpr->p_RadialBasis->min_val
        && slae_base_max_ == p_mlmtpr->p_RadialBasis->max_val
        && (int)slae_base_radial_.size() == p_mlmtpr->Rsize()
        && std::equal(slae_base_radial_.begin(), slae_base_radial_.end(), p_mlmtpr->regression_coeffs.begin());
    if (mpi.rank == 0)
        ok = ok && (int)slae_base_matrix_.size() == n*n && (int)slae_base_vector_.size() == n;
#ifdef MLIP_MPI
    int ok_all = 0;
    MPI_Allreduce(&ok, &ok_all, 1, MPI_INT, MPI_LAND, mpi.comm);
    ok = ok_all;
#endif
    if (!ok)
        return false;

    if (mode == "check")
        BuildSLAE(training_set);

    if (mpi.rank == 0) {
        const double ratio = p_mlmtpr->scaling / slae_base_scaling_;
        std::vector<double> dg(n);
        for (int i = 0; i < n; i++)
            dg[i] = std::pow(ratio, slae_degree_[i]);

        if (mode == "check") {
            double dev_m = 0, max_m = 0, dev_v = 0, max_v = 0;
            for (int i = 0; i < n; i++) {
                for (int j = i; j < n; j++) {
                    dev_m = std::max(dev_m, fabs(lin_matrix[i*n + j] - dg[i] * slae_base_matrix_[i*n + j] * dg[j]));
                    max_m = std::max(max_m, fabs(lin_matrix[i*n + j]));
                }
                dev_v = std::max(dev_v, fabs(lin_vector[i] - dg[i] * slae_base_vector_[i]));
                max_v = std::max(max_v, fabs(lin_vector[i]));
            }
            fprintf(stderr, "MLIP_RESCALE_DIAG check: scaling ratio %.6f, matrix %.3e, vector %.3e (max deviation / max element)\n",
                    ratio, dev_m / max_m, dev_v / max_v);
        }

        lin_matrix.resize(n*n);
        lin_vector.resize(n);
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < n; j++)
                lin_matrix[i*n + j] = dg[i] * slae_base_matrix_[i*n + j] * dg[j];
            lin_vector[i] = dg[i] * slae_base_vector_[i];
        }
    }

    SolveAndSpreadSLAE(slae_base_K_);
    return true;
}

// AddToSLAE (weight 1) over the training set with the system assembled on the GPU (see
// gpu/mtpr_cuda_loss.h): the weights and targets of each configuration's rows, the scalar and the
// equation count are formed here as in AddToSLAE; the GPU process of each group adds the group's
// matrix and vector to its lin_matrix and lin_vector. Every rank of an MPI run must call it at the
// same time. Returns false where it does not apply; the caller then uses AddToSLAE.
bool MTPR_trainer::AddToSLAEGpu(std::vector<Configuration>& training_set)
{
#ifdef MLIP_CUDA
    if (gpu_loss_ == nullptr)
        gpu_loss_ = new MtprCudaLoss();
    gpu_loss_->SetPrecision(gpu_fp32_);     // no second setup when the precision of the loss differs; the system itself is FP64
    if (!gpu_loss_->Prepare(*p_mlmtpr, training_set, gpu_set_unchanged_) || !gpu_loss_->SlaeAvailable())
        return false;

    logstrm1.precision(8);          // as AddToSLAE does, which the log output relies on

    const double saved_scalar = lin_scalar;
    const auto saved_eqn_count = lin_eqn_count;
    const double weight = 1;
    std::vector<double> w, y;
    for (int q = 0; q < gpu_loss_->LocalCount(); q++) {
        Configuration& cfg = training_set[gpu_loss_->LocalIndex(q)];
        const int N = cfg.nbhs.size();
        int fn = norm_by_forces;
        double d = 0.1;
        double avef = 0;
        if (cfg.has_forces())
            for (int ind = 0; ind < N; ind++)
                avef += cfg.force(ind).NormSq() / N;
        const double den = d + fn*avef;

        // rows: energy, forces (atom-major), stresses
        w.assign(1 + 3*cfg.size() + 9, 0.0);
        y.assign(1 + 3*cfg.size() + 9, 0.0);
        if (cfg.has_energy()) {
            const double we = weight * wgt_energy(cfg);
            w[0] = we * d / den;
            y[0] = cfg.energy;
            lin_scalar += we * cfg.energy * cfg.energy *d / den;
            lin_eqn_count += (weight > 0) ? 1 : ((weight < 0) ? -1 : 0);
        }
        if ((wgt_eqtn_forces > 0) && (cfg.has_forces())) {
            for (int ind = 0; ind < N; ind++)
                for (int a = 0; a < 3; a++) {
                    const double wf = weight * wgt_forces(cfg, ind, a);
                    const int atom = cfg.nbhs[ind].my_ind;
                    w[1 + 3*atom + a] = wf * d / den;
                    y[1 + 3*atom + a] = cfg.force(atom, a);
                }
            for (int ind = 0; ind < cfg.size(); ind++) {
                for (int a = 0; a < 3; a++)
                    lin_scalar += weight * wgt_forces(cfg, ind, a) * cfg.force(ind, a) * cfg.force(ind, a) *d / den;
                lin_eqn_count += 3 * ((weight > 0) ? 1 : ((weight < 0) ? -1 : 0));
            }
        }
        if ((wgt_eqtn_stress > 0) && (cfg.has_stresses())) {
            for (int a = 0; a < 3; a++)
                for (int b = 0; b < 3; b++) {
                    const double ws = weight * wgt_stress(cfg, a, b);
                    w[1 + 3*cfg.size() + 3*a + b] = ws;
                    y[1 + 3*cfg.size() + 3*a + b] = cfg.stresses[a][b];
                }
            for (int a = 0; a < 3; a++)
                for (int b = 0; b < 3; b++)
                    lin_scalar += weight * wgt_stress(cfg, a, b) * cfg.stresses[a][b] * cfg.stresses[a][b];
            lin_eqn_count += 6 * ((weight > 0) ? 1 : ((weight < 0) ? -1 : 0));
        }
        gpu_loss_->SetSlaeRows(q, w.data(), y.data());
    }
    if (!gpu_loss_->Slae(lin_matrix, lin_vector)) {
        lin_scalar = saved_scalar;
        lin_eqn_count = saved_eqn_count;
        return false;
    }
    return true;
#else
    (void)training_set;
    return false;
#endif
}

void MTPR_trainer::AddSpecies(std::vector<Configuration>& training_set)
{
    MPI_Barrier(mpi.comm);

    //This means no coefficients were present in MTPR potential, and the atomic_numbers should be cleared
    if (!p_mlmtpr->inited)
    {
        p_mlmtpr->species_count=0;
        p_mlmtpr->atomic_numbers.clear();
        p_mlmtpr->regression_coeffs.resize(p_mlmtpr->alpha_count - 1);
    }

    //species detected in the training set
    vector<int> db_species;
    //Checking the atomic numbers present in the training set
    int ts_size_local=0;
    int ts_size_global=0;
    for (Configuration& cfg : training_set)
    {
        for (int j = 0; j < cfg.size(); j++)
            if (std::find(db_species.begin(), db_species.end(), cfg.type(j)) == db_species.end())
                db_species.push_back(cfg.type(j));
        if (cfg.size()>0)
            ts_size_local++;
    }
    MPI_Allreduce(&ts_size_local, &ts_size_global, 1, MPI_INT, MPI_SUM, mpi.comm);
    Message(to_string(ts_size_global) + " configurations found in the training set");

    double min_dist = 999;
    double min_magmom = 999;
    double max_magmom = -999;
    //getting the lowest min_dist for the training set
    for (int i = 0; i < training_set.size(); i++) {
        if (training_set[i].MinDist() < min_dist)
            min_dist = training_set[i].MinDist();
        if (training_set[i].has_magmom()) {
            if (training_set[i].MinMagMom() < min_magmom)
                min_magmom = training_set[i].MinMagMom();
            if (training_set[i].MaxMagMom() > max_magmom)
                max_magmom = training_set[i].MaxMagMom();
        }
    }

    double total_min_dist = min_dist;
    double total_min_magmom = min_magmom;
    double total_max_magmom = max_magmom;

    MPI_Barrier(mpi.comm);
    int maxlen = 0;
    int this_size = (int)db_species.size();
    MPI_Allreduce(&this_size, &maxlen, 1, MPI_INT, MPI_MAX, mpi.comm);                     //finding maximum lengths of db_species among the processes
    MPI_Allreduce(&min_dist, &total_min_dist, 1, MPI_DOUBLE, MPI_MIN, mpi.comm);           //finding minimum distance in configuration among the processes
    MPI_Allreduce(&min_magmom, &total_min_magmom, 1, MPI_DOUBLE, MPI_MIN, mpi.comm);           //finding minimum magnetic moment in configuration among the processes
    MPI_Allreduce(&max_magmom, &total_max_magmom, 1, MPI_DOUBLE, MPI_MAX, mpi.comm);           //finding maximal magnetic moment in configuration among the processes

    vector<int> sendbuf(maxlen);		//constructing a sending buffers of equal sizes for all processes
    std::fill(sendbuf.begin(), sendbuf.end(), -1);   //fill sendbuf with -1
    memcpy(&sendbuf[0], &db_species[0], db_species.size() * sizeof(int));  //fill some parts of the sendbuf with actual species detected for each process (for a part of the training set)  

    vector<int> total_species(mpi.size*maxlen);   //constructing the receiving buffer
    std::fill(total_species.begin(), total_species.end(), -1);
    MPI_Barrier(mpi.comm);

    MPI_Allgather(&sendbuf[0], maxlen, MPI_INT, &total_species[0], maxlen, MPI_INT, mpi.comm);    //fill the array with species from all processes

    sort(total_species.begin(), total_species.end());

    for (int i = 0; i < mpi.size*maxlen; i++)                                        //adding new species to the MTPR potential
        if (total_species[i] >= 0)
            if (std::find(p_mlmtpr->atomic_numbers.begin(), p_mlmtpr->atomic_numbers.end(), total_species[i]) == p_mlmtpr->atomic_numbers.end())
                p_mlmtpr->atomic_numbers.push_back(total_species[i]);

    int new_spec = (int)p_mlmtpr->atomic_numbers.size();  //new number of species (after adding new atomic types)
    int old_spec = p_mlmtpr->species_count;               //old number of species

    for (int i=0; i< new_spec; i++)
        if (std::find(total_species.begin(), total_species.end(), p_mlmtpr->atomic_numbers[i]) == total_species.end())
        {
            string errmsg = "Atomic number " + std::to_string(p_mlmtpr->atomic_numbers[i]) + " from the MTP is not present in the training set. You are doing something wrong!";
            ERROR(errmsg);
        }

    if (old_spec < new_spec) {
        if (mpi.rank == 0)
        {
            logstrm1 << "Following atomic numbers will be added to the MTP potential: "; 
            for (int i = old_spec; i < p_mlmtpr->atomic_numbers.size(); i++) {
                logstrm1 << p_mlmtpr->atomic_numbers[i];
                if (i != p_mlmtpr->atomic_numbers.size() - 1)
                    logstrm1 << ", ";
            }
            logstrm1 << "\n";
            MLP_LOG("fit", logstrm1.str()); 
            logstrm1.str("");
        }
        MLP_LOG("fit", logstrm1.str()); logstrm1.str("");
        int K = p_mlmtpr->radial_func_count;                        //number of radial functions in current potential
        int R = p_mlmtpr->p_RadialBasis->size;               //number of Chebyshev polynomials constituting one radial function  
        int M = p_mlmtpr->mbasis_size;

        //the code below does the rearrangement of the present coefficients in the memory and adding of the new ones
        vector<double> old_radial(old_spec*old_spec*K*R);
        if (old_radial.size() > 0)
            memcpy(&old_radial[0], &p_mlmtpr->regression_coeffs[0], old_spec*old_spec*K*R * sizeof(double));

        // rearrange and extend the linear coefficients
        int nlin_old = p_mlmtpr->LinSize();
        p_mlmtpr->regression_coeffs.resize(p_mlmtpr->Rsize() + nlin_old + new_spec - old_spec);

        for (int i = nlin_old + new_spec - old_spec - 1; i >= new_spec; i--)
            p_mlmtpr->linear_coeffs(i) = p_mlmtpr->linear_coeffs(i - new_spec + old_spec);

        for (int i = old_spec - 1; i >= 0; i--)
            p_mlmtpr->linear_coeffs(i) = p_mlmtpr->linear_coeffs(i);

        for (int i = 0; i < new_spec - old_spec; i++)
            p_mlmtpr->linear_coeffs(i + old_spec) = 0;

        // rearrange and extend the radial coefficients
        p_mlmtpr->species_count = new_spec;
        p_mlmtpr->regression_coeffs.resize(new_spec*new_spec*K*R*M*M + nlin_old + new_spec - old_spec);

        int pair = 0;
        int old_pair = 0;
        for (int p1 = 0; p1 < new_spec; p1++) {
            for (int p2 = 0; p2 < new_spec; p2++) {
                if ((p1 < old_spec) && (p2 < old_spec)) {
                    for (int i = 0; i < K*R*M*M; i++)
                        p_mlmtpr->regression_coeffs[pair*K*R*M*M + i] = old_radial[old_pair*K*R*M*M + i];
                    old_pair++;
                }
                else {
                    //setting the new coefficients to default values (in case of random initial guess they will be overwritten)
                    for (int i = 0; i < K; i++) {
                        for (int j = 0; j < R; j++)
                            for (int alpha = 0; alpha < M; alpha++)
                                for (int beta = 0; beta < M; beta++)
                                    p_mlmtpr->regression_coeffs[pair*K*R*M*M + (i * R + j)*M*M + alpha * M + beta] = 1e-6;

                        for (int alpha = 0; alpha < M; alpha++)
                            for (int beta = 0; beta < M; beta++)
                                p_mlmtpr->regression_coeffs[pair*K*R*M*M + (i * R + min(i, R))*M*M + alpha * M + beta] = 1e-3*(pair + 1);
                    }
                }
                pair++;
            }
        }
        p_mlmtpr->MemAlloc();     //resize EFS components and basis functions
    }

    p_mlmtpr->reg_vector.resize(p_mlmtpr->alpha_scalar_moments + p_mlmtpr->species_count); //resize the regularization vector

    if (!no_mindist_update) {
        if (mpi.rank == 0)
        {
            logstrm1 << "Minimal interatomic distance in the training set is " << total_min_dist << ". MTP's mindist will be updated\n";
            MLP_LOG("fit", logstrm1.str());
            logstrm1.str("");
        }
        p_mlmtpr->p_RadialBasis->min_val = 0.99 * total_min_dist;
    }
    if (auto_minmax_magmom && p_mlmtpr->p_MagneticBasis != nullptr) {
        if (total_min_magmom < p_mlmtpr->p_MagneticBasis->min_val) {
            if (mpi.rank == 0)
            {
                logstrm1 << "Found configuration with min_magmom=" << total_min_magmom << ", MTP's min_magmom will be decreased\n";
                MLP_LOG("fit", logstrm1.str());
            }
            p_mlmtpr->p_MagneticBasis->min_val = total_min_magmom;
        }
        if (total_max_magmom > p_mlmtpr->p_MagneticBasis->max_val) {
            if (mpi.rank == 0)
            {
                logstrm1 << "Found configuration with max_magmom=" << total_max_magmom << ", MTP's max_magmom will be increased\n";
                MLP_LOG("fit", logstrm1.str());
            }
            p_mlmtpr->p_MagneticBasis->max_val = total_max_magmom;
        }
    }


}

void MTPR_trainer::NonLinOptimize(std::vector<Configuration>& training_set, int max_iter) //with Shapeev bfgs
{
    //AddSpecies(training_set);   //add new species to MTPR potential if they are present in the training set

#ifdef MLIP_MPI
    MPI_Barrier(mpi.comm);
    if (mpi.rank == 0) {
        logstrm1 << "MTPR training started on " << mpi.size << " core(s)" << endl;
        //      if (GetLogStream()!=nullptr) GetLogStream()->precision(15);
        MLP_LOG("fit", logstrm1.str()); logstrm1.str("");
    }
#else
    logstrm1 << "MTPR serial(?!?) training started" << endl;
    //      if (GetLogStream()!=nullptr) GetLogStream()->precision(15);
    MLP_LOG("fit", logstrm1.str()); logstrm1.str("");
#endif

    int n = p_mlmtpr->CoeffCount();
    double *x = p_mlmtpr->Coeff();

    int m = (int)training_set.size(); // train set size on the current core
    int K = m;                     // train set size over all cores

#ifdef MLIP_MPI                                                
    MPI_Allreduce(&m, &K, 1, MPI_INT, MPI_SUM, mpi.comm);
#endif

    bfgs.Set_x(x, n);
    bfgs_g.resize(n);

    for (int i = 0; i < n; i++)        // setting the initial hessian equal to identity matrix 
        for (int j = 0; j < n; j++)
            if (i == j)
                bfgs.inv_hess(i, j) = 1;
            else
                bfgs.inv_hess(i, j) = 0;

    int num_step = 0;

    double linf = 9e99;         //loss function value 100 iterations before. Used for stopping
    double loss_prev = 9e99;
    int max_line_search = 999;    //maximum number of iterations in linesearch. Finish when exceeded
    int curr_line_search = 0;     //current iteration of linesearch
    bool converge = false;
    double max_shift = 0.1*random_perturb;       //maximal change in coefficients, for simulated annealing only
    double cooling_rate = 0.2;					//how fast does the random displacement goes down, for simulated annealing only
    bool linesearch = false;					//is current iteration an iteration of linesearch

    std::random_device random_device;                   //random stuff, for simulated annealing only
    std::default_random_engine eng(random_device());
    std::uniform_real_distribution<double> distr(-1, 1);

    int iter = 0;

    // MLIP_TRAIN_TIMING=1: where the time of this loop went (rank 0, stderr, at the end)
    const char* timing_env = std::getenv("MLIP_TRAIN_TIMING");
    const bool timing = timing_env != nullptr && std::atoi(timing_env) != 0;
    auto wall = []() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    double t_lin = 0, t_save = 0, t_eval = 0, t_reduce = 0, t_bfgs = 0;
    int n_eval = 0;
    const double t_loop = wall();

    gpu_set_unchanged_ = false;     // the first evaluation checks the set; nothing changes it inside the loop

    // gpu_precision=fp32. Experiments: MLIP_GPU_TRAIN_FP64_FROM=<n>, FP64 from BFGS iteration n on;
    // MLIP_GPU_TRAIN_PREC_CHECK=<m>, at every m-th iteration the loss and its gradient are also
    // evaluated in the other precision at the same point and the differences logged (the GPU is set
    // up twice for it)
    gpu_fp32_ = use_gpu && gpu_precision == "fp32";
    const char* fp64_from_env = std::getenv("MLIP_GPU_TRAIN_FP64_FROM");
    const int fp64_from = fp64_from_env != nullptr ? std::atoi(fp64_from_env) : -1;
    const char* prec_check_env = std::getenv("MLIP_GPU_TRAIN_PREC_CHECK");
    const int prec_check = use_gpu && prec_check_env != nullptr ? std::atoi(prec_check_env) : 0;
    std::vector<double> other_g(n);

    // After accepting a line search, Set_x starts the next step from the point
    // we just evaluated. loss_ and loss_grad_ still contain its *normalized*
    // local contribution. Retain the usual MPI reductions and BFGS updates.
    // The alternate precision diagnostic overwrites both, so opt out then.
    const char* fast_env = std::getenv("MLIP_GPU_TRAIN_FAST");
    // Unset means ordered. See MLIP_GPU_TRAIN_FAST in gpu/mtpr_cuda_train.cu.
    const bool fast = !fast_env || std::strcmp(fast_env, "1") == 0 || std::strcmp(fast_env, "ordered") == 0;
    const char* reuse_env = std::getenv("MLIP_GPU_TRAIN_REUSE");
    int reuse = use_gpu && (reuse_env ? std::atoi(reuse_env) == 1 : fast) && prec_check <= 0;
#ifdef MLIP_MPI
    // Evaluation itself is collective. Honour a veto by any rank.
    if (use_gpu)
        MPI_Allreduce(MPI_IN_PLACE, &reuse, 1, MPI_INT, MPI_MIN, mpi.comm);
#endif
    std::vector<double> previous_x(reuse ? n : 0);
    int reused = 0;
    // Training changes the coefficients but never the graph. Serialize its
    // index lists once per loop, leaving custom Save overrides untouched.
    const bool cache_indices = use_gpu && fast && typeid(*p_mlmtpr) == typeid(MLMTPR);
    std::string indices;

    while (!converge)
    {
        int same_objective = reuse && gpu_set_unchanged_ && !linesearch;
        if (gpu_fp32_ && fp64_from >= 0 && num_step >= fp64_from) {
            gpu_fp32_ = false;
            same_objective = false;
            if (mpi.rank == 0) {
                logstrm1 << "GPU training: FP64 from BFGS iteration " << num_step << " on" << endl;
                MLP_LOG("fit", logstrm1.str()); logstrm1.str("");
            }
        }

        //iter++;
        //cout << iter << endl; 
        if (!linesearch)
        {
            curr_line_search = 0;
            for (int i = 0; i < n - p_mlmtpr->LinSize(); i++)       //perturb the coefficients, for simulated annealing only
                x[i] += distr(eng)*max_shift;

#ifdef MLIP_MPI
            if (mpi.rank == 0)
                bfgs.Set_x(x, n);

            MPI_Bcast(&x[0], n, MPI_DOUBLE, 0, mpi.comm);
#else
            bfgs.Set_x(x, n);
#endif
            if ((num_step == 25)||(num_step == 70)||(num_step == 100)||(num_step == 150)||(num_step == 250)||(num_step == 400))
            {
                const double t0 = wall();
                LinOptimize(training_set);    //finding the linear coefficients
                same_objective = false;
                t_lin += wall() - t0;
#ifdef MLIP_MPI
                if (mpi.rank == 0)
#endif
                    bfgs.Set_x(x, n);

                if (reg_init)  //if the regularization changes (reg_init flag) the hessian is flushed
                {
                    for (int i = 0; i < n; i++)
                        for (int j = 0; j < n; j++)
                            if (i == j)
                                bfgs.inv_hess(i, j) = 1;
                            else
                                bfgs.inv_hess(i, j) = 0;

                    reg_init=false;
                }
            }
#ifdef MLIP_MPI
            if (mpi.rank == 0)
#endif
            {
                const double t0 = wall();
                if (!mlip_fitted_fnm.empty()) {
                    if (cache_indices)
                        p_mlmtpr->SaveCheckpoint(mlip_fitted_fnm, &indices);
                    else
                        p_mlmtpr->Save(mlip_fitted_fnm);
                }
                t_save += wall() - t0;
            }
        }

        for (int i = 0; i < n; i++)
            x[i] = bfgs.x(i);

#ifdef MLIP_MPI
        MPI_Bcast(&x[0], n, MPI_DOUBLE, 0, mpi.comm);
#endif
        const double t_eval0 = wall();
        // Compare only after the broadcast. Never use a tolerance here.
        if (same_objective && std::memcmp(x, previous_x.data(), n * sizeof(double)) != 0)
            same_objective = false;
#ifdef MLIP_MPI
        if (reuse && !linesearch)
            MPI_Allreduce(MPI_IN_PLACE, &same_objective, 1, MPI_INT, MPI_MIN, mpi.comm);
#endif
        if (same_objective) {
            reused++;
        } else {
            if (reuse) std::copy(x, x + n, previous_x.begin());
            CalcObjectiveFunctionGrad(training_set);
            gpu_set_unchanged_ = true;
            n_eval++;
            loss_ /= K;
            for (int i = 0; i < n; i++)
                loss_grad_[i] /= K;
        }
        t_eval += wall() - t_eval0;

        const double t_reduce0 = wall();
#ifdef MLIP_MPI
        MPI_Barrier(mpi.comm);
        MPI_Reduce(&loss_, &bfgs_f, 1, MPI_DOUBLE, MPI_SUM, 0, mpi.comm);
        MPI_Reduce(&loss_grad_[0], &bfgs_g[0], n, MPI_DOUBLE, MPI_SUM, 0, mpi.comm);
#else
        bfgs_f = loss_;
        memcpy(&bfgs_g[0], &loss_grad_[0], p_mlmtpr->CoeffCount() * sizeof(double));
#endif
        if (prec_check > 0 && !linesearch && num_step % prec_check == 0) {
            const bool fp32 = gpu_fp32_;
            gpu_fp32_ = !fp32;
            CalcObjectiveFunctionGrad(training_set);
            gpu_fp32_ = fp32;
            loss_ /= K;
            for (int i = 0; i < n; i++)
                loss_grad_[i] /= K;
            double other_f = loss_;
#ifdef MLIP_MPI
            MPI_Reduce(&loss_, &other_f, 1, MPI_DOUBLE, MPI_SUM, 0, mpi.comm);
            MPI_Reduce(&loss_grad_[0], &other_g[0], n, MPI_DOUBLE, MPI_SUM, 0, mpi.comm);
#else
            other_g = loss_grad_;
#endif
            if (mpi.rank == 0) {
                // 64: the FP64 values, whichever evaluation they came from
                const double f64 = fp32 ? other_f : bfgs_f, f32 = fp32 ? bfgs_f : other_f;
                double g64 = 0, gd = 0;
                for (int i = 0; i < n; i++) {
                    const double a = fp32 ? other_g[i] : bfgs_g[i];
                    g64 += a * a;
                    gd += (bfgs_g[i] - other_g[i]) * (bfgs_g[i] - other_g[i]);
                }
                char line[256];
                snprintf(line, sizeof(line), "precision check at BFGS iteration %d: f64 = %.12g, (f32 - f64) / f64 = %.3e, "
                         "|g64| = %.4e, |g32 - g64| / |g64| = %.3e", num_step, f64, (f32 - f64) / f64, sqrt(g64), sqrt(gd / g64));
                logstrm1 << line << endl;
                MLP_LOG("fit", logstrm1.str()); logstrm1.str("");
            }
        }
        const double t_bfgs0 = wall();
        t_reduce += t_bfgs0 - t_reduce0;

#ifdef MLIP_MPI
        if (mpi.rank == 0)
#endif
        {
            if (!converge) {

                if (!bfgs.Iterate(bfgs_f, bfgs_g))		//if loss in increasing, BFGS is stopped
                    converge = true;

                while (abs(bfgs.x(0) - x[0]) > 0.5)        //prevents too large steps
                    bfgs.ReduceStep(0.25);
            }
        }
        t_bfgs += wall() - t_bfgs0;

        linesearch = bfgs.is_in_linesearch();
        if (linesearch)
            curr_line_search++;
        else
        {
#ifdef MLIP_MPI
            if (mpi.rank == 0)
#endif
            {
                if (loss_prev < bfgs_f)     //"cooling"=decreasing the max. perturbation of coefficients, for simulated annealing only
                {
                    max_shift *= (1 - cooling_rate);
                    logstrm1 << "*" << endl;
                    MLP_LOG("fit", logstrm1.str()); logstrm1.str("");
                }

                if (abs(loss_prev - bfgs_f) < 1e-16)     //hardcoded stopping criterion. Should NOT be removed 
                {
                    converge = true;
                    logstrm1 << "BFGS ended due to small decr. for 1 iteration" << endl;
                    MLP_LOG("fit", logstrm1.str()); logstrm1.str("");
                }

                loss_prev = bfgs_f;
                logstrm1 << "BFGS iter " << num_step << ": f=" << bfgs_f << endl;
                MLP_LOG("fit", logstrm1.str()); logstrm1.str("");

                //logstrm1 << num_step << " " << bfgs_f << endl;
                num_step++;

                if (num_step % 50 == 0 && num_step > 100)
                {
                    if ((linf - bfgs_f) / bfgs_f < bfgs_conv_tol)   //checking the relative decrease of the loss function in 100 iterations
                    {
                        converge = true;
                        logstrm1 << "BFGS ended due to small decr. in 50 iterations" << endl;
                        MLP_LOG("fit", logstrm1.str()); logstrm1.str("");
                    }
                    linf = bfgs_f;
                }

                if (num_step >= max_iter)
                {
                    converge = true;
                    logstrm1 << "step limit reached" << endl;
                    MLP_LOG("fit", logstrm1.str()); logstrm1.str("");
                }
            }
        }
        if (curr_line_search > max_line_search)
        {
#ifdef MLIP_MPI
            if (mpi.rank == 0)
#endif
            {
                logstrm1 << "BFGS has exceeded the linesearch limit. Cannot converge further" << endl;
                MLP_LOG("fit", logstrm1.str()); logstrm1.str("");
            }
            converge=true;
        }

#ifdef MLIP_MPI
        MPI_Barrier(mpi.comm);
        MPI_Bcast(&converge, 1, MPI_C_BOOL, 0, mpi.comm);
        MPI_Bcast(&linesearch, 1, MPI_C_BOOL, 0, mpi.comm);
        MPI_Bcast(&num_step, 1, MPI_INT, 0, mpi.comm);
#endif
    }
    gpu_set_unchanged_ = false;
    if (timing && mpi.rank == 0) {
        const double t_all = wall() - t_loop;
        fprintf(stderr, "BFGS loop timing: %.2f s, %d iterations, %d evaluations: loss and gradient %.2f s, "
                "reduction %.2f s, BFGS update %.2f s, saving the potential %.2f s, least squares %.2f s, other %.2f s\n",
                t_all, num_step, n_eval, t_eval, t_reduce, t_bfgs, t_save, t_lin,
                t_all - t_eval - t_reduce - t_bfgs - t_save - t_lin);
        if (reuse)
            fprintf(stderr, "BFGS reused %d of %d loss and gradient requests\n", reused, n_eval + reused);
    }
    //the potential was initialized
    p_mlmtpr->inited = true;
    //this updates the regularization vector for the next training or rescaling
    reg_init = true;
#ifdef MLIP_MPI
    if (mpi.rank == 0)
#endif
    {
        logstrm1 << "MTPR training ended" << endl;
        MLP_LOG("fit", logstrm1.str()); logstrm1.str("");
    }
}
void MTPR_trainer::Rescale(std::vector<Configuration>& training_set)
{
    // One Orthogonalize() does not make the radial functions orthonormal (after BFGS a few calls
    // are needed). Each trial below used to repeat it through LinOptimize, so the trials and the
    // final system were formed with the converged functions; LinOptimizeRescaled keeps the radial
    // coefficients, so they are converged here.
    {
        const char* env = std::getenv("MLIP_RESCALE_DIAG");
        if (env == nullptr || std::string(env) != "0") {
            const int rsize = p_mlmtpr->Rsize();
            std::vector<double> prev(rsize);
            for (int it = 0; it < 20; it++) {
                std::copy(p_mlmtpr->regression_coeffs.begin(), p_mlmtpr->regression_coeffs.begin() + rsize, prev.begin());
                p_mlmtpr->Orthogonalize();
                double change = 0, largest = 0;
                for (int i = 0; i < rsize; i++) {
                    change = std::max(change, fabs(p_mlmtpr->regression_coeffs[i] - prev[i]));
                    largest = std::max(largest, fabs(prev[i]));
                }
                if (change <= 1e-15 * largest) {
                    // converged before this call: keep those coefficients, so that a system kept for them stays usable
                    std::copy(prev.begin(), prev.end(), p_mlmtpr->regression_coeffs.begin());
                    break;
                }
            }
        }
    }

    double min_scaling = p_mlmtpr->scaling;       //
    double max_scaling = p_mlmtpr->scaling;       //
    int ind;
    do {
        double condition_number[5];
        double scaling = p_mlmtpr->scaling;
        double scalings[5] ={ scaling / 1.2,scaling / 1.1, scaling, scaling * 1.1, scaling*1.2 }; //checking 5 different scaling numbers
        vector<double> coeffs;
        coeffs.resize(p_mlmtpr->LinSize());
#ifdef MLIP_MPI
        if (mpi.rank == 0)
#endif
        {
            logstrm1 << "Rescaling...\n";
            MLP_LOG("fit", logstrm1.str()); logstrm1.str("");
        }
        for (int j = 0; j < 5; j++) {
#ifdef MLIP_MPI
            if (mpi.rank == 0)
#endif
            {
                logstrm1 <<"   scaling = " << scalings[j] << ", condition number = ";
                MLP_LOG("fit", logstrm1.str()); logstrm1.str("");
            }
            p_mlmtpr->scaling = scalings[j];
            if (!LinOptimizeRescaled(training_set))
                LinOptimize(training_set);
            double rms = 0;

            for (int i = 0; i < p_mlmtpr->LinSize(); i++) {
                coeffs[i] = std::abs(p_mlmtpr->linear_coeffs(i));
                rms += coeffs[i] * coeffs[i];
            }
            rms = sqrt(rms);
            std::sort(coeffs.begin(), coeffs.end());
            double median = coeffs[coeffs.size() / 2];
            condition_number[j] = rms / median;
#ifdef MLIP_MPI
            if (mpi.rank == 0)
#endif
            {
                logstrm1 << rms / median << "\n"; MLP_LOG("fit", logstrm1.str()); logstrm1.str("");
            }
        }

        // finds minimal condition number
        ind = 2;
        for (int j = 0; j < 5; j++)
            if (condition_number[j] < condition_number[ind]) ind = j;

        p_mlmtpr->scaling = scalings[ind];
#ifdef MLIP_MPI
        if (mpi.rank == 0)
#endif
        {
            logstrm1 << "Rescaling to " << p_mlmtpr->scaling << "... "; MLP_LOG("fit", logstrm1.str()); logstrm1.str("");
        }
        if (!LinOptimizeRescaled(training_set))
            LinOptimize(training_set);
#ifdef MLIP_MPI
        if (mpi.rank == 0)
#endif 
        {
            logstrm1 << "done" << std::endl; MLP_LOG("fit", logstrm1.str()); logstrm1.str("");
        }
        // TODO: comment this part. I do not fully understand the logic of this criterion
        if ((min_scaling < p_mlmtpr->scaling) && (p_mlmtpr->scaling < max_scaling))
            ind = 2;
        else {
            min_scaling = std::min(min_scaling, p_mlmtpr->scaling);
            max_scaling = std::max(max_scaling, p_mlmtpr->scaling);
        }
    } while (ind != 2);
}

void MTPR_trainer::Train(std::vector<Configuration>& training_set)
{
#ifdef MLIP_MPI
    MPI_Barrier(mpi.comm);
#endif

    ClearSLAE();
    bfgs_g.resize(p_mlmtpr->CoeffCount()); //resize the gradient of BFGS

    Configuration cfg;

    //extend the coefficients of the potential to handle the new species from the database
    AddSpecies(training_set);

    //random initialization of radial coefficients
    if (init_random && !p_mlmtpr->inited) {
#ifdef MLIP_MPI
        if (mpi.rank == 0)
#endif
        {
            std::random_device rand_device;
            std::default_random_engine generator(rand_device());
            std::uniform_real_distribution<> uniform(-1.0, 1.0);

            logstrm1 << "Random initialization of radial coefficients" << std::endl;  MLP_LOG("fit", logstrm1.str()); logstrm1.str("");
            int r_size = p_mlmtpr->p_RadialBasis->size;
            int m_size = p_mlmtpr->mbasis_size;
            for (int k = 0; k < p_mlmtpr->species_count*p_mlmtpr->species_count; k++) {
                for (int i = 0; i < p_mlmtpr->radial_func_count; i++) {
                    for (int j = 0; j < r_size; j++) {
                        for (int alpha = 0; alpha < m_size; alpha++) {
                            for (int beta = 0; beta < m_size; beta++) {
                                p_mlmtpr->regression_coeffs[k*p_mlmtpr->radial_func_count*r_size*m_size*m_size +
                                    (i*r_size + j)*m_size*m_size + alpha * m_size + beta] = 5e-7*uniform(generator);
                            }
                        }
                    }

                    for (int alpha = 0; alpha < m_size; alpha++) {
                        for (int beta = 0; beta < m_size; beta++) {
                            p_mlmtpr->regression_coeffs[k*p_mlmtpr->radial_func_count*r_size*m_size*m_size +
                                (i*r_size + min(i, r_size - 1))*m_size*m_size + alpha * m_size + beta] = 1e-7*(1 + uniform(generator));
                        }
                    }
                }
            }
        }

#ifdef MLIP_MPI
        MPI_Bcast(&p_mlmtpr->Coeff()[0], p_mlmtpr->CoeffCount(), MPI_DOUBLE, 0, mpi.comm);
#endif
    }

    if (!p_mlmtpr->inited && maxits > 0 && !skip_preinit) { //pre-training for initial rescaling
        LinOptimize(training_set);
        Rescale(training_set);

#ifdef MLIP_MPI
        if (mpi.rank == 0)
#endif
            logstrm1 << "Pre-training started" << std::endl;

        MLP_LOG("fit", logstrm1.str()); logstrm1.str("");

        NonLinOptimize(training_set, 75);  //75 iterations for pre-training

        Rescale(training_set);

#ifdef MLIP_MPI
        if (mpi.rank == 0)
#endif
            logstrm1 << "Pre-training ended" << std::endl;
        MLP_LOG("fit", logstrm1.str()); logstrm1.str("");
    }

    if (maxits > 0) {
#ifdef MLIP_MPI
        if (mpi.rank == 0)
#endif 
        {
            logstrm1 << "Iteration limit is " << maxits << std::endl; MLP_LOG("fit", logstrm1.str()); logstrm1.str("");
            logstrm1 << "Convergence tolerance is " << bfgs_conv_tol << std::endl; MLP_LOG("fit", logstrm1.str()); logstrm1.str("");
            if ((wgt_eqtn_energy != 0) || (wgt_eqtn_forces != 0) || (wgt_eqtn_stress != 0)) {
                logstrm1 << "Energy weight: " << wgt_eqtn_energy << std::endl; MLP_LOG("fit", logstrm1.str()); logstrm1.str("");
                logstrm1 << "Force weight: " << wgt_eqtn_forces << std::endl; MLP_LOG("fit", logstrm1.str()); logstrm1.str("");
                logstrm1 << "Stress weight: " << wgt_eqtn_stress << std::endl; MLP_LOG("fit", logstrm1.str()); logstrm1.str("");
            }
        }

        NonLinOptimize(training_set, maxits);
        LinOptimize(training_set);
        Rescale(training_set);

        if (mpi.rank == 0)
            if (mlip_fitted_fnm!="")
                p_mlmtpr->Save(mlip_fitted_fnm);
    }

    MPI_Barrier(mpi.comm);
}
