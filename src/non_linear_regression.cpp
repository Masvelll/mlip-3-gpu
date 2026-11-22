/*   This software is called MLIP for Machine Learning Interatomic Potentials.
 *   MLIP can only be used for non-commercial research and cannot be re-distributed.
 *   The use of MLIP must be acknowledged by citing approriate references.
 *   See the LICENSE file for details.
 */


#include "non_linear_regression.h"
#include <random>
#include <ctime>
#include <sstream>
#include "common/bfgs.h"
#ifdef MLIP_CUDA
#include "mtpr.h"
#include "gpu/mtpr_cuda_loss.h"
#endif


using namespace std;


void NonLinearRegression::AddLoss(Configuration & orig)
{
    if (orig.nbh_cutoff != p_mlip->CutOff())
        orig.InitNbhs(p_mlip->CutOff());

    if (orig.nbhs.size() == 0)
        return;

    Configuration cfg = orig;
    p_mlip->CalcEFS(cfg);

    int fn = norm_by_forces;
    double d = 0.1;
    double avef = 0;

    if (orig.has_forces())
        for (Neighborhood& nbh : orig.nbhs)
            avef += orig.force(nbh.my_ind).NormSq() / orig.size();

    if (wgt_eqtn_forces!=0 && orig.has_forces())
        for (Neighborhood& nbh : orig.nbhs)
        {
            int ind = nbh.my_ind;
            for (int a=0; a<3; a++)
                loss_ += wgt_forces(cfg, ind, a) * pow(orig.force(ind, a) - cfg.force(ind, a), 2) *
                         d/(d + fn*avef);
        }

    if (wgt_eqtn_stress!=0 && orig.has_stresses())
        for (int a=0; a<3; a++)
            for (int b=0; b<3; b++)
                loss_ += wgt_stress(orig, a, b) * pow(orig.stresses[a][b] - cfg.stresses[a][b], 2);

    p_mlip->AddPenaltyGrad(wgt_eqtn_constr, loss_);

    // it is important to add energy latest - less round-off errors this way
    if (wgt_eqtn_energy!=0 && orig.has_energy())
        loss_ += wgt_energy(orig) * (orig.energy-cfg.energy)*(orig.energy-cfg.energy)
                 * d / (d + fn*avef);
}

void NonLinearRegression::AddLossGrad(Configuration & orig)
{
    if (orig.nbh_cutoff != p_mlip->CutOff())
        orig.InitNbhs(p_mlip->CutOff());

    if (orig.nbhs.size() == 0)
        return;

    loss_grad_.resize(p_mlip->CoeffCount());

    Configuration cfg = orig;
    p_mlip->CalcEFSForGrad(cfg);

    const double dLdE = AddLossDers(orig, cfg);

    // Now we compute gradients, this adds to loss_grad_
    p_mlip->AccumulateEFSCombinationGrad(cfg, dLdE, dLdF, dLdS, loss_grad_);
}

// Adds to loss_ the loss of cfg (energy, forces and stresses computed by the MLIP) against orig and
// returns its derivative w.r.t. the energy, the derivatives w.r.t. forces and stresses go to dLdF
// and dLdS; then adds the penalty to loss_ and its gradient to loss_grad_.
double NonLinearRegression::AddLossDers(Configuration& orig, Configuration& cfg)
{
    // the derivatives of loss_ wrt energy, forces and stresses
    double dLdE;
    dLdF.resize(cfg.size());

    int fn = norm_by_forces;
    double d = 0.1;
    double avef = 0;

    if (orig.has_forces())
        for (int ind = 0; ind < orig.size(); ind++)
            avef += orig.force(ind).NormSq() / orig.size();

    // it is important to add the energy latest - less round-off errors this way
    if (wgt_eqtn_forces != 0 && orig.has_forces())
        for (Neighborhood& nbh : orig.nbhs)
        {
            int ind = nbh.my_ind;
            for (int a=0; a<3; a++)
            {
                double wgt = wgt_forces(cfg, ind, a);
                loss_ += wgt * pow(cfg.force(ind, a) - orig.force(ind, a), 2) * d / (d + fn*avef);
                dLdF[ind][a] = 2.0 * wgt * (cfg.force(ind, a) - orig.force(ind, a)) * 
                               d / (d + fn*avef);
            }
        }
    else
        FillWithZero(dLdF);

    if (wgt_eqtn_stress!=0 && orig.has_stresses())
        for (int a=0; a<3; a++)
            for (int b=0; b<3; b++)
            {
                double wgt = wgt_stress(cfg, a, b);
                loss_ += wgt * pow(cfg.stresses[a][b] - orig.stresses[a][b], 2);
                dLdS = -2.0 * wgt * (cfg.stresses - orig.stresses);
            }
    else
        dLdS *= 0.0;

    if (wgt_eqtn_energy!=0 && orig.has_energy())
    {
        double wgt = wgt_energy(cfg);
        loss_ += wgt * (cfg.energy - orig.energy)*(cfg.energy - orig.energy) * d / (d + fn*avef);
        dLdE = 2.0 * wgt * (cfg.energy - orig.energy) * d / (d + fn*avef);
    }
    else
        dLdE = 0.0;

    p_mlip->AddPenaltyGrad(wgt_eqtn_constr, loss_, &loss_grad_);

    return dLdE;
}


// Calculates objective function summed over train_set
double NonLinearRegression::ObjectiveFunction(vector<Configuration>& training_set)
{
    loss_ = 0.0;
    for (Configuration& cfg : training_set)
        AddLoss(cfg);
    return loss_;
}

NonLinearRegression::~NonLinearRegression()
{
#ifdef MLIP_CUDA
    delete gpu_loss_;
#endif
}

// Calculates objective function summed over train_set with their gradients
void NonLinearRegression::CalcObjectiveFunctionGrad(vector<Configuration>& training_set)
{
    loss_ = 0.0;
    loss_grad_.resize(p_mlip->CoeffCount());
    FillWithZero(loss_grad_);

    if (use_gpu && CalcObjectiveFunctionGradGpu(training_set))
        return;

    for (Configuration& cfg : training_set) 
        AddLossGrad(cfg);
}

// The same on the GPU: the GPU computes energies, forces and stresses of all configurations and the
// gradient of the loss; the loss and its derivatives w.r.t. them are formed here, as in AddLossGrad.
// One process per GPU does the GPU work for its group of ranks on the node (MtprCudaLoss). Every rank
// of an MPI run must call it at the same time. Returns false where it does not apply; the caller then
// evaluates this rank's configurations on the CPU.
bool NonLinearRegression::CalcObjectiveFunctionGradGpu(vector<Configuration>& training_set)
{
#ifdef MLIP_CUDA
    MLMTPR* mtp = dynamic_cast<MLMTPR*>(p_mlip);
    if (mtp == nullptr) {
        if (!gpu_warned_)
            Warning("GPU training supports MTP only; training on the CPU");
        gpu_warned_ = true;
        return false;
    }
    if (gpu_loss_ == nullptr)
        gpu_loss_ = new MtprCudaLoss();
    gpu_loss_->SetPrecision(gpu_fp32_);
    if (!gpu_loss_->Prepare(*mtp, training_set, gpu_set_unchanged_))
        return false;

    if (!gpu_loss_->Forward()) return false;
    const double saved_loss = loss_;
    const std::vector<double> saved_grad = loss_grad_;
    for (int i = 0; i < gpu_loss_->LocalCount(); i++) {
        Configuration& cfg = gpu_loss_->Computed(i);
        const double dLdE = AddLossDers(training_set[gpu_loss_->LocalIndex(i)], cfg);
        gpu_loss_->SetDers(i, dLdE, dLdF, dLdS);
    }
    if (!gpu_loss_->Gradient(loss_grad_)) {
        loss_ = saved_loss;
        loss_grad_ = saved_grad;
        return false;
    }
    return true;
#else
    if (!gpu_warned_)
        Warning("GPU training requested, but this build has no GPU support (./configure --gpu); training on the CPU");
    gpu_warned_ = true;
    return false;
#endif
}

#ifdef MLIP_MPI
void NonLinearRegression::Train(std::vector<Configuration>& train_set)
{
    if (mpi.rank == 0)
    {
        std::stringstream logstrm1;
        logstrm1    << "\tTrainer(default): Training over "
            << train_set.size() << " configurations" << endl;
        MLP_LOG("dev",logstrm1.str());
    }

    int size = p_mlip->CoeffCount();
    double *x = p_mlip->Coeff();

    int m = (int)train_set.size(); // train set size on the current core
    int K = m;                     // train set size over all cores

    MPI_Allreduce(&m, &K, 1, MPI_INT, MPI_SUM, mpi.comm);

    BFGS bfgs;
    double bfgs_f;
    Array1D bfgs_g(size);

    bfgs.Set_x(x, size);

    for (int i = 0; i < size; i++)
        for (int j = 0; j < size; j++)
            if (i == j)
                bfgs.inv_hess(i,j) = 1;
            else
                bfgs.inv_hess(i,j) = 0;

    int max_step_count = 500;
    double linstop = 1e-6;
    int num_step = 0;
    double linf = 9e99;
    bool converge = false;
    bool linesearch = false;

    while (!converge)
    {
        if (!linesearch)
        {
            if (mpi.rank == 0)
                bfgs.Set_x(x, size);

                MPI_Bcast(&x[0], size, MPI_DOUBLE, 0, mpi.comm);
        }

        for (int i = 0; i < size; i++)
            x[i] = bfgs.x(i);

        MPI_Bcast(&x[0], size, MPI_DOUBLE, 0, mpi.comm);

        CalcObjectiveFunctionGrad(train_set);
        loss_ /= K;
        for (int i = 0; i < size; i++)
            loss_grad_[i] /= K;

        MPI_Barrier(mpi.comm);
        MPI_Reduce(&loss_, &bfgs_f, 1, MPI_DOUBLE, MPI_SUM, 0, mpi.comm);
        MPI_Reduce(&loss_grad_[0], &bfgs_g[0], size, MPI_DOUBLE, MPI_SUM, 0, mpi.comm);

        if (mpi.rank == 0) 
        {
            if (!converge) 
            {
                bfgs.Iterate(bfgs_f,bfgs_g);
                //if (!linesearch) {
                //                cout << bfgs_f << endl;
                //    for (int i = 0; i < size; i++)
                //      cout << bfgs.x(i) << " ";
                //    cout << endl;
                    //for (int i = 0; i < size; i++)
                    //  cout << bfgs_g[i] << " ";
                    //cout << endl;
                //}

                while (abs(bfgs.x(0) - x[0]) > 0.5) 
                    bfgs.ReduceStep(0.25);
            }
        }

        linesearch = bfgs.is_in_linesearch();

        if (!linesearch) 
        {
            if (mpi.rank == 0) 
            {
                num_step++;
                //cout << num_step << endl;
                if (num_step % 100 == 0)
                {
                    if ((linf - bfgs_f) / bfgs_f < linstop)
                    {
                            converge = true;
                    }

                    //cout << (linf - bfgs_f) << " " << linf << " " << bfgs_f << endl;

                    linf = bfgs_f;
                }

                if (num_step >= max_step_count || bfgs_f < 1E-15)
                {
                    converge = true;
                }
            }
        }

        MPI_Barrier(mpi.comm);
        MPI_Bcast(&converge, 1, MPI_C_BOOL, 0, mpi.comm);
        MPI_Bcast(&linesearch, 1, MPI_C_BOOL, 0, mpi.comm);
        MPI_Bcast(&num_step, 1, MPI_INT, 0, mpi.comm);
    }

    if (mpi.rank == 0)
    {
        if (!converge)
            Warning("Convergence was not achieved while training");
        else // Ok
        {
            std::stringstream logstrm1;
            logstrm1 << "\tTrainer(default): Training# "
                    << ++train_cntr << " complete" << endl;
            MLP_LOG("dev",logstrm1.str());
        }
    }
}
#else
void NonLinearRegression::Train(std::vector<Configuration>& train_set)
{
    int size = p_mlip->CoeffCount();
    double *x = p_mlip->Coeff();

        BFGS bfgs;
        double bfgs_f;
        Array1D bfgs_g(size);

        bfgs.Set_x(x, size);

        for (int i = 0; i < size; i++)
                for (int j = 0; j < size; j++)
            if (i == j)
                                bfgs.inv_hess(i,j) = 1;
                        else
                                bfgs.inv_hess(i,j) = 0;

        int max_step_count = 500;
        double linstop = 1e-6;
        int num_step = 0;
        double linf = 9e99;
        bool converge = false;
        bool linesearch = false;

        while (!converge)
        {
                if (!linesearch)
                {
                        bfgs.Set_x(x, size);

                        //p_mlip->Save("current.mtp");

                }

                for (int i = 0; i < size; i++)
                        x[i] = bfgs.x(i);

                CalcObjectiveFunctionGrad(train_set);
                loss_ /= train_set.size();
                for (int i = 0; i < size; i++)
                        loss_grad_[i] /= train_set.size();

        bfgs_f = loss_;
        memcpy(&bfgs_g[0], &loss_grad_[0], p_mlip->CoeffCount()*sizeof(double));        

                if (!converge) {
                        bfgs.Iterate(bfgs_f,bfgs_g);
            //if (!linesearch) {
                            //cout << bfgs_f << endl;
                //for (int i = 0; i < size; i++)
                //  cout << bfgs.x(i) << " ";
                //cout << endl;
                //for (int i = 0; i < size; i++)
                //  cout << bfgs_g[i] << " ";
                //cout << endl;
            //}

                        while (abs(bfgs.x(0) - x[0]) > 0.5) 
                                bfgs.ReduceStep(0.25);
                }

                linesearch = bfgs.is_in_linesearch();

                if (!linesearch) {

                       num_step++;
                        //cout << num_step << endl;

                        if (num_step % 100 == 0)
                        {
                                if ((linf - bfgs_f) / bfgs_f < linstop)
                                {
                                        converge = true;
                                }

                                //cout << (linf - bfgs_f) << " " << linf << " " << bfgs_f << endl;

                                linf = bfgs_f;
                        }

                        if (num_step >= max_step_count || bfgs_f < 1E-15)
                        {
                                converge = true;
                        }

                }

        }

    if (!converge)
        Warning("Convergence was not achieved while training");
    else // Ok
  {
    std::stringstream logstrm1;
        logstrm1 << "\tTrainer(default): Training# "
            << ++train_cntr << " complete" << endl;
    MLP_LOG("dev",logstrm1.str());
  }
}
#endif

bool NonLinearRegression::CheckLossConsistency_debug(Configuration cfg, double displacement, double control_delta)
{

    default_random_engine generator(777);
    uniform_real_distribution<double> distribution(0.0, 1.0);
    double delta_c = displacement;
    double dloss_actual;
    double rel_err_max = 0;
    int n = p_mlip->CoeffCount();
    vector<double> dloss_predict(n);
    //cout << control_delta << endl;

    vector<Configuration> train_set(2, cfg);

    //for (int i=0; i<n; i++)
        //p_mlip->Coeff()[i] = distribution(generator);

    CalcObjectiveFunctionGrad(train_set);

    //double loss0 = loss_;
    double lossp, lossm;

    for (int i=0; i<n; i++)
        dloss_predict[i] = loss_grad_[i];

        //int i_max = 0;

    for (int i=0; i<n; i++)
    {
        p_mlip->Coeff()[i] += delta_c;
        //cout << p_mlip->Coeff()[i] << " ";
        lossp = ObjectiveFunction(train_set);
        p_mlip->Coeff()[i] -= 2*delta_c;
        //cout << p_mlip->Coeff()[i] << endl;
        lossm = ObjectiveFunction(train_set);
        p_mlip->Coeff()[i] += delta_c;
        dloss_actual = (lossp - lossm) / (2*displacement);

        //cout << i << " " << p_mlip->Coeff()[i] << " " << lossp << " " << lossm << endl;
        //cout << loss_grad_[i] << " " << dloss_actual << " " << fabs((dloss_actual-loss_grad_[i]) / dloss_actual) << endl; 

        if (abs((dloss_actual - dloss_predict[i]) / dloss_actual)>rel_err_max) {
            rel_err_max = abs((dloss_actual - dloss_predict[i]) / dloss_actual);
            //i_max = i;
        }

    }

    //cout << i_max << " " << rel_err_max << endl;

    return (rel_err_max < control_delta);
}
