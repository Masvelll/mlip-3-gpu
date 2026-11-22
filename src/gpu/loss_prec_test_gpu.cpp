/*   This software is called MLIP for Machine Learning Interatomic Potentials.
 *   MLIP can only be used for non-commercial research and cannot be re-distributed.
 *   See the LICENSE file for details.
 *
 *   The training loss and its gradient with the GPU kernels in FP32 within a site (gpu_precision=fp32)
 *   against the FP64 GPU evaluation, for the loss of `mlp train` with its default weights: how much of
 *   the loss and of its gradient the FP32 round-off is at a given potential. Near a minimum the gradient
 *   is a small sum of large per-site terms, so its relative error grows as a fit converges.
 *
 *   Usage:  loss_prec_test_gpu <potential> <configs> [reps]
 *   Prints the loss (sum over the set / number of configurations, as the BFGS log), the relative
 *   difference of the two losses, the norm of the FP64 gradient, the norm of the difference of the
 *   gradients relative to it, their cosine, and the time per evaluation in each precision.
 */
#include "../mtpr_trainer.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <vector>

struct Trainer : public MTPR_trainer
{
    using MTPR_trainer::MTPR_trainer;
    double loss() const { return loss_; }
    const std::vector<double>& grad() const { return loss_grad_; }
    void fp32(bool on) { gpu_fp32_ = on; }
};

static double now()
{
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

int main(int argc, char** argv)
{
    if (argc < 3) { std::printf("usage: %s <potential> <configs> [reps]\n", argv[0]); return 2; }
    const int reps = argc > 3 ? std::atoi(argv[3]) : 3;

    MLMTPR pot(argv[1]);
    std::vector<Configuration> cfgs = LoadCfgs(argv[2]);
    const double K = (double)cfgs.size();
    Settings s;
    s["log"] = "";
    s["gpu"] = "true";
    Trainer tr(&pot, s);

    double loss[2], t[2];
    std::vector<double> g[2];
    for (int p = 0; p < 2; p++) {
        tr.fp32(p == 1);
        tr.CalcObjectiveFunctionGrad(cfgs);         // sets the GPU up in this precision
        loss[p] = tr.loss() / K;
        g[p] = tr.grad();
        const double t0 = now();
        for (int r = 0; r < reps; r++) tr.CalcObjectiveFunctionGrad(cfgs);
        t[p] = (now() - t0) / reps;
        if (tr.loss() / K != loss[p] || tr.grad() != g[p]) std::printf("NOTE: repeated evaluations differ\n");
    }

    double n64 = 0.0, n32 = 0.0, nd = 0.0, dot = 0.0, gmax = 0.0, dmax = 0.0;
    for (size_t i = 0; i < g[0].size(); i++) {
        const double a = g[0][i] / K, b = g[1][i] / K;
        n64 += a * a; n32 += b * b; nd += (a - b) * (a - b); dot += a * b;
        gmax = std::max(gmax, std::fabs(a));
        dmax = std::max(dmax, std::fabs(a - b));
    }
    n64 = std::sqrt(n64); n32 = std::sqrt(n32); nd = std::sqrt(nd);
    std::printf("%zu configurations, %zu coefficients\n", cfgs.size(), g[0].size());
    std::printf("loss: FP64 %.15g, FP32 %.15g, relative difference %.3e\n",
                loss[0], loss[1], std::fabs(loss[1] - loss[0]) / std::fabs(loss[0]));
    std::printf("gradient: |g64| = %.6e, |g32 - g64| / |g64| = %.3e, max component difference / max |g64| = %.3e, "
                "1 - cos = %.3e\n", n64, nd / n64, dmax / gmax, 1.0 - dot / (n64 * n32));
    std::printf("time per evaluation: FP64 %.2f ms, FP32 %.2f ms, ratio %.2f\n",
                1e3 * t[0], 1e3 * t[1], t[0] / t[1]);
    return 0;
}
