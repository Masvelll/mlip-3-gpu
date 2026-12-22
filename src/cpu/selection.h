/* MLIP is released under the BSD 2-Clause License, see the LICENSE file. */
#pragma once
#include <algorithm>
#include <array>
#include <cmath>

namespace mlip_cpu {
// Rotate three paths through every position twice. Each observation is a
// time ratio to native for exactly the same batch, including data movement.
constexpr int samples = 6;
constexpr double threshold = 0.92;
struct Choice {
    std::array<double, samples> ratios{};
    bool valid = true;

    double median() const {
        auto sorted = ratios;
        std::sort(sorted.begin(), sorted.end());
        return (sorted[2] + sorted[3]) / 2;
    }
    bool wins() const {
        return valid && median() <= threshold &&
               std::count_if(ratios.begin(), ratios.end(), [](double r) { return r < 1.; }) >= 5;
    }
    // A single outlier is insufficient evidence for another measurement.
    // Require two clear improvements and at least one outright loss.
    bool inconsistent() const {
        return valid && std::count_if(ratios.begin(), ratios.end(),
                   [](double r) { return r <= threshold; }) >= 2 &&
               *std::max_element(ratios.begin(), ratios.end()) >= 1.;
    }
};

// Keep the extra work bounded. Only resolve close calls between two
// already qualified, inexpensive kernels. The last batch is replayed.
inline int recheck_repeats(const Choice& cpp, const Choice& rattle, double slower_us)
{
    if (!(slower_us > 0. && slower_us <= 128.) || !cpp.wins() || !rattle.wins()) return 0;
    const double c = cpp.median(), r = rattle.median();
    if (std::max(c, r) > 1.04 * std::min(c, r)) return 0;
    // Aim for roughly 100 us per timed block. One warmup call precedes it.
    return int(std::min(8., std::ceil(100. / slower_us)));
}

inline bool prefer_rattle(const Choice& cpp, const Choice& rattle, double paired)
{
    if (!rattle.wins()) return false;
    if (!cpp.wins()) return true;
    return paired > 0. ? paired < 1. : rattle.median() < cpp.median();
}
}
