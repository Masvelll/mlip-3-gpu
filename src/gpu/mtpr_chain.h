/*   MLIP is a software for Machine Learning Interatomic Potentials.
 *   Released under the BSD 2-Clause License, see the LICENSE file.
 *
 *   Host construction of the CUDA moment-chain tables. Also built by the
 *   schedule test with an ordinary C++11 compiler.
 */
#ifndef MLIP_GPU_MTPR_CHAIN_H
#define MLIP_GPU_MTPR_CHAIN_H

#include <stddef.h>
#include "../mtpr_flat_core.h"
#include "mtpr_warp.h"
#include "mtpr_horner.h"
#include <algorithm>
#include <limits>
#include <vector>

//! At each level thread t takes one independent target, then t + blockDim.x.
//! Forward levels increase. The entries (x, y, c) keep their original order.
//! Backward levels decrease. The entries (other, w, c) keep reverse-chain order.
//! Ordinary rows use one prefix array of offsets in 8-byte terms. Tiled
//! rows use a pair of start and exclusive end offsets per target instead.
//! Adjacent threads read adjacent terms in a tiled schedule.
//! The last iteration of a short row never reads the padding of its tile.
//! The opt-in fast kernel uses a warp schedule for both sweeps of a
//! tiled graph. Its level offsets count warps (mtpr_warp.h).
struct ChainSched
{
    static constexpr int tile_width = 16;
    int stride = 0;     // 0 serial, 1 contiguous, 16 interleaved
    int nlev_f = 0, nlev_b = 0;
    int warp_energy = 0;
    int pieces = 0;
    const int* poly = nullptr;    // [pieces descriptors] [permutation of basic moments]
    MtprTrace trace;
    const int  *f_lvl = nullptr, *f_tgt = nullptr, *f_es = nullptr;
    const unsigned long long *f_ent = nullptr;
    const int  *b_lvl = nullptr, *b_tgt = nullptr, *b_es = nullptr;
    const unsigned long long *b_ent = nullptr;
};

MLIP_HD inline int chain_x(unsigned long long a) { return (int)(a & 0xffffffu); }
MLIP_HD inline int chain_y(unsigned long long a) { return (int)((a >> 24) & 0xffffffu); }
MLIP_HD inline int chain_c(unsigned long long a) { return (int)((long long)a >> 48); }

//! Build the level schedule of the chain (see ChainSched) as one int array:
//! [f_ent (2*nf padded)] [b_ent (2*nb padded)] [f_lvl] [f_tgt] [f_es] [b_lvl] [b_tgt] [b_es].
//! Returns false unless every moment is fully written before it is first read (then the
//! level order reproduces the sequential chain exactly).
inline bool build_chain_sched(const MtprFlatPot& Ph, bool by_length, bool tile,
                              std::vector<int>& buf, int off[8], ChainSched& sched, bool fast = false)
{
    const int n = Ph.ait_count, amc = Ph.alpha_moments_count;
    const int* A = Ph.ait;
    if (amc <= 0 || amc > (1 << 24) || n <= 0 || n > std::numeric_limits<int>::max()/6)
        return false;
    std::vector<int> last_write(amc, -1), lvl(amc, 0);
    for (int i = 0; i < n; i++) {
        if (unsigned(A[4*i]) >= unsigned(amc) || unsigned(A[4*i+1]) >= unsigned(amc) ||
            unsigned(A[4*i+3]) >= unsigned(amc)) return false;
        if (A[4*i] == A[4*i+3] || A[4*i+1] == A[4*i+3]) return false;
        if (A[4*i+2] < -32768 || A[4*i+2] > 32767) return false;      // does not fit a packed term
        last_write[A[4*i+3]] = i;
    }
    for (int i = 0; i < n; i++) {
        const int x = A[4*i], y = A[4*i+1], w = A[4*i+3];
        if (last_write[x] > i || last_write[y] > i) return false;
        lvl[w] = std::max(lvl[w], 1 + std::max(lvl[x], lvl[y]));
    }
    int maxl = 0;
    for (int m = 0; m < amc; m++) maxl = std::max(maxl, lvl[m]);

    // Two 24-bit indices and a signed 16-bit multiplicity per term.
    using Term = unsigned long long;
    auto pack = [](int x, int y, int c) {
        return Term(x) | (Term(y) << 24) | (Term((unsigned short)c) << 48);
    };
    using Rows = std::vector<std::vector<Term>>;
    Rows fw(amc), bw(amc);
    // Keep the sequential chain order within every target, including both terms of x*x.
    for (int i = 0; i < n; i++)
        fw[A[4*i+3]].push_back(pack(A[4*i], A[4*i+1], A[4*i+2]));
    for (int i = n - 1; i >= 0; i--) {
        const int x = A[4*i], y = A[4*i+1], c = A[4*i+2], w = A[4*i+3];
        bw[y].push_back(pack(x, w, c));
        bw[x].push_back(pack(y, w, c));
    }
    // Threads start each dependency level together. Pack their rows column by
    // column, longest first, to reduce both padding and divergent work.
    // Charge both directions to one budget. If an unusually long row would
    // more than double the original 3*n terms, the caller retries untiled.
    const size_t width = tile ? ChainSched::tile_width : 1;
    const bool warp = fast && tile;
    size_t remaining = 6*size_t(n);
    auto emit = [&](const Rows& rows, int level, std::vector<int>& levels,
                    std::vector<int>& targets, std::vector<int>& spans, std::vector<int>& table) {
        size_t first = targets.size();
        levels.push_back(int(warp ? first/32 : first));
        for (int m = 0; m < amc; ++m)
            if (lvl[m] == level && !rows[m].empty()) targets.push_back(m);
        if (by_length || tile)
            std::stable_sort(targets.begin() + first, targets.end(), [&](int a, int b) {
                return rows[a].size() > rows[b].size();
            });
        if (warp) {
            std::vector<int> order(targets.begin()+first, targets.end());
            targets.resize(first);
            return mtpr_warp_rows(0, int(order.size()),
                [&](int t) { return order[t]; },
                [&](int t) { return rows[order[t]].size(); },
                [&](int t, int i) {
                    const Term a = rows[order[t]][i];
                    return std::make_pair(int(unsigned(a)), int(unsigned(a >> 32)));
                }, 0xffffu, remaining, table, spans, targets);
        }
        for (size_t t = first; t < targets.size(); t += width) {
            const size_t lanes = std::min(width, targets.size() - t);
            const size_t count = rows[targets[t]].size();
            const size_t base = table.size()/2;
            if (count > remaining/width || base + width*count + width - 1 > std::numeric_limits<int>::max())
                return false;
            remaining -= width*count;
            table.resize(table.size() + 2*width*count, 0);
            for (size_t lane = 0; lane < lanes; ++lane) {
                const auto& row = rows[targets[t + lane]];
                size_t pos = base + lane;
                spans.push_back(int(pos));
                for (Term term : row) {
                    table[2*pos] = int(unsigned(term));  // little endian
                    table[2*pos + 1] = int(unsigned(term >> 32));
                    pos += width;
                }
                if (tile) spans.push_back(int(pos));
            }
        }
        return true;
    };
    std::vector<int> f_lvl, f_tgt, f_es, f_ent, b_lvl, b_tgt, b_es, b_ent;
    for (int L = 1; L <= maxl; ++L)
        if (!emit(fw, L, f_lvl, f_tgt, f_es, f_ent)) return false;
    f_lvl.push_back(int(f_tgt.size() / (warp ? 32 : 1)));
    for (int L = maxl - 1; L >= 0; --L)
        if (!emit(bw, L, b_lvl, b_tgt, b_es, b_ent)) return false;
    b_lvl.push_back(int(b_tgt.size() / (warp ? 32 : 1)));
    if (!tile) {
        f_es.push_back(int(f_ent.size()/2));
        b_es.push_back(int(b_ent.size()/2));
    }

    const std::vector<int>* parts[8] = {&f_ent, &b_ent, &f_lvl, &f_tgt, &f_es, &b_lvl, &b_tgt, &b_es};
    buf.clear();
    for (int k = 0; k < 8; k++) {
        if (buf.size() + parts[k]->size() > std::numeric_limits<int>::max()) return false;
        off[k] = (int)buf.size();               // the 8-byte terms come first -> aligned
        buf.insert(buf.end(), parts[k]->begin(), parts[k]->end());
    }
    sched.nlev_f = sched.nlev_b = maxl;
    sched.stride = int(width);
    // Only the cooperative energy loop writes several derivative seeds
    // simultaneously. Repeated scalar indices must retain last-writer order.
    sched.warp_energy = (tile && Ph.alpha_scalar_moments > 256) || (fast && Ph.alpha_scalar_moments >= 16);
    if (sched.warp_energy) {
        std::vector<char> seen(amc, 0);
        for (int i = 0; i < Ph.alpha_scalar_moments; ++i) {
            const int a = Ph.amm[i];
            if (unsigned(a) >= unsigned(amc) || seen[a]) { sched.warp_energy = 0; break; }
            seen[a] = 1;
        }
    }
    return true;
}

#endif // MLIP_GPU_MTPR_CHAIN_H
