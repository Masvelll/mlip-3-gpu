/*   MLIP is a software for Machine Learning Interatomic Potentials.
 *   Released under the BSD 2-Clause License, see the LICENSE file.
 *
 *   Host construction of the sparse Jacobian used in GPU linear fitting.
 */
#ifndef MLIP_GPU_MTPR_JAC_PLAN_H
#define MLIP_GPU_MTPR_JAC_PLAN_H

#include "../mtpr_flat_core.h"
#include <algorithm>
#include <cstddef>
#include <limits>
#include <utility>
#include <vector>

// The scalar moments are polynomials in the basic moments. For each scalar,
// keep only paths from its root to basic moments it actually depends on.
// A row computes a single adjoint. Reverse levels put all parents before a
// child and avoid any write conflicts. Slot 0 holds the root's unit seed.
// In the final level, rows write d(scalar)/d(basic) to the packed tiles
// instead of scratch. This topology is independent of positions and weights.
struct MtprJacPlan
{
    struct Span { int dst, first, last, reserved; };
    struct Entry { unsigned operands; int coefficient; };  // moment | (parent adjoint << 16)
    std::vector<Span> spans;
    std::vector<Entry> entries;
    std::vector<int> levels;  // span boundaries
    // Each MMA tile has 8 scalar columns and a multiple of 4 basic rows.
    // The CUDA path uses a single column without inner padding.
    // basis[offsets[g]..offsets[g+1]) lists its basic indices. order[width*g+i]
    // maps column i back to the original scalar. Only the last tile pads columns.
    std::vector<int> offsets, basis, order;
    int scratch = 1, width = 8;

    // Leave unsupported topologies to the regular derivative kernel. Bound both
    // construction and storage before expanding a shared subgraph many times.
    bool build(const MtprFlatPot& p, bool scalar = false)
    {
        MtprJacPlan candidate;
        if (scalar) candidate.width = 1;
        if (!candidate.construct(p)) return false;
        *this = std::move(candidate);
        return true;
    }

private:
    struct Row {
        int dst, depth;
        std::vector<Entry> terms;
    };

    bool construct(const MtprFlatPot& p)
    {
        const int M = p.alpha_moments_count, S = p.alpha_scalar_moments, B = p.aib_count;
        if (M <= 0 || M > 65536 || S <= 0 || S > 4096 || S > M || B <= 0 || B > M ||
            B > 4096 || !p.amm || p.ait_count < 0 || p.ait_count > 1048576 ||
            (p.ait_count && !p.ait)) return false;

        std::vector<std::vector<int>> writes(M), support(S), destinations(S);
        std::vector<int> depth(M, 0), loc(M, -1);
        for (int i = 0; i < p.ait_count; ++i) {
            const int* e = p.ait + 4*i;
            const int x = e[0], y = e[1], w = e[3];
            if (x < 0 || x >= M || y < 0 || y >= M || w < B || w >= M) return false;
            writes[w].push_back(i);
        }
        for (int i = 0; i < p.ait_count; ++i) {
            const int* e = p.ait + 4*i;
            for (int k = 0; k < 2; ++k)
                if (e[k] >= B && (writes[e[k]].empty() || writes[e[k]].back() >= i)) return false;
            depth[e[3]] = std::max(depth[e[3]], 1 + std::max(depth[e[0]], depth[e[1]]));
        }

        std::vector<Row> rows;
        std::size_t terms = 0;
        for (int r = 0; r < S; ++r) {
            const int root = p.amm[r];
            if (root < 0 || root >= M) return false;
            if (root < B) {
                // A scalar may itself be a basic moment. An empty span means 1.
                support[r].push_back(root);
                destinations[r].push_back(int(rows.size()));
                rows.push_back({-1, 0, {}});
                continue;
            }
            std::vector<int> stack(1, root);
            for (std::size_t t = 0; t < stack.size(); ++t) {
                const int m = stack[t];
                if (writes[m].empty()) return false;
                const int parent = m == root ? 0 : rows[loc[m]].dst;
                for (auto k = writes[m].rbegin(); k != writes[m].rend(); ++k) {
                    const int* e = p.ait + 4*(*k);
                    // Both operands contribute, also when the product is a square.
                    for (int j = 1; j >= 0; --j) {
                        const int child = e[j];
                        if (loc[child] < 0) {
                            if (rows.size() >= 262144) return false;
                            loc[child] = int(rows.size());
                            if (child < B) {
                                support[r].push_back(child);
                                destinations[r].push_back(loc[child]);
                                rows.push_back({-1, 0, {}});
                            } else {
                                if (scratch >= 65536) return false;
                                stack.push_back(child);
                                rows.push_back({scratch++, depth[child], {}});
                            }
                        }
                        if (++terms > 2097152) return false;
                        const unsigned pair = unsigned(e[1-j]) | (unsigned(parent) << 16);
                        rows[loc[child]].terms.push_back({pair, e[2]});
                    }
                }
            }
            for (int m : stack) loc[m] = -1;
            for (int m : support[r]) loc[m] = -1;
        }
        if (rows.size() * S > 160000000u) return false;

        // Start each group with the longest remaining row. Prefer scalars that
        // share basic moments already present in the group. A new basic index
        // costs one load for every neighbor derivative in all eight columns.
        std::vector<char> taken(S), used(B);
        std::vector<int> index(B), ids(S);
        for (int i = 0; i < S; ++i) ids[i] = i;
        std::stable_sort(ids.begin(), ids.end(), [&](int a, int b) {
            return support[a].size() > support[b].size();
        });
        for (int first = 0; first < S; first += width) {
            std::fill(used.begin(), used.end(), 0);
            for (int k = 0; k < width; ++k) {
                if (first + k >= S) { order.push_back(-1); continue; }
                int best = -1, score = std::numeric_limits<int>::min();
                for (int r : ids) if (!taken[r]) {
                    if (k == 0) { best = r; break; }
                    int value = 0;
                    for (int u : support[r]) value += used[u] ? 1 : -2;
                    if (value > score) { score = value; best = r; }
                }
                order.push_back(best);
                taken[best] = 1;
                for (int b : support[best]) used[b] = 1;
            }
            offsets.push_back(int(basis.size()));
            for (int b = 0; b < B; ++b) if (used[b]) {
                index[b] = int(basis.size());
                basis.push_back(b);
            }
            if (width > 1)
                while (basis.size() % 4) basis.push_back(0);
            for (int k = 0; k < width && first + k < S; ++k) {
                const int r = order[first + k];
                for (std::size_t j = 0; j < support[r].size(); ++j)
                    rows[destinations[r][j]].dst = width * index[support[r][j]] + k;
            }
        }
        // Both kernels launch blocks for eight columns. An absent scalar
        // still participates in the shared-memory transpose.
        while (order.size() % 8) {
            order.push_back(-1);
            offsets.push_back(int(basis.size()));
        }
        offsets.push_back(int(basis.size()));

        std::stable_sort(rows.begin(), rows.end(), [](const Row& x, const Row& y) {
            return x.depth != y.depth ? x.depth > y.depth : x.terms.size() > y.terms.size();
        });
        entries.reserve(terms);
        spans.reserve(rows.size());
        int previous = -1;
        for (const Row& r : rows) {
            if (r.depth != previous) { levels.push_back(int(spans.size())); previous = r.depth; }
            const int start = int(entries.size());
            entries.insert(entries.end(), r.terms.begin(), r.terms.end());
            spans.push_back({r.dst, start, int(entries.size()), 0});
        }
        levels.push_back(int(spans.size()));
        return true;
    }
};

#endif
