/*   MLIP is a software for Machine Learning Interatomic Potentials.
 *   Released under the BSD 2-Clause License, see the LICENSE file.
 */
#ifndef MLIP_GPU_MTPR_WARP_H
#define MLIP_GPU_MTPR_WARP_H

#include <cstddef>
#include <limits>
#include <utility>
#include <vector>

// Append one level of independent, longest-first moment rows to a warp
// schedule. Each term is two ints. For each warp we store a starting
// term, a height and log2(lanes per target). Only the first lane of a
// group writes the result. Unused lanes participate in the shuffles.
//
// Padding reads the first real operands of the level with zero multiplicity.
// Using moment zero instead could race a backward write to that moment.
// The two callers encode the multiplicity in different bits of the high int.
template <class Target, class Length, class Term>
inline bool mtpr_warp_rows(int first, int end, Target target, Length length, Term term,
                           unsigned operand_mask, size_t& remaining,
                           std::vector<int>& ent, std::vector<int>& desc, std::vector<int>& dst,
                           int fixed_width = 0)
{
    const size_t limit = std::numeric_limits<int>::max();
    if (fixed_width < 0 || fixed_width > 32 || (fixed_width & (fixed_width - 1))) return false;
    for (int t = first; t < end; ) {
        // Keep the requested reduction tree, or aim for at most 20 terms per lane.
        const size_t longest = length(t);
        if (!longest || longest > 65535) return false;
        int lg = 0;
        if (fixed_width) {
            // Drop whole empty halves of the tree. All occupied lanes
            // still process the same terms, in the same order. For a row
            // longer than fixed_width the original stride is mandatory.
            while ((1 << lg) < fixed_width && (size_t(1) << lg) < longest) ++lg;
        } else {
            while (lg < 5 && (20u << lg) < longest) ++lg;
        }
        const int width = 1 << lg;
        const int height = (int(longest) + width - 1) / width;
        const size_t slots = 32 * size_t(height);
        if (slots > remaining || ent.size() + 2*slots > limit || dst.size()+32 > limit)
            return false;
        remaining -= slots;
        const int base = int(ent.size()/2), wp = int(dst.size());
        ent.resize(ent.size() + 2*slots);
        dst.resize(dst.size()+32, -1);
        desc.push_back(base);
        desc.push_back(height | (lg << 16));
        const auto pad = term(t, 0);
        for (int i = 0; i < 32*height; ++i) {
            ent[2*(base+i)] = pad.first;
            ent[2*(base+i)+1] = int(unsigned(pad.second) & operand_mask);
        }
        const int count = (end - t < 32/width) ? end - t : 32/width;
        for (int j = 0; j < count; ++j) {
            const size_t size = length(t+j);
            if (!size || size > longest) return false;
            dst[wp + j*width] = target(t+j);
            for (int i = 0; i < int(size); ++i) {
                const int e = base + j*width + (i/width)*32 + i%width;
                const auto op = term(t+j, i);
                ent[2*e] = op.first;
                ent[2*e+1] = op.second;
            }
        }
        t += count;
    }
    return true;
}

#endif
