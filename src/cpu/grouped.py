# MLIP is released under the BSD 2-Clause License, see the LICENSE file.
"""Generate ordered, eight-site product plans for larger CPU MTP kernels."""
from collections import defaultdict


def block_unrolled(model):
    # L12 and compact L16 have few products but enough basic moments to
    # benefit from blocking. Keep the product sums straight-line here.
    basic, terms, _, n, *_ = model
    return len(basic) == 46 or (len(basic) == 130 and n <= 512 and len(terms) <= 1024)


def eligible(model):
    basic, terms, mapping, n, *_ = model
    # Keep the automatic path within the measured L16–L28 size envelope.
    # Indices fit in 16 bits. Multiplicities are stored exactly in a float.
    return (128 <= len(basic) <= 866 and not block_unrolled(model)
            and n <= 17366 and len(terms) <= 180069
            and len(mapping) <= 2445 and all(abs(c) <= 2**24 for _, _, c, _ in terms))


def schedule(terms, n, reverse):
    """Yield groups of up to four independent ordered sums in lockstep."""
    levels = [0] * n
    rows = defaultdict(list)
    for a, b, c, dest in (reversed(terms) if reverse else terms):
        if reverse:
            # Release order matters even when both operands are identical.
            rows[b].append((dest, a, c))
            rows[a].append((dest, b, c))
            levels[b] = max(levels[b], 1 + levels[dest])
            levels[a] = max(levels[a], 1 + levels[dest])
        else:
            rows[dest].append((a, b, c))
            levels[dest] = max(levels[dest], 1 + max(levels[a], levels[b]))

    # Tile the final reverse level by gradient source for locality. This
    # preserves every per-destination sum only if the sources descend.
    tile = (reverse and n >= 4096 and
            all(terms[i-1][3] <= terms[i][3] for i in range(1, len(terms))))
    last = max(levels)
    partitions = defaultdict(lambda: defaultdict(list))
    for dest, products in rows.items():
        level = levels[dest]
        if tile and level == last:
            for product in products:
                band = (n-1-product[0]) // 256
                partitions[level, band][dest].append(product)
        else:
            partitions[level, 0][dest] = products

    for key in sorted(partitions):
        table = partitions[key]
        order = sorted(table, key=lambda x: (-len(table[x]), x))
        for start in range(0, len(order), 4):
            block = order[start:start+4]
            done = 0
            for width in range(len(block), 0, -1):
                stop = len(table[block[width-1]])
                while done < stop:
                    # Even a single unusually long sum can span groups.
                    end = min(done + 65535, stop)
                    dst = block[:width]
                    products = [table[x][i] for i in range(done, end) for x in dst]
                    yield dst, end-done, products
                    done = end


def descriptors(terms, n):
    for name, reverse in (('forward', False), ('backward', True)):
        groups, products = [], []
        for dst, count, ops in schedule(terms, n, reverse):
            indices = ','.join(map(str, dst))
            groups.append(f'{{{len(dst)},{count},{{{indices}}}}}')
            products.extend(f'{{{a},{b},{c}.0f}}' for a, b, c in ops)
        for typ, suffix, values in [('Group', 'Groups', groups), ('Term', 'Terms', products)]:
            yield f'static const {typ} {name}{suffix}[] = {{'
            for start in range(0, len(values), 12):
                yield ','.join(values[start:start+12]) + ','
            yield '};'


def radial_blocks(forward, backward, *, paired=True):
    # Work across neighbors in small blocks of basic moments to keep the
    # generated code hot. Each neighbor's derivatives retain moment order.
    # The paired plan stores both groups' rows. The straight-line plan
    # reuses one four-lane buffer and finishes that group before the next.
    fw = 12 if paired else 24
    rows = 'rows+start, size' if paired else 'rows, n'
    moments, gradients = ('basic', 'grad') if paired else ('m', 'g')
    functions, accumulate, derivatives = [], [], []
    # Each basic moment contributes four lines to the derivative pass.
    for lines, width, reverse in [(forward, fw, False), (backward, 4*16, True)]:
        for i in range(0, len(lines), width):
            if reverse:
                name = f'derive_{i//4}'
                args = 'const Moments& __restrict g, double* __restrict result'
                derivatives.append(f'{name}({rows}, {gradients}, result+12*start);')
            else:
                name = f'add_{i}'
                args = 'Moments& __restrict m'
                accumulate.append(f'{name}({rows}, {moments});')
            functions += [
                f'static __attribute__((noinline)) void {name}(',
                f'    const Row* __restrict rows, size_t count, {args}) {{',
                '    for (size_t j = 0; j < count; ++j) {',
                '        const Row& t = rows[j];']
            if reverse:
                functions.append('        V out[3] = {};')
                if i:
                    functions.append('        std::memcpy(out, result+12*j, sizeof(out));')
            functions.extend('        ' + line.replace('let ', 'const V ') for line in lines[i:i+width])
            if reverse:
                functions.append('        std::memcpy(result+12*j, out, sizeof(out));')
            functions += ['    }', '}']
    return '\n'.join(functions), '\n        '.join(accumulate), '\n        '.join(derivatives)
