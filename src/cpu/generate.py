# MLIP is released under the BSD 2-Clause License, see the LICENSE file.
"""Generate matching four-site Rattle and GNU C++ kernels for one MTP graph."""
import grouped
import re
import sys
from collections import defaultdict
from pathlib import Path


def load(path):
    # The binary selection state after a fitted potential is irrelevant here.
    text = Path(path).read_bytes().split(b'#MVS', 1)[0].decode('ascii', 'ignore')
    fields = dict(re.findall(r'^\s*(\w+)[ \t]*=[ \t]*(.*)$', text, re.M))

    def rows(name, width):
        numbers = list(map(int, re.findall(r'-?\d+', fields[name])))
        count = name + '_count' if width == 4 else 'alpha_scalar_moments'
        if len(numbers) != width * int(fields[count]):
            raise ValueError('Expected one line for ' + name)
        return [tuple(numbers[i:i+width]) for i in range(0, len(numbers), width)]

    if fields['radial_basis_type'].strip() != 'RBChebyshev':
        raise ValueError('Only plain RBChebyshev is supported')
    basic = rows('alpha_index_basic', 4)
    terms = rows('alpha_index_times', 4)
    mapping = [i for i, in rows('alpha_moment_mapping', 1)]
    n = int(fields['alpha_moments_count'])
    k = int(fields['radial_funcs_count'])
    r = int(fields.get('radial_basis_size', fields.get('basis_size')))
    species = int(fields['species_count'])
    if min(n, k, species, len(basic), len(terms), len(mapping)) < 1 or r < 2:
        raise ValueError('Unsupported dimensions')
    if len(basic) > n or min(mapping) < 0 or max(mapping) >= n or len(set(mapping)) != len(mapping):
        raise ValueError('Invalid moment mapping')
    if any(min(row) < 0 or row[0] >= k for row in basic):
        raise ValueError('Invalid basic index')
    last = {dest: i for i, (_, _, _, dest) in enumerate(terms)}
    for i, (a, b, _, dest) in enumerate(terms):
        if not (0 <= a < n and 0 <= b < n and len(basic) <= dest < n):
            raise ValueError('Invalid product')
        if max(last.get(a, -1), last.get(b, -1)) >= i:
            raise ValueError('A grouped product would read an unfinished moment')
    return basic, terms, mapping, n, k, r, species


def groups(terms):
    # Group by destination at each dependency depth, preserving the original
    # order of contributions to each sum, including repeated operands.
    depth = defaultdict(int)
    fw, bw = defaultdict(list), defaultdict(list)
    for a, b, c, dest in terms:
        depth[dest] = max(depth[dest], 1 + max(depth[a], depth[b]))
        fw[dest].append((a, c, b))
    for a, b, c, dest in reversed(terms):
        bw[b].append((dest, c, a))
        bw[a].append((dest, c, b))
    for name, table, direction in [('m', fw, 1), ('g', bw, -1)]:
        for dest in sorted(table, key=lambda x: direction * depth[x]):
            products = []
            for a, c, b in table[dest]:
                scale = '' if c == 1 else f' * splat({c}.0)'
                products.append(f'{name}[{a}]{scale} * m[{b}]')
            yield name, dest, products


def expand(lines, rt):
    # Spell out the coefficient loads for one target language.
    for line in lines:
        if isinstance(line, str):
            yield line
            continue
        _, first, width = line
        names = [f'w{i}' for i in range(first, first+width)]
        if rt:
            yield from (f'let w{i} = pair(c, ids, {i});' for i in range(first, first+width))
        elif width == 4:
            yield f'V {", ".join(names)}; pairs<Single>(c, ids, {first}, {", ".join(names)});'
        else:
            yield f'let {names[0]} = pair<Single>(c, ids, {first});'


def generate(model, out, suffix=""):
    # The kernels serve every species count: the host passes each lane the
    # offset of its species pair, and the energy weights end the coefficients.
    basic, terms, mapping, n, k, r, _ = model
    # The host compares these indices with the actual MLIP tables before use.
    def array(name, items):
        return f'constexpr int {name}[] = {{' + ','.join(map(str, items)) + '};\n'
    header = f'constexpr int N={n}, K={k}, R={r};\n'
    header += array('basic', [i for row in basic for i in row])
    header += array('terms', [i for row in terms for i in row])
    header += array('mapping', mapping)
    (out / 'graph.h').write_text(header)

    # Per neighbor store only the powers and (mu, rank) pairs actually used.
    slots = {}
    def slot(key):
        return f't[{slots.setdefault(key, len(slots))}]'

    forward, backward = [], []
    for i, (mu, a, b, c) in enumerate(basic):
        rank = a + b + c
        v, dv = slot((mu, rank)), slot((mu, rank, 'der'))
        def powers(exps):
            return ' * '.join(slot((axis, p)) for axis, p in zip('xyz', exps) if p)
        exps = [a, b, c]
        monomial = powers(exps)
        val = f'{v} * ({monomial})' if monomial else v
        forward.append(f'm[{i}] += {val};')
        slope = f'{monomial} * {dv}' if monomial else dv
        backward.append(f'let d{i} = {slope};')
        for axis, letter in enumerate('xyz'):
            dx = f'd{i} * {slot((letter, 1))}'
            if exps[axis]:
                lower = exps.copy()
                lower[axis] -= 1
                dx += ' + ' + v
                if exps[axis] > 1:
                    dx += f' * splat({exps[axis]}.0)'
                if powers(lower):
                    dx += ' * ' + powers(lower)
            backward.append(f'out[{axis}] += g[{i}] * ({dx});')

    # Powers of the same coordinate form a chain, so fill lower powers first.
    prep = []
    for letter in 'xyz':
        exp = max(key[1] for key in slots if key[0] == letter)
        for power in range(1, exp+1):
            value = letter if power == 1 else f'{slot((letter,power-1))} * {letter}'
            prep.append(f'{slot((letter,power))} = {value};')

    prep += ['let two = splat(2.0);', 'let u = (two * d - splat(lo + hi)) / splat(hi - lo);',
             'let dm = d - splat(hi);', 'let mult = splat(2.0 / (hi - lo));',
             'let v0 = splat(rb) * (dm * dm);', 'let v1 = splat(rb) * (u * dm * dm);',
             'let b0 = splat(rb) * (two * dm);',
             'let b1 = splat(rb) * (mult * dm * dm + two * u * dm);']
    for i in range(2, r):
        prep += [f'let v{i} = two * u * v{i-1} - v{i-2};',
                 f'let b{i} = two * (mult * v{i-1} + u * b{i-1}) - b{i-2};']
    # C++ loads the coefficients in transposed blocks of four, each block just
    # before its first use.
    loaded = set()
    for mu in range(k):
        for i in range(r):
            idx = mu * r + i
            if idx not in loaded:
                width = 4 if idx % 4 == 0 and idx + 4 <= k * r else 1
                loaded.update(range(idx, idx+width))
                prep.append(('coefficients', idx, width))
        for name, symbol in [('s','v'), ('ds','b')]:
            values = [f'w{mu*r+i} * ({symbol}{i} * splat(scale))' for i in range(r)]
            prep.append(f'let {name}{mu} = ' + ' + '.join(values) + ';')
    for rank in range(1 + max(sum(row[1:]) for row in basic)):
        if rank:
            prev = f'dk{rank-1} * d' if rank > 1 else 'd'
            prep += [f'let dk{rank} = {prev};', f'let inv{rank} = splat(1.0) / dk{rank};']
        for mu in range(k):
            if (mu, rank) in slots:
                v, dv = slot((mu, rank)), slot((mu, rank, 'der'))
                inv = f' * inv{rank}' if rank else ''
                prep += [f'{v} = s{mu}{inv};',
                         f'{dv} = (ds{mu}{inv} - splat({rank}.0) * {v} / d) / d;']

    blocks = defaultdict(list)
    for name, dest, products in groups(terms):
        for i in range(0, len(products), 12):
            # += a+b would change the summation order. Spell out the initial value.
            lhs = f'{name}[{dest}]'
            blocks[name].append(f'{lhs} = {lhs} + ' + ' + '.join(products[i:i+12]) + ';')
    energy = []
    for i, index in enumerate(mapping):
        energy += [f'g[{index}] = splat(c[nc-{len(mapping)}+{i}]);', f'e += g[{index}] * m[{index}];']

    single = k * r + 1 + len(mapping)  # Coefficient count with one species.
    root = Path(__file__).parent
    for rt in (True, False):
        if not rt and grouped.eligible(model):
            radial, add, derive = grouped.radial_blocks(forward, backward)
            template = (root / 'grouped.cpp').read_text().replace('@ROWS@', (root / 'rows.inc').read_text())
            values = dict(SLOTS=len(slots), MOMENTS=len(basic), TOTAL=n, SINGLE=single,
                          PREP='\n    '.join(expand(prep, False)).replace('let ', 'const V '),
                          MAPPING=','.join(map(str, mapping)), RADIAL=radial,
                          ACCUMULATE=add, DERIVE=derive,
                          DESCRIPTORS='\n'.join(grouped.descriptors(terms, n)))
            for key, value in values.items():
                template = template.replace('@' + key + '@', str(value))
            if suffix:
                template = template.replace('cpp_frame', 'cpp_frame_' + suffix)
            (out / 'batch.cpp').write_text(template)
            continue
        template = (root / ('kernel.rt' if rt else 'kernel.cpp')).read_text()
        if not rt:
            template = template.replace('@ROWS@', (root / 'rows.inc').read_text())
        def render(lines, indent=4):
            text = ('\n' + ' '*indent).join(lines)
            return text if rt else text.replace('let ', 'const V ')
        helpers, calls = [], defaultdict(list)
        for name, lines in blocks.items():
            # Keep each compiler function small enough to optimize.
            for start in range(0, len(lines), 24):
                fn = f'chain_{name}_{start}'
                args = ('m: &mut Moments' if name == 'm' else 'm: &Moments, g: &mut Moments') if rt else (
                    'Moments& m' if name == 'm' else 'const Moments& m, Moments& g')
                helpers.append(('fn ' if rt else 'static void ') + fn + '(' + args + ') {\n    ' +
                               render(lines[start:start+24]) + '\n}')
                call = ('&mut m' if name == 'm' else '&m, &mut g') if rt else ('m' if name == 'm' else 'm, g')
                calls[name].append(f'{fn}({call});')
        values = dict(SLOTS=len(slots), MOMENTS=n, PREP=render(list(expand(prep, rt))), FORWARD=render(forward),
                      BACKWARD=render(backward), ENERGY=render(energy, 8), HELPERS='\n'.join(helpers),
                      FW=render(calls['m'], 8), BW=render(calls['g'], 8))
        if not rt:
            blocked = grouped.block_unrolled(model)
            radial, add, derive = (grouped.radial_blocks(forward, backward, paired=False)
                                   if blocked else ('', '', ''))
            values.update(BLOCKED=int(blocked), RADIAL=radial, ACCUMULATE=add, DERIVE=derive,
                          SINGLE=single)
        for key, value in values.items():
            template = template.replace('@' + key + '@', str(value))
        if suffix:
            entry = "rattle_frame" if rt else "cpp_frame"
            template = template.replace(entry, entry + "_" + suffix)
        (out / ('batch.rt' if rt else 'batch.cpp')).write_text(template)


if __name__ == '__main__':
    generate(load(sys.argv[1]), Path(sys.argv[2]))
