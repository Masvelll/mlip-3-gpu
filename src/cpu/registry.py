# MLIP is released under the BSD 2-Clause License, see the LICENSE file.
"""Generate one portable graph registry and independent AVX2 kernel sources."""
import hashlib
import os
from pathlib import Path
import re
import sys

from generate import generate, load
import grouped


def entries(manifests):
    for manifest in manifests:
        for line in manifest.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            model = Path(os.path.normpath((manifest.parent / line).absolute()))
            if not re.fullmatch(r'[a-zA-Z0-9._/+\-]+', str(model)):
                raise ValueError(f'Unsupported make dependency path: {model}')
            yield model


def registry(manifests, directory, rattle):
    directory.mkdir(parents=True, exist_ok=True)
    sources = list(entries(manifests))
    if not sources:
        raise ValueError('CPU model list is empty')
    declarations = ['#include "registry.h"', 'namespace mlip_cpu {']
    rows = {}
    for model in sources:
        graph = load(model)
        basic, terms, mapping, n, k, r, _ = graph
        # The suffix disambiguates C symbols. At runtime compare complete index
        # tables, including order and integer coefficients, never just a hash.
        # One kernel serves every species count of a graph.
        name = hashlib.sha256(repr(graph[:-1]).encode()).hexdigest()[:32]
        if name in rows:
            continue
        out = directory / name
        out.mkdir(exist_ok=True)
        generate(graph, out, name)
        declarations += [f'namespace g{name} {{', f'#include "{name}/graph.h"', '}',
                         f'extern "C" Kernel cpp_frame_{name};']
        module = 'nullptr, nullptr'
        if rattle:
            path = (out / 'libmtp_rattle.so').resolve()
            if not re.fullmatch(r'[a-zA-Z0-9._/+\-]+', str(path)):
                raise ValueError(f'Unsupported Rattle module path: {path}')
            module = f'"{path}", "rattle_frame_{name}"'
        rows[name] = (f'    {{{n},{k},{r},{len(basic)},{len(terms)},{len(mapping)},'
                      f'g{name}::basic,g{name}::terms,g{name}::mapping,cpp_frame_{name},{module},{str(grouped.eligible(graph)).lower()}}},')
        print(f'CPU graph {name} for {model} ({n} moments)')
    declarations += ['const Graph graphs[] = {', *rows.values(), '};',
                     'const size_t graph_count = sizeof(graphs)/sizeof(graphs[0]);', '}']
    (directory / 'registry.cpp').write_text('\n'.join(declarations) + '\n')
    # Publish last, so a failed update is retried by make.
    temp = directory / 'registry.tmp'
    paths = list(dict.fromkeys(map(str, sources)))
    # Like -MP for compiler dependencies, let make refresh the manifest
    # after a listed potential is renamed or removed. load() still rejects
    # missing files that the new manifest actually references.
    temp.write_text('CPU_GRAPHS := ' + ' '.join(rows) + '\n' +
                    '$(CPU_DIR)/registry.mk: ' + ' '.join(paths) + '\n' +
                    ''.join(path + ':\n' for path in paths))
    temp.replace(directory / 'registry.mk')


if __name__ == '__main__':
    # The first argument lists one or more model lists.
    registry([Path(m) for m in sys.argv[1].split()], Path(sys.argv[2]), bool(sys.argv[3]))
