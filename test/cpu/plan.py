"""Check grouped CPU plans and generated FP64 results against straight-line kernels."""
from collections import defaultdict
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src/cpu"))
import generate
import grouped


def audit(terms, n):
    for reverse in (False, True):
        # Reconstruct each sum, including repeated operands and partial sums.
        expected = defaultdict(list)
        for a, b, c, dest in (reversed(terms) if reverse else terms):
            if reverse:
                expected[b].append((dest, a, c))
                expected[a].append((dest, b, c))
            else:
                expected[dest].append((a, b, c))
        actual = defaultdict(list)
        for dst, count, products in grouped.schedule(terms, n, reverse):
            assert 0 < len(dst) <= 4 and len(set(dst)) == len(dst)
            assert 0 < count <= 65535 and len(products) == count*len(dst)
            for a, b, _ in products:
                # Any read from the destination array needs a complete sum.
                for source in ((a,) if reverse else (a, b)):
                    if source in expected:
                        assert len(actual[source]) == len(expected[source])
            for i, op in enumerate(products):
                actual[dst[i % len(dst)]].append(op)
        assert actual == expected


def compare(model, tmp):
    paths = []
    for name in ("grouped", "straight"):
        out = tmp / name
        out.mkdir(exist_ok=True)
        if name == "straight":
            with patch.object(grouped, "eligible", return_value=False), \
                    patch.object(grouped, "block_unrolled", return_value=False):
                generate.generate(model, out, name)
        else:
            assert grouped.eligible(model) or grouped.block_unrolled(model)
            generate.generate(model, out, name)
        paths.append(out / "batch.cpp")
    exe = tmp / "check"
    subprocess.run([os.environ.get("CXX", "g++"), "-std=c++17", "-O3", "-mavx2",
                    "-ffp-contract=off", "-Isrc", "test/cpu/plan.cpp", *paths, "-o", exe], check=True)
    subprocess.run([exe], check=True)


basic = [(i % 3, (i//3) % 4, (i//12) % 4, (i//48) % 4) for i in range(130)]
terms = [(0, 0, 1, 130), (1, 2, -3, 130), (3, 4, 7, 131), (2, 1, 2, 131),
         (6, 6, 5, 700), (130, 131, 2, 1300), (1, 6, -1, 2230), (3, 4, 6, 3500),
         (1, 3, 1, 4000), (1300, 700, 1, 4012), (1300, 131, 3, 4012)]
mapping = [2, 129, 130, 131, 700, 999, 1300, 2230, 3500, 4000, 4012]
model = (basic, terms, mapping, 4200, 3, 8, 2)
assert grouped.eligible(model)
assert grouped.eligible((basic[:128], *model[1:]))
assert grouped.eligible((basic, terms, mapping, 17366, *model[4:]))
assert not grouped.eligible((basic, terms, list(range(2446)), *model[3:]))
assert not grouped.eligible((basic[:127], *model[1:]))
assert not grouped.eligible((basic + basic*6, *model[1:]))
assert not grouped.eligible((basic, terms, mapping, 17367, *model[4:]))
assert not grouped.eligible((basic, [terms[0]]*180070, *model[2:]))
assert not grouped.eligible((basic, [(0, 1, 2**24+1, 130)], *model[2:]))
audit([(0, 0, 1, 130)]*65536, 131)
# Interleaved destinations are legal when all dependencies are complete.
other = [terms[0], terms[2], terms[1], terms[3], *terms[4:]]
with tempfile.TemporaryDirectory() as d:
    for products in (terms, other):
        audit(products, model[3])
        compare((basic, products, *model[2:]), Path(d))
    # Both radial passes end in a partial block. Seed the last index
    # and keep the original sparse destinations to exercise zero rows.
    short = (basic[:46], terms, [2, 45, *mapping[2:]], *model[3:])
    assert grouped.block_unrolled(short) and not grouped.eligible(short)
    assert not grouped.block_unrolled((basic[:45], *short[1:]))
    assert not grouped.block_unrolled((basic[:47], *short[1:]))
    compare(short, Path(d))
    compare((*short[:-1], 1), Path(d))
    compact = (basic, terms[:4], [*range(7), 120, 129, 130, 131], 132, 3, 8, 2)
    assert grouped.block_unrolled(compact) and not grouped.eligible(compact)
    assert grouped.eligible((*compact[:3], 513, *compact[4:]))
    assert grouped.eligible((basic, [terms[0]]*1025, *compact[2:]))
    compare(compact, Path(d))
for path in sys.argv[1:]:
    _, products, _, n, *_ = generate.load(path)
    audit(products, n)
print("Grouped CPU plans passed")
