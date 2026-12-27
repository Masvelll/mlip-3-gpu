#!/usr/bin/env bash
# MLIP is released under the BSD 2-Clause License, see the LICENSE file.
set -euo pipefail
if ! grep -qw avx2 /proc/cpuinfo; then
    echo "Rattle requires an AVX2-capable x86-64 Linux node." >&2
    exit 1
fi
cd "$(dirname "$0")/../.."
kit=${RATTLE_HOME:-build/kit}
lib=$kit/lib
out=${1:?Pass the generated kernel directory}
source_file=${2:-"$out/batch.rt"}
mkdir -p "$out"
crates=(core os access heap global alloc std)
bodies=()
objects=()
for crate in "${crates[@]}"; do
    bodies+=("$lib/$crate.rtb")
    objects+=("$lib/$crate.rto")
done
rattle_step() {
    local step=$1
    shift
    "$kit/bin/rattle" "$step" --crate-name mtp --library-crates core,os,access,heap,global,alloc,std "$@"
}
rattle_step bodies --interface "$lib/core.rti" --codegen-interface "$lib/core.rtc" \
    --interface "$lib/std.rti" --codegen-interface "$lib/std.rtc" \
    --output "$out/mtp.rtb" "$source_file"
rattle_step object -O3 --output "$out/mtp.rto" "$out/mtp.rtb" "${bodies[@]}"
objects+=("$out/mtp.rto")
rattle_step imports --output "$out/imports.o" "${objects[@]}"
"${CC:-cc}" -shared -Wl,-z,nodelete -o "$out/image.so" "$out/imports.o" -pthread -lm -ldl
rattle_step link --unproved --image "$out/image.so" --output "$out/libmtp_rattle.so" "${objects[@]}"
