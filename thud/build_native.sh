#!/bin/bash
# Copyright 2026 The Thud-on-OpenSpiel authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# Builds OpenSpiel's library and some of our programs for this machine's own CPU into
# build-native/, beside build-shared/'s generic build (thud/PLAN.md #plan-machine-switch,
# H11): the compiler may then use every instruction the CPU has (on the GH200's Neoverse V2,
# SVE2, which no generic ARMv8 build uses). The speed test's part native
# (thud/gpu_speed_test.sh) compares the two; a run switches only on its result.
#
#   thud/build_native.sh [PROGRAM ...]     # default: az_search_cost
#
# CPU_FLAGS: the flags (default -mcpu=native, which clang supports on ARM and x86 alike);
# NATIVE_DIR: the folder (default build-native/). Configured as build-shared/ is
# (thud/setup_machine.sh, step 4) plus CMAKE_CXX_FLAGS, always without OpenSpiel's LibTorch
# parts (the library is the same without them, 2026-12-15); our programs by thud/programs.mk
# with LIB and CPU_FLAGS. Compile jobs by the memory available, at most the cores.
set -uo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
cd "$repo"
export PATH="$repo/venv/bin:$PATH"
flags=${CPU_FLAGS:--mcpu=native}
dir=${NATIVE_DIR:-$repo/build-native}
programs=("$@")
[ ${#programs[@]} -gt 0 ] || programs=(az_search_cost)
available_mb=$(awk '/^MemAvailable:/ {print int($2 / 1024)}' /proc/meminfo)
jobs=$(( available_mb / 1536 ))
[ "$jobs" -gt "$(nproc)" ] && jobs=$(nproc)
[ "$jobs" -lt 1 ] && jobs=1
echo "build_native: $flags into $dir ($jobs jobs)"
mkdir -p "$dir"
if [ ! -f "$dir/Makefile" ]; then
  (cd "$dir" && BUILD_SHARED_LIB=ON BUILD_TYPE=Release OPEN_SPIEL_BUILD_WITH_LIBTORCH=OFF \
    OPEN_SPIEL_BUILD_WITH_LIBNOP=ON CXX=clang++ cmake -DPython3_EXECUTABLE="$(which python3)" \
    -DCMAKE_CXX_COMPILER=clang++ -DCMAKE_CXX_FLAGS="$flags" "$repo/open_spiel" > cmake.log 2>&1) ||
    { tail -20 "$dir/cmake.log" >&2; echo "build_native: cmake FAILED" >&2; exit 1; }
fi
grep -q -- "CMAKE_CXX_FLAGS:STRING=$flags\$" "$dir/CMakeCache.txt" ||
  { echo "build_native: $dir was configured with other flags (remove it to start again)" >&2; exit 1; }
nice -n 19 make -C "$dir" -j"$jobs" -s open_spiel > "$dir/make.log" 2>&1 ||
  { tail -20 "$dir/make.log" >&2; echo "build_native: make open_spiel FAILED" >&2; exit 1; }
targets=()
for p in "${programs[@]}"; do targets+=("$dir/$p"); done
nice -n 19 make -f thud/programs.mk -j"$jobs" -s LIB="$dir" CPU_FLAGS="$flags" "${targets[@]}" ||
  { echo "build_native: our programs FAILED" >&2; exit 1; }
echo "build_native: done: ${targets[*]}"
