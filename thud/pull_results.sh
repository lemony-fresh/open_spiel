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
# Pulls a rented machine's results home (thud/PLAN.md #plan-machine-switch, H6), so that the
# Elo refit, the chart and the reports run here as now: every SECONDS rsync copies each PATH
# from SOURCE into DEST — new and changed files only, never deleting anything here.
#
#   thud/pull_results.sh SOURCE DEST PATH... [--every SECONDS] [--once] [--final] [--with-buffer]
#
# SOURCE: HOST:FOLDER over ssh (e.g. gpu:thud-runs, the host in ~/.ssh/config, H8) or a local
# folder (the test's). DEST: a folder here (e.g. ~/thud-gpu). PATH: relative to SOURCE (e.g.
# runR8 runR8_eval stage1_matches), kept below DEST as it is below SOURCE. Left out: the
# replay buffer (replay_buffer.data, ~0.7 GB; --with-buffer pulls it too) and temporary files
# (*.tmp, the trainer's crash-safe saving). rsync writes each file under a temporary name and
# renames it, so DEST never holds a half-copied file under its real name.
#   (default)  a pass every SECONDS (default 600) until DEST/pull.stop exists; a failed pass
#              (the machine unreachable) is logged and retried at the next;
#   --once     one pass;
#   --final    the step before terminating the machine, once its programs have stopped: a
#              pass comparing every file's checksum (not only size and time), then a dry run
#              that must find nothing left to copy — exit 0 only then.
# Logs to DEST/pull.log.
set -uo pipefail
usage() { sed -n 15,33p "$0" >&2; exit 2; }
src= dest= every=600 mode=loop buffer=0
paths=()
while [ $# -gt 0 ]; do
  case $1 in
    --every) every=${2:-}; shift ;;
    --once) mode=once ;;
    --final) mode=final ;;
    --with-buffer) buffer=1 ;;
    -*) usage ;;
    *) if [ -z "$src" ]; then src=$1; elif [ -z "$dest" ]; then dest=$1; else paths+=("$1"); fi ;;
  esac
  shift
done
[ -n "$src" ] && [ -n "$dest" ] && [ ${#paths[@]} -gt 0 ] || usage
[[ $every =~ ^[0-9]+$ ]] && [ "$every" -gt 0 ] || usage
mkdir -p "$dest" && dest=$(cd "$dest" && pwd) || exit 2
log() { echo "$(date '+%F %T') pull: $*" >> "$dest/pull.log"; echo "pull: $*"; }

options=(-a --relative --partial-dir=.rsync-partial --exclude='*.tmp' --exclude=.rsync-partial
         -e "ssh -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=30")
[ "$buffer" -eq 1 ] || options+=(--exclude=replay_buffer.data)
sources=()
for p in "${paths[@]}"; do sources+=("$src/./$p"); done

# One pass; EXTRA: more rsync options. Prints the files it copied, one a line.
pass() { rsync "${options[@]}" "$@" --out-format='%n' "${sources[@]}" "$dest/" | { grep -v '/$' || true; }; }

case $mode in
  once)
    copied=$(pass) || { log "the pass FAILED"; exit 1; }
    log "a pass: $(grep -c . <<< "$copied") files" ;;
  final)
    copied=$(pass --checksum) || { log "final: the checksum pass FAILED"; exit 1; }
    log "final: the checksum pass copied $(grep -c . <<< "$copied") files"
    itemized=$(rsync "${options[@]}" --checksum --dry-run --itemize-changes "${sources[@]}" "$dest/") ||
      { log "final: the verifying dry run FAILED"; exit 1; }
    left=$(grep -v '^\.d' <<< "$itemized" | grep . || true)
    if [ -n "$left" ]; then
      log "final: NOT verified, still different: $(head -5 <<< "$left" | tr '\n' ' ')"
      exit 1
    fi
    log "final: verified — every file here matches SOURCE's checksums"
    ;;
  loop)
    log "every $every s from $src: ${paths[*]} (stop: touch $dest/pull.stop)"
    while [ ! -e "$dest/pull.stop" ]; do
      if copied=$(pass); then
        n=$(grep -c . <<< "$copied")
        [ "$n" -gt 0 ] && log "a pass: $n files"
      else
        log "a pass FAILED: retrying in $every s"
      fi
      for ((i = 0; i < every; i++)); do [ -e "$dest/pull.stop" ] && break; sleep 1; done
    done
    log "stopped (pull.stop)" ;;
esac
