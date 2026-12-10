#!/usr/bin/env bash
# fetch_assets.sh [model] [vllm] [node] [qwen-code] : download and check what the solver pipeline needs on a new
#   machine (default: all four), into $SOLVER_HOME and $AGENTS (see lib.sh). Each part is skipped when its target
#   exists, and checked either way. Network goes through the login shell's proxy; nothing here holds a credential.
#     model      Qwen/Qwen3.8-27B at revision 37561816e66b5b9153b1b64c10968c18c1e6f4a0 (BF16, 18 safetensors,
#                55.6 GB) -> $SOLVER_HOME/models/Qwen3.8-27B. Needs `hf` (huggingface_hub) and a login that can read it.
#     vllm       docker://vllm/vllm-openai-rocm@sha256:14f6a575... (tag v0.32.0, pushed 2026-10-18; the 2026-11-23
#                pull by tag got this image) -> $SOLVER_HOME/images/vllm-openai-rocm-v0.32.0.sif (11 GB)
#     node       Node.js 26.12.1 (sha256 from nodejs.org's SHASUMS256.txt) -> $AGENTS/node-v26.12.1, and a copy
#                node-v26.12.1-rpath whose bin/node has rpath /opt/agent/lib-bookworm (patchelf 0.18.0) next to
#                $AGENTS/lib-bookworm/libatomic.so.1 from Debian bookworm's libatomic1 12.2.0-14+deb12u1: slim task
#                images have no libatomic, and only node may load it (no LD_LIBRARY_PATH for the solver's commands).
#     qwen-code  Qwen Code 0.28.4 by `npm ci` from scripts/solver/qwen-code/package-lock.json -> $AGENTS/qwen-code
set -euo pipefail
source "$(dirname "$0")/lib.sh"
HERE=$(cd "$(dirname "$0")" && pwd)
parts=("$@"); [ ${#parts[@]} -gt 0 ] || parts=(model vllm node qwen-code)

MODEL_REPO=Qwen/Qwen3.8-27B MODEL_REV=37561816e66b5b9153b1b64c10968c18c1e6f4a0
VLLM_REF=docker://vllm/vllm-openai-rocm@sha256:14f6a575e1fb0a580b0f633c09e06f648709d60405b85f6a7ff3f80d49f39905
NODE_URL=https://nodejs.org/dist/v26.12.1/node-v26.12.1-linux-x64.tar.xz
NODE_SHA=6170b2d474e1c626f43cff3adc118df9fe3b573258a4fc3d850c8dbc6b079bbd
PATCHELF_URL=https://github.com/NixOS/patchelf/releases/download/0.18.0/patchelf-0.18.0-x86_64.tar.gz
PATCHELF_SHA=ce84f2447fb7a8679e58bc54a20dc2b01b37b5802e12c57eece772a6f14bf3f0
LIBATOMIC_URL=https://deb.debian.org/debian/pool/main/g/gcc-12/libatomic1_12.2.0-14+deb12u1_amd64.deb
LIBATOMIC_DEB_SHA=fbd4e154a6b444229ea002cc209df099209c0adc09102e5fd21239a3d2b55e2d
LIBATOMIC_SO_SHA=107ab9f7661a1c47cddfb5cd1def99ec537a50a9a537fbe38cdde1b34b8ba280

DL=$(mktemp -d "/tmp/phibench-fetch-$(id -u)-XXXXXX"); trap 'rm -rf "$DL"' EXIT
get() {  # URL SHA256 -> path of the checked download
  local f="$DL/$(basename "$1")"
  bash -lc 'curl -fsSL -o "$1" "$2"' _ "$f" "$1" || { echo "error: download failed: $1" >&2; exit 1; }
  echo "$2  $f" | sha256sum -c --quiet - >&2 || { echo "error: sha256 mismatch for $1" >&2; exit 1; }
  printf '%s\n' "$f"; }
check_sha() { echo "$2  $1" | sha256sum -c --quiet - || { echo "error: sha256 mismatch for $1" >&2; exit 1; }; }

fetch_model() {
  local d=$SOLVER_HOME/models/Qwen3.8-27B
  if [ ! -e "$d/model.safetensors.index.json" ]; then
    ts "model: $MODEL_REPO@$MODEL_REV -> $d"
    mkdir -p "$d"
    bash -lc 'hf download "$1" --revision "$2" --local-dir "$3"' _ "$MODEL_REPO" "$MODEL_REV" "$d"
  fi
  local n; n=$(ls "$d"/model-*-of-00018.safetensors 2>/dev/null | wc -l)
  [ "$n" -eq 18 ] || { echo "error: $d has $n of 18 safetensors files" >&2; exit 1; }
  ts "model: 18 safetensors in $d"; }

fetch_vllm() {
  local sif=$SOLVER_HOME/images/vllm-openai-rocm-v0.32.0.sif
  mkdir -p "$SOLVER_HOME/images"
  if [ ! -e "$sif" ]; then
    ts "vllm: $VLLM_REF -> $sif"
    bash -lc 'apptainer pull "$1" "$2"' _ "$sif" "$VLLM_REF" > "$sif.pull.log" 2>&1 || {
      echo "error: pull failed, see $sif.pull.log" >&2; exit 1; }
    echo "$VLLM_REF" > "$sif.source"
  fi
  apptainer exec "$sif" python3 -c 'import vllm; assert vllm.__version__.startswith("0.32.0"), vllm.__version__' \
    || { echo "error: $sif does not hold vLLM 0.32.0" >&2; exit 1; }
  ts "vllm: $sif holds vLLM 0.32.0"; }

fetch_node() {
  mkdir -p "$AGENTS"
  if [ ! -x "$AGENTS/node-v26.12.1/bin/node" ]; then
    ts "node: $NODE_URL"
    tar -C "$DL" -xJf "$(get "$NODE_URL" "$NODE_SHA")"
    mv "$DL/node-v26.12.1-linux-x64" "$AGENTS/node-v26.12.1"
  fi
  if [ ! -e "$AGENTS/lib-bookworm/libatomic.so.1" ]; then
    ts "libatomic: $LIBATOMIC_URL"
    mkdir -p "$DL/deb" "$AGENTS/lib-bookworm"
    dpkg-deb -x "$(get "$LIBATOMIC_URL" "$LIBATOMIC_DEB_SHA")" "$DL/deb"
    cp -L "$DL/deb/usr/lib/x86_64-linux-gnu/libatomic.so.1" "$AGENTS/lib-bookworm/libatomic.so.1"
  fi
  check_sha "$AGENTS/lib-bookworm/libatomic.so.1" "$LIBATOMIC_SO_SHA"
  if [ ! -x "$AGENTS/node-v26.12.1-rpath/bin/node" ]; then
    ts "node: rpath copy"
    tar -C "$DL" -xzf "$(get "$PATCHELF_URL" "$PATCHELF_SHA")" ./bin/patchelf
    cp -a "$AGENTS/node-v26.12.1" "$DL/node-rpath"
    "$DL/bin/patchelf" --set-rpath /opt/agent/lib-bookworm "$DL/node-rpath/bin/node"
    mv "$DL/node-rpath" "$AGENTS/node-v26.12.1-rpath"
  fi
  readelf -d "$AGENTS/node-v26.12.1-rpath/bin/node" | grep -q 'RUNPATH.*\[/opt/agent/lib-bookworm\]' \
    || { echo "error: $AGENTS/node-v26.12.1-rpath/bin/node has no rpath /opt/agent/lib-bookworm" >&2; exit 1; }
  [ "$("$AGENTS/node-v26.12.1/bin/node" --version)" = v26.12.1 ] || { echo "error: node is not v26.12.1" >&2; exit 1; }
  ts "node: v26.12.1 and its rpath copy in $AGENTS"; }

fetch_qwen_code() {
  local d=$AGENTS/qwen-code
  if [ ! -e "$d/node_modules/@qwen-code/qwen-code/package.json" ]; then
    [ -x "$AGENTS/node-v26.12.1/bin/node" ] || { echo "error: fetch node first" >&2; exit 1; }
    ts "qwen-code: npm ci -> $d"
    mkdir -p "$d"; cp "$HERE/qwen-code/package.json" "$HERE/qwen-code/package-lock.json" "$d/"
    bash -lc 'cd "$1" && PATH="$2:$PATH" npm ci --no-audit --no-fund' _ "$d" "$AGENTS/node-v26.12.1/bin"
  fi
  cmp -s "$HERE/qwen-code/package-lock.json" "$d/package-lock.json" \
    || { echo "error: $d/package-lock.json differs from scripts/solver/qwen-code/package-lock.json" >&2; exit 1; }
  local v; v=$(python3 -I -c 'import json,sys;print(json.load(open(sys.argv[1]))["version"])' "$d/node_modules/@qwen-code/qwen-code/package.json")
  [ "$v" = 0.28.4 ] || { echo "error: qwen-code is $v, not 0.28.4" >&2; exit 1; }
  ts "qwen-code: 0.28.4 in $d"; }

for p in "${parts[@]}"; do
  case $p in
    model) fetch_model ;; vllm) fetch_vllm ;; node) fetch_node ;; qwen-code) fetch_qwen_code ;;
    *) echo "error: unknown part $p (model, vllm, node, qwen-code)" >&2; exit 2 ;;
  esac
done
ts "assets ready"
