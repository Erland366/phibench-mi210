#!/usr/bin/env bash
# build_image.sh DEF SIF : apptainer build --fakeroot of one task image, with an empty folder bound at /tmp.
#   A fakeroot build sees the host's /tmp, and the task Dockerfiles' anti-leak checks (`find / -xdev`) then fail on
#   other users' files there (2026-11-25). Refuses to replace an existing SIF. Log: SIF.build.log.
set -euo pipefail
source "$(dirname "$0")/lib.sh"
DEF=$(realpath "$1") SIF=$2
[ ! -e "$SIF" ] || { echo "error: $SIF exists; remove it first to rebuild" >&2; exit 4; }
BT=$(mktemp -d "/tmp/phibench-build-tmp-$(id -u)-XXXXXX")
trap 'rm -rf "$BT"' EXIT
ts "build $SIF from $DEF"
apptainer build --fakeroot --bind "$BT:/tmp" "$SIF" "$DEF" > "$SIF.build.log" 2>&1 || {
  echo "error: build failed, see $SIF.build.log" >&2; exit 1; }
sha256sum "$SIF" | tee "$SIF.sha256"
