#!/usr/bin/env bash
set -eu
# Build a process-local Python overlay using the project's matched Ascend source and installed kernels.
repo=$(cd "$(dirname "$0")/.." && pwd)
dest=$1
native=/vllm-workspace/vllm-ascend/vllm_ascend
mkdir -p "$dest"
cp -r "$repo/upstream/vllm-ascend/vllm_ascend" "$dest/"
cp "$native/"*.so "$dest/vllm_ascend/"
mkdir -p "$dest/vllm_ascend/_cann_ops_custom"
cp -r "$native/_cann_ops_custom/vendors" "$dest/vllm_ascend/_cann_ops_custom/"
