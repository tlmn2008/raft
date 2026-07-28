#!/bin/bash
# CoreX build environment for raft migration
. /etc/profile.d/corex.sh
. /root/.config/corex-migration/secrets.env 2>/dev/null
export CUDA_VISIBLE_DEVICES=1
export GIT_AUTHOR_NAME=corex-migration GIT_AUTHOR_EMAIL=corex-migration@local
export GIT_COMMITTER_NAME=corex-migration GIT_COMMITTER_EMAIL=corex-migration@local
# Prefer workspace cmake 4.4 (with ported ILUVATAR modules) over corex cmake 3.31
export PATH="/home/repos/_corex_toolchain/cmake/bin:$PATH"
export CMAKE=/home/repos/_corex_toolchain/cmake/bin/cmake
export CTEST=/home/repos/_corex_toolchain/cmake/bin/ctest
# OpenMP: corex clang has no bundled libomp/omp.h; use system libomp-dev (llvm-18)
export CPATH="/usr/lib/llvm-18/lib/clang/18/include:${CPATH:-}"
export LIBRARY_PATH="/usr/lib/llvm-18/lib:${LIBRARY_PATH:-}"
export LD_LIBRARY_PATH="/usr/lib/llvm-18/lib:${LD_LIBRARY_PATH:-}"
