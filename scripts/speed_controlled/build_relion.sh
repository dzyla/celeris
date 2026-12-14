#!/bin/bash
# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

# RELION 5.0.1, CUDA 12.8 (conda), gcc 13.4 (conda), Open MPI 5.0.8 (conda), sm_120, no GUI
set -e
B="${B:-$(cd "$(dirname "$0")" && pwd)}"   # the run directory
export PATH=$B/env_build/bin:$PATH
export CC=$B/env_build/bin/x86_64-conda-linux-gnu-gcc CXX=$B/env_build/bin/x86_64-conda-linux-gnu-g++
export CUDAHOSTCXX=$CXX
mkdir -p $B/relion_src/relion-5.0.1/build && cd $B/relion_src/relion-5.0.1/build
cmake .. -DCMAKE_BUILD_TYPE=Release -DCUDA=ON -DCUDA_ARCH=120 -DGUI=OFF \
  -DCMAKE_INSTALL_PREFIX=$B/relion5 -DCUDA_TOOLKIT_ROOT_DIR=$B/cuda_root \
  -DCMAKE_PREFIX_PATH=$B/env_build -DMPI_C_COMPILER=$B/env_build/bin/mpicc -DMPI_CXX_COMPILER=$B/env_build/bin/mpicxx \
  -DPYTHON_EXE_PATH=$B/env_py/bin/python -DTORCH_HOME_PATH=$B/torch_home -DFETCH_WEIGHTS=ON
make -j 24
make install
