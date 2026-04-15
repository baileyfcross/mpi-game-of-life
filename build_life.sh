#!/bin/bash
set -euo pipefail

module load xl_r spectrum-mpi cuda

MPI_CC=${MPI_CC:-mpicc}
NVCC=${NVCC:-nvcc}
TARGET=${TARGET:-life}

rm -f life_mpi.o life_cuda.o "$TARGET"

echo "Compiling MPI/C source..."
$MPI_CC -O2 -c life_mpi.c -o life_mpi.o

echo "Compiling CUDA source..."
$NVCC -O2 -c life_cuda.cu -o life_cuda.o

echo "Linking executable..."
$MPI_CC -O2 life_mpi.o life_cuda.o -L${CUDA_HOME:-/usr/local/cuda}/lib64 -lcudart -o "$TARGET"

echo "Build complete: $TARGET"