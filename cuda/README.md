# CUDA Kernels (`sm_120`)

This directory contains 15 standalone CUDA C++ kernels for high-throughput batch square packing relaxation, cavity forging, parallel tempering, and end-zone melting.

Compiled executables (`cuda/gpu_*`) are gitignored. Build any kernel locally with:

```bash
nvcc -O3 -arch=sm_120 -use_fast_math cuda/<kernel>.cu -o cuda/<kernel>
```

If your host compiler/glibc requires a CUDA compatibility include directory, set `CUDA_COMPAT_INCLUDE` in `.env` and pass `-I"$CUDA_COMPAT_INCLUDE"`.

To restrict execution to a specific GPU, set `CUDA_VISIBLE_DEVICES=0` in `.env` (some kernels also enforce a device-name substring check via `prop.name`).
