# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU (triton-cpu) variants of the FLA/GDN triton kernels.

These mirror the GPU kernels in the parent ``ops`` package but carry
CPU-specific autotuning (``num_cpu_threads``) and block-size heuristics, and
are free to diverge from the GPU versions (CPU-specific optimizations) without
touching the shared kernels. Selected by ``chunk.py`` when triton-cpu is the
active backend on CPU.
"""
