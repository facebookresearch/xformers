# Copyright (c) Facebook, Inc. and its affiliates. All rights reserved.
#
# This source code is licensed under the BSD license found in the
# LICENSE file in the root directory of this source tree.
import torch
import triton
import triton.language as tl

from xformers.triton.importing import libdevice_find

rsqrt = libdevice_find("rsqrt")

_RMS_SHORT_MAX_N = 512
_RMS_SHORT_MIN_M = 1024


@triton.jit
def _rms_norm_kernel(
    x_ptr,
    h1_ptr,
    w_ptr,
    eps,
    stride,
    N_COLS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    INCLUDE_WEIGHT: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    x_ptr += row * stride
    h1_ptr += row * stride

    if N_COLS <= BLOCK_SIZE:
        cols = tl.arange(0, BLOCK_SIZE)
        mask = cols < N_COLS
        a = tl.load(x_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        rstd = rsqrt((tl.sum(a * a, axis=0) / N_COLS) + eps)
        if INCLUDE_WEIGHT:
            w = tl.load(w_ptr + cols, mask=mask, other=0.0)
            tl.store(h1_ptr + cols, a * rstd * w, mask=mask)
        else:
            tl.store(h1_ptr + cols, a * rstd, mask=mask)
    else:
        _mean = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
        for offset in range(0, N_COLS, BLOCK_SIZE):
            cols = offset + tl.arange(0, BLOCK_SIZE)
            a = tl.load(
                x_ptr + cols, mask=cols < N_COLS, other=0.0, eviction_policy="evict_last"
            ).to(tl.float32)
            _mean += a * a
        rstd = rsqrt((tl.sum(_mean, axis=0) / N_COLS) + eps)
        for offset in range(0, N_COLS, BLOCK_SIZE):
            cols = offset + tl.arange(0, BLOCK_SIZE)
            mask = cols < N_COLS
            a = tl.load(
                x_ptr + cols, mask=mask, other=0.0, eviction_policy="evict_first"
            ).to(tl.float32)
            if INCLUDE_WEIGHT:
                w = tl.load(w_ptr + cols, mask=mask)
                tl.store(h1_ptr + cols, a * rstd * w, mask=mask)
            else:
                tl.store(h1_ptr + cols, a * rstd, mask=mask)


@triton.jit
def _rms_norm_short_rows_kernel(
    x_ptr,
    h1_ptr,
    w_ptr,
    eps,
    stride,
    M,
    N_COLS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    TILE_N: tl.constexpr,
    INCLUDE_WEIGHT: tl.constexpr,
):
    pid_m = tl.program_id(0).to(tl.int64)
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.arange(0, TILE_N)
    col_mask = cols < N_COLS
    mask = (rows[:, None] < M) & col_mask[None, :]
    offsets = rows[:, None] * stride + cols[None, :]

    a = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    rstd = rsqrt((tl.sum(a * a, axis=1) / N_COLS) + eps)
    if INCLUDE_WEIGHT:
        w = tl.load(w_ptr + cols, mask=col_mask, other=0.0)
        tl.store(h1_ptr + offsets, a * rstd[:, None] * w[None, :], mask=mask)
    else:
        tl.store(h1_ptr + offsets, a * rstd[:, None], mask=mask)


@triton.jit
def _rms_norm_add_kernel(
    x_ptr,
    y_ptr,
    h1_ptr,
    w_ptr,
    eps,
    stride,
    N_COLS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    INCLUDE_WEIGHT: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    x_ptr += row * stride
    y_ptr += row * stride
    h1_ptr += row * stride

    if N_COLS <= BLOCK_SIZE:
        cols = tl.arange(0, BLOCK_SIZE)
        mask = cols < N_COLS
        ax = tl.load(x_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        ay = tl.load(y_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        a = ax + ay
        tl.store(x_ptr + cols, a, mask=mask)
        rstd = rsqrt((tl.sum(a * a, axis=0) / N_COLS) + eps)
        if INCLUDE_WEIGHT:
            w = tl.load(w_ptr + cols, mask=mask, other=0.0)
            tl.store(h1_ptr + cols, a * rstd * w, mask=mask)
        else:
            tl.store(h1_ptr + cols, a * rstd, mask=mask)
    else:
        _mean = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
        for offset in range(0, N_COLS, BLOCK_SIZE):
            cols = offset + tl.arange(0, BLOCK_SIZE)
            mask = cols < N_COLS
            ax = tl.load(
                x_ptr + cols, mask=mask, other=0.0, eviction_policy="evict_last"
            ).to(tl.float32)
            ay = tl.load(
                y_ptr + cols, mask=mask, other=0.0, eviction_policy="evict_first"
            ).to(tl.float32)
            a = ax + ay
            tl.store(x_ptr + cols, a, mask=mask)
            _mean += a * a
        rstd = rsqrt((tl.sum(_mean, axis=0) / N_COLS) + eps)
        for offset in range(0, N_COLS, BLOCK_SIZE):
            cols = offset + tl.arange(0, BLOCK_SIZE)
            mask = cols < N_COLS
            a = tl.load(
                x_ptr + cols, mask=mask, other=0.0, eviction_policy="evict_first"
            ).to(tl.float32)
            if INCLUDE_WEIGHT:
                w = tl.load(w_ptr + cols, mask=mask)
                tl.store(h1_ptr + cols, a * rstd * w, mask=mask)
            else:
                tl.store(h1_ptr + cols, a * rstd, mask=mask)


@triton.jit
def _rms_norm_add_short_rows_kernel(
    x_ptr,
    y_ptr,
    h1_ptr,
    w_ptr,
    eps,
    stride,
    M,
    N_COLS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    TILE_N: tl.constexpr,
    INCLUDE_WEIGHT: tl.constexpr,
):
    pid_m = tl.program_id(0).to(tl.int64)
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.arange(0, TILE_N)
    col_mask = cols < N_COLS
    mask = (rows[:, None] < M) & col_mask[None, :]
    offsets = rows[:, None] * stride + cols[None, :]

    ax = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    ay = tl.load(y_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    a = ax + ay
    tl.store(x_ptr + offsets, a, mask=mask)
    rstd = rsqrt((tl.sum(a * a, axis=1) / N_COLS) + eps)
    if INCLUDE_WEIGHT:
        w = tl.load(w_ptr + cols, mask=col_mask, other=0.0)
        tl.store(h1_ptr + offsets, a * rstd[:, None] * w[None, :], mask=mask)
    else:
        tl.store(h1_ptr + offsets, a * rstd[:, None], mask=mask)


def _rms_norm_forward(x, attn_norm_weights, eps):
    if not x.is_contiguous():
        raise ValueError("data must be contiguous")
    if attn_norm_weights is not None:
        if not attn_norm_weights.is_contiguous():
            raise ValueError("weights must be contiguous")
    out = torch.empty_like(x)
    x_arg = x.reshape(-1, x.shape[-1])
    M, N = x_arg.shape
    with torch.cuda.device(x.device):
        if N <= _RMS_SHORT_MAX_N and M >= _RMS_SHORT_MIN_M:
            tile_n = max(16, triton.next_power_of_2(N))
            block_m = max(1, 2048 // tile_n)
            _rms_norm_short_rows_kernel[(triton.cdiv(M, block_m),)](
                x_arg,
                out,
                attn_norm_weights,
                eps,
                x_arg.stride(0),
                M,
                N,
                BLOCK_M=block_m,
                TILE_N=tile_n,
                num_warps=4,
                INCLUDE_WEIGHT=attn_norm_weights is not None,
            )
            return out
        # Less than 64KB per feature: enqueue fused kernel
        MAX_FUSED_SIZE = 65536 // x.element_size()
        BLOCK_SIZE = min(MAX_FUSED_SIZE, triton.next_power_of_2(N))
        BLOCK_SIZE = max(BLOCK_SIZE, 128)
        BLOCK_SIZE = min(BLOCK_SIZE, 8192)
        # heuristics for number of warps
        num_warps = min(max(BLOCK_SIZE // 256, 1), 8)
        _rms_norm_kernel[(M,)](
            x_arg,
            out,
            attn_norm_weights,
            eps,
            x_arg.stride(0),
            N,
            BLOCK_SIZE=BLOCK_SIZE,
            num_warps=num_warps,
            INCLUDE_WEIGHT=attn_norm_weights is not None,
        )
    return out


def _rms_norm_add_forward(x, y, attn_norm_weights, eps):
    # x, y contiguous of same shape [..., n]
    # output of same shape, normed over the last dim.
    if not x.is_contiguous():
        raise ValueError("x must be contiguous")
    if not y.is_contiguous():
        raise ValueError("y must be contiguous")
    if attn_norm_weights is not None:
        if not attn_norm_weights.is_contiguous():
            raise ValueError("weights must be contiguous")
    out = torch.empty_like(x)
    x_arg = x.reshape(-1, x.shape[-1])
    y_arg = y.reshape(-1, x.shape[-1])
    M, N = x_arg.shape
    with torch.cuda.device(x.device):
        if N <= _RMS_SHORT_MAX_N and M >= _RMS_SHORT_MIN_M:
            tile_n = max(16, triton.next_power_of_2(N))
            block_m = max(1, 2048 // tile_n)
            _rms_norm_add_short_rows_kernel[(triton.cdiv(M, block_m),)](
                x_arg,
                y_arg,
                out,
                attn_norm_weights,
                eps,
                x_arg.stride(0),
                M,
                N,
                BLOCK_M=block_m,
                TILE_N=tile_n,
                num_warps=4,
                INCLUDE_WEIGHT=attn_norm_weights is not None,
            )
            return out
        # Less than 64KB per feature: enqueue fused kernel
        MAX_FUSED_SIZE = 65536 // x.element_size()
        BLOCK_SIZE = min(MAX_FUSED_SIZE, triton.next_power_of_2(N))
        BLOCK_SIZE = max(BLOCK_SIZE, 128)
        BLOCK_SIZE = min(BLOCK_SIZE, 8192)
        # heuristics for number of warps
        num_warps = min(max(BLOCK_SIZE // 256, 1), 8)
        _rms_norm_add_kernel[(M,)](
            x_arg,
            y_arg,
            out,
            attn_norm_weights,
            eps,
            x_arg.stride(0),
            N,
            BLOCK_SIZE=BLOCK_SIZE,
            num_warps=num_warps,
            INCLUDE_WEIGHT=attn_norm_weights is not None,
        )
    return out
