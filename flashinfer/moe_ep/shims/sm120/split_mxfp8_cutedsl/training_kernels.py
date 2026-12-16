"""SM120 Triton MXFP8 quantization, SwiGLU backward, and grouped MXFP8 GEMM kernels."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from .weights import FP8_DTYPE, SCALE_BLOCK, round_up


# ---------------------------------------------------------------------------
# 1. Row-wise 2D MXFP8 quantization: [M, K] -> q[M, K_out], sf[M, K_out // 32]
# ---------------------------------------------------------------------------


@triton.jit
def _quantize_2d_mxfp8_kernel(
    X_ptr,
    Q_ptr,
    SF_ptr,
    M,
    K,
    stride_xm,
    stride_xk,
    stride_qm,
    stride_sfb,
    K_OUT: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCKS_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_kb = tl.program_id(1)

    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    row_valid = rows < M

    kb_base = pid_kb * BLOCKS_K
    k_blks = kb_base + tl.arange(0, BLOCKS_K)
    sf_cols: tl.constexpr = K_OUT // 32
    kb_in_out = k_blks < sf_cols

    cols = kb_base * 32 + tl.arange(0, BLOCKS_K * 32)
    col_valid = cols < K

    x_ptrs = (
        X_ptr
        + rows[:, None].to(tl.int64) * stride_xm
        + cols[None, :].to(tl.int64) * stride_xk
    )
    x = tl.load(x_ptrs, mask=row_valid[:, None] & col_valid[None, :], other=0.0).to(
        tl.float32
    )
    x_grp = tl.reshape(x, [BLOCK_M, BLOCKS_K, 32])

    amax = tl.maximum(tl.max(tl.abs(x_grp), axis=2), 1.0e-4)
    scale = amax / 448.0
    scale_bits = scale.to(tl.uint32, bitcast=True)
    exp = ((scale_bits >> 23) & 0xFF) + ((scale_bits & 0x7FFFFF) != 0).to(tl.uint32)
    exp = tl.minimum(tl.maximum(exp, 1), 254)
    rounded_scale = (exp << 23).to(tl.float32, bitcast=True)

    active = row_valid[:, None] & ((k_blks * 32)[None, :] < K)
    q_grp = tl.where(
        active[:, :, None],
        x_grp * (1.0 / rounded_scale)[:, :, None],
        0.0,
    )
    q_flat = tl.reshape(q_grp, [BLOCK_M, BLOCKS_K * 32]).to(tl.float8e4nv)

    q_ptrs = (
        Q_ptr
        + rows[:, None].to(tl.int64) * stride_qm
        + cols[None, :].to(tl.int64)
    )
    tl.store(q_ptrs, q_flat, mask=row_valid[:, None] & (cols[None, :] < K_OUT))

    exp_u8 = tl.where(active, exp, 127).to(tl.uint8)
    sf_ptrs = (
        SF_ptr
        + rows[:, None].to(tl.int64) * stride_sfb
        + k_blks[None, :].to(tl.int64)
    )
    tl.store(sf_ptrs, exp_u8, mask=row_valid[:, None] & kb_in_out[None, :])


def quantize_2d_mxfp8(
    x: torch.Tensor,
    *,
    pad_cols_to_128: bool = False,
    out_q: torch.Tensor | None = None,
    out_sf: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize 2D tensor ``[M, K]`` along ``K`` into linear E4M3 + uint8 E8M0."""
    if x.ndim != 2:
        raise ValueError(f"expected 2D tensor, got {tuple(x.shape)}")
    m, k = x.shape
    if k % SCALE_BLOCK != 0:
        raise ValueError(f"K ({k}) must be divisible by {SCALE_BLOCK}")
    k_out = round_up(k, 128) if pad_cols_to_128 else k
    sf_cols = k_out // SCALE_BLOCK

    if out_q is None:
        out_q = torch.empty((m, k_out), dtype=FP8_DTYPE, device=x.device)
    if out_sf is None:
        out_sf = torch.empty((m, sf_cols), dtype=torch.uint8, device=x.device)
    if m == 0:
        return out_q, out_sf

    block_m = 16
    blocks_k = 4
    grid = (triton.cdiv(m, block_m), triton.cdiv(sf_cols, blocks_k))
    _quantize_2d_mxfp8_kernel[grid](
        x,
        out_q,
        out_sf,
        m,
        k,
        x.stride(0),
        x.stride(1),
        out_q.stride(0),
        out_sf.stride(0),
        K_OUT=k_out,
        BLOCK_M=block_m,
        BLOCKS_K=blocks_k,
        num_warps=4,
    )
    return out_q, out_sf


# ---------------------------------------------------------------------------
# 2. 3D Weight Row-wise & Transpose-Col-wise MXFP8 Quantization
# ---------------------------------------------------------------------------


@triton.jit
def _quantize_3d_rowwise_mxfp8_kernel(
    W_ptr,
    Q_ptr,
    SF_ptr,
    stride_we,
    stride_wr,
    stride_wc,
    R,
    C,
    C_OUT: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCKS_C: tl.constexpr,
):
    pid_r = tl.program_id(0)
    pid_cb = tl.program_id(1)
    pid_e = tl.program_id(2)

    rows = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
    row_valid = rows < R

    cb_base = pid_cb * BLOCKS_C
    c_blks = cb_base + tl.arange(0, BLOCKS_C)
    sf_cols: tl.constexpr = C_OUT // 32
    cb_in_out = c_blks < sf_cols

    cols = cb_base * 32 + tl.arange(0, BLOCKS_C * 32)
    col_valid = cols < C

    w_ptrs = (
        W_ptr
        + pid_e.to(tl.int64) * stride_we
        + rows[:, None].to(tl.int64) * stride_wr
        + cols[None, :].to(tl.int64) * stride_wc
    )
    w = tl.load(w_ptrs, mask=row_valid[:, None] & col_valid[None, :], other=0.0).to(
        tl.float32
    )
    w_grp = tl.reshape(w, [BLOCK_R, BLOCKS_C, 32])

    amax = tl.maximum(tl.max(tl.abs(w_grp), axis=2), 1.0e-4)
    scale = amax / 448.0
    scale_bits = scale.to(tl.uint32, bitcast=True)
    exp = ((scale_bits >> 23) & 0xFF) + ((scale_bits & 0x7FFFFF) != 0).to(tl.uint32)
    exp = tl.minimum(tl.maximum(exp, 1), 254)
    rounded_scale = (exp << 23).to(tl.float32, bitcast=True)

    active = row_valid[:, None] & ((c_blks * 32)[None, :] < C)
    q_grp = tl.where(
        active[:, :, None],
        w_grp * (1.0 / rounded_scale)[:, :, None],
        0.0,
    )
    q_flat = tl.reshape(q_grp, [BLOCK_R, BLOCKS_C * 32]).to(tl.float8e4nv)

    q_ptrs = (
        Q_ptr
        + pid_e.to(tl.int64) * (R * C_OUT)
        + rows[:, None].to(tl.int64) * C_OUT
        + cols[None, :].to(tl.int64)
    )
    tl.store(q_ptrs, q_flat, mask=row_valid[:, None] & (cols[None, :] < C_OUT))

    exp_u8 = tl.where(active, exp, 127).to(tl.uint8)
    sf_ptrs = (
        SF_ptr
        + pid_e.to(tl.int64) * (R * sf_cols)
        + rows[:, None].to(tl.int64) * sf_cols
        + c_blks[None, :].to(tl.int64)
    )
    tl.store(sf_ptrs, exp_u8, mask=row_valid[:, None] & cb_in_out[None, :])


@triton.jit
def _transpose_and_quantize_3d_mxfp8_kernel(
    W_ptr,
    QT_ptr,
    SFT_ptr,
    stride_we,
    stride_wr,
    stride_wc,
    R,
    C,
    R_OUT: tl.constexpr,
):
    """Transpose W[E, R, C] -> WT[E, C, R_OUT] and quantize along R_OUT in 32x32 tiles."""
    pid_c = tl.program_id(0)
    pid_rb = tl.program_id(1)
    pid_e = tl.program_id(2)

    offs_r = pid_rb * 32 + tl.arange(0, 32)
    offs_c = pid_c * 32 + tl.arange(0, 32)
    r_valid = offs_r < R
    c_valid = offs_c < C

    w_ptrs = (
        W_ptr
        + pid_e.to(tl.int64) * stride_we
        + offs_r[:, None].to(tl.int64) * stride_wr
        + offs_c[None, :].to(tl.int64) * stride_wc
    )
    w_tile = tl.load(w_ptrs, mask=r_valid[:, None] & c_valid[None, :], other=0.0).to(
        tl.float32
    )
    # In-register 32x32 transpose -> [32 (C), 32 (R)]
    w_t = tl.trans(w_tile)

    amax = tl.maximum(tl.max(tl.abs(w_t), axis=1), 1.0e-4)
    scale = amax / 448.0
    scale_bits = scale.to(tl.uint32, bitcast=True)
    exp = ((scale_bits >> 23) & 0xFF) + ((scale_bits & 0x7FFFFF) != 0).to(tl.uint32)
    exp = tl.minimum(tl.maximum(exp, 1), 254)
    rounded_scale = (exp << 23).to(tl.float32, bitcast=True)

    blk_active = c_valid & (pid_rb * 32 < R)
    q_t = tl.where(
        blk_active[:, None],
        w_t * (1.0 / rounded_scale)[:, None],
        0.0,
    ).to(tl.float8e4nv)

    qt_ptrs = (
        QT_ptr
        + pid_e.to(tl.int64) * (C * R_OUT)
        + offs_c[:, None].to(tl.int64) * R_OUT
        + offs_r[None, :].to(tl.int64)
    )
    tl.store(qt_ptrs, q_t, mask=c_valid[:, None])

    sf_cols: tl.constexpr = R_OUT // 32
    exp_u8 = tl.where(blk_active, exp, 127).to(tl.uint8)
    sft_ptrs = (
        SFT_ptr
        + pid_e.to(tl.int64) * (C * sf_cols)
        + offs_c.to(tl.int64) * sf_cols
        + pid_rb
    )
    tl.store(sft_ptrs, exp_u8, mask=c_valid)


def quantize_3d_rowwise_mxfp8(
    w: torch.Tensor,
    *,
    out_q: torch.Tensor | None = None,
    out_sf: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize ``w [E, R, C]`` along ``C`` (padded to 128) with linear E8M0 scales."""
    e, r, c = w.shape
    c_out = round_up(c, 128)
    sf_cols = c_out // SCALE_BLOCK
    if out_q is None:
        out_q = torch.empty((e, r, c_out), dtype=FP8_DTYPE, device=w.device)
    if out_sf is None:
        out_sf = torch.empty((e, r, sf_cols), dtype=torch.uint8, device=w.device)
    block_r = 16
    blocks_c = 4
    grid = (triton.cdiv(r, block_r), triton.cdiv(sf_cols, blocks_c), e)
    _quantize_3d_rowwise_mxfp8_kernel[grid](
        w,
        out_q,
        out_sf,
        w.stride(0),
        w.stride(1),
        w.stride(2),
        r,
        c,
        C_OUT=c_out,
        BLOCK_R=block_r,
        BLOCKS_C=blocks_c,
        num_warps=4,
    )
    return out_q, out_sf


def transpose_and_quantize_3d_mxfp8(
    w: torch.Tensor,
    *,
    out_qt: torch.Tensor | None = None,
    out_sft: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Transpose ``w [E, R, C] -> [E, C, R_pad128]`` and quantize along ``R_pad128``."""
    e, r, c = w.shape
    r_out = round_up(r, 128)
    sf_cols = r_out // SCALE_BLOCK
    if out_qt is None:
        out_qt = torch.empty((e, c, r_out), dtype=FP8_DTYPE, device=w.device)
    if out_sft is None:
        out_sft = torch.empty((e, c, sf_cols), dtype=torch.uint8, device=w.device)
    grid = (triton.cdiv(c, 32), sf_cols, e)
    _transpose_and_quantize_3d_mxfp8_kernel[grid](
        w,
        out_qt,
        out_sft,
        w.stride(0),
        w.stride(1),
        w.stride(2),
        r,
        c,
        R_OUT=r_out,
        num_warps=4,
    )
    return out_qt, out_sft


# ---------------------------------------------------------------------------
# 3. Zero-Host-Sync SM120 Grouped MXFP8 NT GEMM: A[M, K] @ B[E, N, K]^T -> C[M, N]
#    Supports optional GatherIdx[M] reading from deduplicated A_u[U, K]!
# ---------------------------------------------------------------------------


@triton.jit
def _grouped_mxfp8_nt_gemm_kernel(
    A_ptr,
    A_sf_ptr,
    B_ptr,
    B_sf_ptr,
    C_ptr,
    Offs_ptr,
    GatherIdx_ptr,
    N,
    K: tl.constexpr,
    stride_am,
    stride_asfm,
    stride_be,
    stride_bn,
    stride_bsfe,
    stride_bsfn,
    stride_cm,
    HAS_GATHER: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    pid_mn = tl.program_id(0)
    e = tl.program_id(1)

    m_start = tl.load(Offs_ptr + e)
    m_end = tl.load(Offs_ptr + e + 1)
    m_count = m_end - m_start
    if m_count <= 0:
        return

    num_pid_m = tl.cdiv(m_count, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid_mn // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid_mn % num_pid_in_group) % group_size_m)
    pid_n = (pid_mn % num_pid_in_group) // group_size_m

    if pid_m >= num_pid_m:
        return

    offs_m = m_start + pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < m_end
    if HAS_GATHER:
        src_m = tl.load(GatherIdx_ptr + offs_m, mask=mask_m, other=0).to(tl.int64)
    else:
        src_m = offs_m.to(tl.int64)

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N

    offs_k = tl.arange(0, BLOCK_K)
    offs_ksf = tl.arange(0, BLOCK_K // 32)

    a_base = A_ptr + src_m[:, None] * stride_am
    asf_base = A_sf_ptr + src_m[:, None] * stride_asfm
    b_base = B_ptr + e.to(tl.int64) * stride_be + offs_n[:, None].to(tl.int64) * stride_bn
    bsf_base = (
        B_sf_ptr
        + e.to(tl.int64) * stride_bsfe
        + offs_n[:, None].to(tl.int64) * stride_bsfn
    )

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        k_idx = k0 + offs_k
        ksf_idx = (k0 // 32) + offs_ksf

        a = tl.load(a_base + k_idx[None, :], mask=mask_m[:, None], other=0.0)
        a_sf = tl.load(asf_base + ksf_idx[None, :], mask=mask_m[:, None], other=127)
        b = tl.load(b_base + k_idx[None, :], mask=mask_n[:, None], other=0.0)
        b_sf = tl.load(bsf_base + ksf_idx[None, :], mask=mask_n[:, None], other=127)

        acc = tl.dot_scaled(a, a_sf, "e4m3", tl.trans(b), b_sf, "e4m3", acc)

    c_ptrs = (
        C_ptr
        + offs_m[:, None].to(tl.int64) * stride_cm
        + offs_n[None, :].to(tl.int64)
    )
    tl.store(c_ptrs, acc.to(tl.bfloat16), mask=mask_m[:, None] & mask_n[None, :])


def grouped_mxfp8_nt_gemm(
    a_q: torch.Tensor,
    a_sf: torch.Tensor,
    b_q: torch.Tensor,
    b_sf: torch.Tensor,
    offs: torch.Tensor,
    *,
    total_m: int,
    gather_idx: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute grouped ``C[m] = A[src_m] @ B[e]^T`` on SM120 MXFP8 Tensor Cores."""
    num_experts, n_out, k_dim = b_q.shape
    if k_dim % 128 != 0:
        raise ValueError(f"contraction K ({k_dim}) must be a multiple of 128")
    if out is None:
        out = torch.empty((total_m, n_out), dtype=torch.bfloat16, device=a_q.device)
    if total_m == 0 or n_out == 0:
        return out

    block_m = 128
    block_n = 128
    block_k = 128
    # Tight upper bound on M tiles of any single expert is cdiv(total_m, block_m)
    max_tiles_m = triton.cdiv(total_m, block_m)
    tiles_n = triton.cdiv(n_out, block_n)
    grid = (max_tiles_m * tiles_n, num_experts)

    has_gather = gather_idx is not None
    _grouped_mxfp8_nt_gemm_kernel[grid](
        a_q,
        a_sf,
        b_q,
        b_sf,
        out,
        offs,
        gather_idx if has_gather else offs,
        n_out,
        K=k_dim,
        stride_am=a_q.stride(0),
        stride_asfm=a_sf.stride(0),
        stride_be=b_q.stride(0),
        stride_bn=b_q.stride(1),
        stride_bsfe=b_sf.stride(0),
        stride_bsfn=b_sf.stride(1),
        stride_cm=out.stride(0),
        HAS_GATHER=has_gather,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        GROUP_M=8,
        num_warps=4,
        num_stages=2,
    )
    return out


# ---------------------------------------------------------------------------
# 4. Fused SwiGLU Backward + Exact d_topk_weights + Row-wise MXFP8 Quantization
# ---------------------------------------------------------------------------


@triton.jit
def _fused_swiglu_bwd_dtopk_quant_kernel(
    GateUp_ptr,
    DTilde_ptr,
    Weights_ptr,
    DTopk_ptr,
    DGU_q_ptr,
    DGU_sf_ptr,
    Act_bf16_ptr,
    DGU_bf16_ptr,
    M,
    I: tl.constexpr,
    stride_gum,
    stride_dtm,
    stride_dgu_qm,
    stride_dgu_sfm,
    stride_actm,
    stride_dgu_bf16m,
    CLAMP_VAL,
    HAS_CLAMP: tl.constexpr,
    NEED_DX: tl.constexpr,
    NEED_DW2: tl.constexpr,
    NEED_DW13: tl.constexpr,
    BLOCKS_PER_STEP: tl.constexpr,
):
    m = tl.program_id(0)
    if m >= M:
        return

    m64 = m.to(tl.int64)
    w_m = tl.load(Weights_ptr + m64).to(tl.float32)
    acc_dtopk = tl.zeros((), dtype=tl.float32)

    step_elems: tl.constexpr = BLOCKS_PER_STEP * 32
    num_steps: tl.constexpr = (I + step_elems - 1) // step_elems
    sf_half_offset: tl.constexpr = I // 32

    for step in range(num_steps):
        col_base = step * step_elems
        cols = col_base + tl.arange(0, step_elems)
        col_valid = cols < I

        gate = tl.load(
            GateUp_ptr + m64 * stride_gum + cols, mask=col_valid, other=0.0
        ).to(tl.float32)
        up = tl.load(
            GateUp_ptr + m64 * stride_gum + (I + cols), mask=col_valid, other=0.0
        ).to(tl.float32)
        dt = tl.load(
            DTilde_ptr + m64 * stride_dtm + cols, mask=col_valid, other=0.0
        ).to(tl.float32)

        if HAS_CLAMP:
            gate_c = tl.minimum(gate, CLAMP_VAL)
            up_c = tl.minimum(tl.maximum(up, -CLAMP_VAL), CLAMP_VAL)
            gate_mask = (gate <= CLAMP_VAL).to(tl.float32)
            up_mask = ((up >= -CLAMP_VAL) & (up <= CLAMP_VAL)).to(tl.float32)
        else:
            gate_c = gate
            up_c = up
            gate_mask = 1.0
            up_mask = 1.0

        sig = tl.sigmoid(gate_c)
        silu = gate_c * sig
        act = silu * up_c

        acc_dtopk += tl.sum(tl.where(col_valid, dt * act, 0.0), axis=0)

        if NEED_DW2:
            tl.store(
                Act_bf16_ptr + m64 * stride_actm + cols,
                act.to(tl.bfloat16),
                mask=col_valid,
            )

        if NEED_DX or NEED_DW13:
            d_act = w_m * dt
            d_up = tl.where(col_valid, d_act * silu * up_mask, 0.0)
            dsilu = sig * (1.0 + gate_c * (1.0 - sig))
            d_gate = tl.where(col_valid, d_act * up_c * dsilu * gate_mask, 0.0)

            if NEED_DW13:
                tl.store(
                    DGU_bf16_ptr + m64 * stride_dgu_bf16m + cols,
                    d_gate.to(tl.bfloat16),
                    mask=col_valid,
                )
                tl.store(
                    DGU_bf16_ptr + m64 * stride_dgu_bf16m + (I + cols),
                    d_up.to(tl.bfloat16),
                    mask=col_valid,
                )

            if NEED_DX:
                blk_ids = step * BLOCKS_PER_STEP + tl.arange(0, BLOCKS_PER_STEP)
                blk_valid = (blk_ids * 32) < I

                # Quantize d_gate blocks
                dg_grp = tl.reshape(d_gate, [BLOCKS_PER_STEP, 32])
                dg_amax = tl.maximum(tl.max(tl.abs(dg_grp), axis=1), 1.0e-4)
                dg_bits = (dg_amax / 448.0).to(tl.uint32, bitcast=True)
                dg_exp = ((dg_bits >> 23) & 0xFF) + (
                    (dg_bits & 0x7FFFFF) != 0
                ).to(tl.uint32)
                dg_exp = tl.minimum(tl.maximum(dg_exp, 1), 254)
                dg_scale = (dg_exp << 23).to(tl.float32, bitcast=True)
                dg_q = tl.reshape(
                    dg_grp * (1.0 / dg_scale)[:, None], [step_elems]
                ).to(tl.float8e4nv)
                tl.store(
                    DGU_q_ptr + m64 * stride_dgu_qm + cols,
                    dg_q,
                    mask=col_valid,
                )
                tl.store(
                    DGU_sf_ptr + m64 * stride_dgu_sfm + blk_ids,
                    dg_exp.to(tl.uint8),
                    mask=blk_valid,
                )

                # Quantize d_up blocks
                du_grp = tl.reshape(d_up, [BLOCKS_PER_STEP, 32])
                du_amax = tl.maximum(tl.max(tl.abs(du_grp), axis=1), 1.0e-4)
                du_bits = (du_amax / 448.0).to(tl.uint32, bitcast=True)
                du_exp = ((du_bits >> 23) & 0xFF) + (
                    (du_bits & 0x7FFFFF) != 0
                ).to(tl.uint32)
                du_exp = tl.minimum(tl.maximum(du_exp, 1), 254)
                du_scale = (du_exp << 23).to(tl.float32, bitcast=True)
                du_q = tl.reshape(
                    du_grp * (1.0 / du_scale)[:, None], [step_elems]
                ).to(tl.float8e4nv)
                tl.store(
                    DGU_q_ptr + m64 * stride_dgu_qm + (I + cols),
                    du_q,
                    mask=col_valid,
                )
                tl.store(
                    DGU_sf_ptr + m64 * stride_dgu_sfm + (sf_half_offset + blk_ids),
                    du_exp.to(tl.uint8),
                    mask=blk_valid,
                )

    tl.store(DTopk_ptr + m64, acc_dtopk)


def fused_swiglu_bwd_dtopk_and_quant(
    gate_up: torch.Tensor,
    d_tilde: torch.Tensor,
    route_weights: torch.Tensor,
    *,
    intermediate: int,
    gate_up_clamp: float | None,
    need_dx: bool,
    need_dw2: bool,
    need_dw13: bool,
) -> tuple[
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    """Single-pass SwiGLU backward + exact ``d_topk_weights`` + MXFP8 ``d_gate_up``."""
    m = gate_up.shape[0]
    device = gate_up.device
    d_topk = torch.empty((m,), dtype=torch.float32, device=device)

    gu_width = 2 * intermediate
    gu_pad128 = round_up(gu_width, 128)
    sf_cols = gu_pad128 // SCALE_BLOCK

    if need_dx:
        if gu_pad128 > gu_width:
            dgu_q = torch.zeros((m, gu_pad128), dtype=FP8_DTYPE, device=device)
            dgu_sf = torch.full((m, sf_cols), 127, dtype=torch.uint8, device=device)
        else:
            dgu_q = torch.empty((m, gu_pad128), dtype=FP8_DTYPE, device=device)
            dgu_sf = torch.empty((m, sf_cols), dtype=torch.uint8, device=device)
    else:
        dgu_q = None
        dgu_sf = None

    act_bf16 = (
        torch.empty((m, intermediate), dtype=torch.bfloat16, device=device)
        if need_dw2
        else None
    )
    dgu_bf16 = (
        torch.empty((m, gu_width), dtype=torch.bfloat16, device=device)
        if need_dw13
        else None
    )

    if m == 0:
        return d_topk, dgu_q, dgu_sf, act_bf16, dgu_bf16

    dummy = gate_up
    blocks_per_step = 8 if intermediate >= 256 else 1
    _fused_swiglu_bwd_dtopk_quant_kernel[(m,)](
        gate_up,
        d_tilde,
        route_weights,
        d_topk,
        dgu_q if dgu_q is not None else dummy,
        dgu_sf if dgu_sf is not None else dummy,
        act_bf16 if act_bf16 is not None else dummy,
        dgu_bf16 if dgu_bf16 is not None else dummy,
        m,
        I=intermediate,
        stride_gum=gate_up.stride(0),
        stride_dtm=d_tilde.stride(0),
        stride_dgu_qm=dgu_q.stride(0) if dgu_q is not None else 0,
        stride_dgu_sfm=dgu_sf.stride(0) if dgu_sf is not None else 0,
        stride_actm=act_bf16.stride(0) if act_bf16 is not None else 0,
        stride_dgu_bf16m=dgu_bf16.stride(0) if dgu_bf16 is not None else 0,
        CLAMP_VAL=float(gate_up_clamp) if gate_up_clamp is not None else 0.0,
        HAS_CLAMP=gate_up_clamp is not None,
        NEED_DX=need_dx,
        NEED_DW2=need_dw2,
        NEED_DW13=need_dw13,
        BLOCKS_PER_STEP=blocks_per_step,
        num_warps=4,
    )
    return d_topk, dgu_q, dgu_sf, act_bf16, dgu_bf16


# ---------------------------------------------------------------------------
# 5. Zero-Host-Sync Expert M-Tile Schedule + M-wise Transpose-Quant + dW GEMM
# ---------------------------------------------------------------------------


@triton.jit
def _build_m128_tile_schedule_kernel(
    Offs_ptr,
    TileOffs_ptr,
    TileMStart_ptr,
    TileMEnd_ptr,
    NUM_EXPERTS: tl.constexpr,
    MAX_TILES,
):
    """Single-CTA GPU schedule builder mapping 128-token M-tiles to expert ranges."""
    tid = tl.program_id(0)
    if tid > 0:
        return

    cur_tile = tl.zeros((), dtype=tl.int32)
    tl.store(TileOffs_ptr, cur_tile)
    for e in range(NUM_EXPERTS):
        m_s = tl.load(Offs_ptr + e)
        m_e = tl.load(Offs_ptr + e + 1)
        cnt = m_e - m_s
        n_t = (cnt + 127) // 128
        for t in range(n_t):
            idx = cur_tile + t
            if idx < MAX_TILES:
                tl.store(TileMStart_ptr + idx, m_s + t * 128)
                tl.store(TileMEnd_ptr + idx, m_e)
        cur_tile += n_t
        tl.store(TileOffs_ptr + e + 1, cur_tile)

    for rem in range(cur_tile, MAX_TILES):
        tl.store(TileMStart_ptr + rem, -1)
        tl.store(TileMEnd_ptr + rem, -1)


@triton.jit
def _transpose_quant_bf16_along_m_kernel(
    Src_ptr,
    TileMStart_ptr,
    TileMEnd_ptr,
    OutQ_ptr,
    OutSF_ptr,
    C,
    stride_srcm,
):
    """Transpose BF16 [M_e, C] -> [tile, C, 128] and quantize along M in 32x32 tiles."""
    pid_c = tl.program_id(0)
    pid_mb = tl.program_id(1)  # 0..3 within the 128-token M tile
    tile_id = tl.program_id(2)

    m_tile_start = tl.load(TileMStart_ptr + tile_id)
    if m_tile_start < 0:
        return
    m_end = tl.load(TileMEnd_ptr + tile_id)

    offs_m = m_tile_start + pid_mb * 32 + tl.arange(0, 32)
    offs_c = pid_c * 32 + tl.arange(0, 32)
    m_valid = offs_m < m_end
    c_valid = offs_c < C

    src_ptrs = (
        Src_ptr
        + offs_m[:, None].to(tl.int64) * stride_srcm
        + offs_c[None, :].to(tl.int64)
    )
    tile = tl.load(src_ptrs, mask=m_valid[:, None] & c_valid[None, :], other=0.0).to(
        tl.float32
    )
    tile_t = tl.trans(tile)  # [32 (C), 32 (M)]

    amax = tl.maximum(tl.max(tl.abs(tile_t), axis=1), 1.0e-4)
    bits = (amax / 448.0).to(tl.uint32, bitcast=True)
    exp = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(tl.uint32)
    exp = tl.minimum(tl.maximum(exp, 1), 254)
    rounded_scale = (exp << 23).to(tl.float32, bitcast=True)

    blk_active = c_valid & ((m_tile_start + pid_mb * 32) < m_end)
    q_t = tl.where(
        blk_active[:, None],
        tile_t * (1.0 / rounded_scale)[:, None],
        0.0,
    ).to(tl.float8e4nv)

    out_m_cols = pid_mb * 32 + tl.arange(0, 32)
    out_q_ptrs = (
        OutQ_ptr
        + tile_id.to(tl.int64) * (C * 128)
        + offs_c[:, None].to(tl.int64) * 128
        + out_m_cols[None, :].to(tl.int64)
    )
    tl.store(out_q_ptrs, q_t, mask=c_valid[:, None])

    exp_u8 = tl.where(blk_active, exp, 127).to(tl.uint8)
    out_sf_ptrs = (
        OutSF_ptr
        + tile_id.to(tl.int64) * (C * 4)
        + offs_c.to(tl.int64) * 4
        + pid_mb
    )
    tl.store(out_sf_ptrs, exp_u8, mask=c_valid)


@triton.jit
def _dequant_gather_transpose_quant_mxfp8_along_m_kernel(
    SrcQ_ptr,
    SrcSF_ptr,
    GatherIdx_ptr,
    RouteWeights_ptr,
    TileMStart_ptr,
    TileMEnd_ptr,
    OutQ_ptr,
    OutSF_ptr,
    C,
    stride_qm,
    stride_sfm,
    HAS_GATHER: tl.constexpr,
    HAS_WEIGHTS: tl.constexpr,
):
    """Gather row-wise MXFP8, dequant (+ optional route weight), 32x32 transpose, M-quantize."""
    pid_c = tl.program_id(0)
    pid_mb = tl.program_id(1)
    tile_id = tl.program_id(2)

    m_tile_start = tl.load(TileMStart_ptr + tile_id)
    if m_tile_start < 0:
        return
    m_end = tl.load(TileMEnd_ptr + tile_id)

    offs_m = m_tile_start + pid_mb * 32 + tl.arange(0, 32)
    offs_c = pid_c * 32 + tl.arange(0, 32)
    m_valid = offs_m < m_end
    c_valid = offs_c < C

    if HAS_GATHER:
        src_rows = tl.load(GatherIdx_ptr + offs_m, mask=m_valid, other=0).to(tl.int64)
    else:
        src_rows = offs_m.to(tl.int64)

    q_ptrs = SrcQ_ptr + src_rows[:, None] * stride_qm + offs_c[None, :].to(tl.int64)
    q_tile = tl.load(q_ptrs, mask=m_valid[:, None] & c_valid[None, :], other=0.0).to(
        tl.float32
    )

    sf_ptrs = SrcSF_ptr + src_rows * stride_sfm + pid_c
    sf_u8 = tl.load(sf_ptrs, mask=m_valid & (pid_c * 32 < C), other=127).to(tl.uint32)
    row_scale = (sf_u8 << 23).to(tl.float32, bitcast=True)

    deq = q_tile * row_scale[:, None]
    if HAS_WEIGHTS:
        w = tl.load(RouteWeights_ptr + offs_m, mask=m_valid, other=0.0).to(tl.float32)
        deq = deq * w[:, None]

    deq = tl.where(m_valid[:, None] & c_valid[None, :], deq, 0.0)
    tile_t = tl.trans(deq)  # [32 (C), 32 (M)]

    amax = tl.maximum(tl.max(tl.abs(tile_t), axis=1), 1.0e-4)
    bits = (amax / 448.0).to(tl.uint32, bitcast=True)
    exp = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(tl.uint32)
    exp = tl.minimum(tl.maximum(exp, 1), 254)
    rounded_scale = (exp << 23).to(tl.float32, bitcast=True)

    blk_active = c_valid & ((m_tile_start + pid_mb * 32) < m_end)
    q_t = tl.where(
        blk_active[:, None],
        tile_t * (1.0 / rounded_scale)[:, None],
        0.0,
    ).to(tl.float8e4nv)

    out_m_cols = pid_mb * 32 + tl.arange(0, 32)
    out_q_ptrs = (
        OutQ_ptr
        + tile_id.to(tl.int64) * (C * 128)
        + offs_c[:, None].to(tl.int64) * 128
        + out_m_cols[None, :].to(tl.int64)
    )
    tl.store(out_q_ptrs, q_t, mask=c_valid[:, None])

    exp_u8 = tl.where(blk_active, exp, 127).to(tl.uint8)
    out_sf_ptrs = (
        OutSF_ptr
        + tile_id.to(tl.int64) * (C * 4)
        + offs_c.to(tl.int64) * 4
        + pid_mb
    )
    tl.store(out_sf_ptrs, exp_u8, mask=c_valid)


@triton.jit
def _grouped_mxfp8_dw_gemm_kernel(
    AQ_ptr,
    ASF_ptr,
    BQ_ptr,
    BSF_ptr,
    TileOffs_ptr,
    DW_ptr,
    R_OUT,
    C_OUT,
    stride_dwe,
    stride_dwr,
    BLOCK_R: tl.constexpr,
    BLOCK_C: tl.constexpr,
    GROUP_R: tl.constexpr,
):
    """Compute dW[e, R_OUT, C_OUT] = sum_{t in expert e} A[t, R_OUT, 128] @ B[t, C_OUT, 128]^T."""
    pid_rc = tl.program_id(0)
    e = tl.program_id(1)

    num_pid_r = tl.cdiv(R_OUT, BLOCK_R)
    num_pid_c = tl.cdiv(C_OUT, BLOCK_C)
    num_in_grp = GROUP_R * num_pid_c
    grp_id = pid_rc // num_in_grp
    first_r = grp_id * GROUP_R
    grp_sz = tl.minimum(num_pid_r - first_r, GROUP_R)
    pid_r = first_r + ((pid_rc % num_in_grp) % grp_sz)
    pid_c = (pid_rc % num_in_grp) // grp_sz

    offs_r = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
    offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    r_valid = offs_r < R_OUT
    c_valid = offs_c < C_OUT

    t_start = tl.load(TileOffs_ptr + e)
    t_end = tl.load(TileOffs_ptr + e + 1)

    offs_k = tl.arange(0, 128)
    offs_ksf = tl.arange(0, 4)

    acc = tl.zeros((BLOCK_R, BLOCK_C), dtype=tl.float32)
    for t_id in range(t_start, t_end):
        t64 = t_id.to(tl.int64)
        a_ptrs = (
            AQ_ptr
            + t64 * (R_OUT * 128)
            + offs_r[:, None].to(tl.int64) * 128
            + offs_k[None, :]
        )
        asf_ptrs = (
            ASF_ptr
            + t64 * (R_OUT * 4)
            + offs_r[:, None].to(tl.int64) * 4
            + offs_ksf[None, :]
        )
        b_ptrs = (
            BQ_ptr
            + t64 * (C_OUT * 128)
            + offs_c[:, None].to(tl.int64) * 128
            + offs_k[None, :]
        )
        bsf_ptrs = (
            BSF_ptr
            + t64 * (C_OUT * 4)
            + offs_c[:, None].to(tl.int64) * 4
            + offs_ksf[None, :]
        )

        a = tl.load(a_ptrs, mask=r_valid[:, None], other=0.0)
        a_sf = tl.load(asf_ptrs, mask=r_valid[:, None], other=127)
        b = tl.load(b_ptrs, mask=c_valid[:, None], other=0.0)
        b_sf = tl.load(bsf_ptrs, mask=c_valid[:, None], other=127)

        acc = tl.dot_scaled(a, a_sf, "e4m3", tl.trans(b), b_sf, "e4m3", acc)

    dw_ptrs = (
        DW_ptr
        + e.to(tl.int64) * stride_dwe
        + offs_r[:, None].to(tl.int64) * stride_dwr
        + offs_c[None, :].to(tl.int64)
    )
    tl.store(dw_ptrs, acc.to(tl.bfloat16), mask=r_valid[:, None] & c_valid[None, :])


def build_m128_tile_schedule(
    offs: torch.Tensor,
    *,
    total_m: int,
    num_experts: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Build GPU-only 128-token M-tile schedule without host synchronization."""
    device = offs.device
    max_tiles = (total_m // 128) + num_experts if total_m > 0 else 0
    tile_offs = torch.zeros((num_experts + 1,), dtype=torch.int32, device=device)
    if max_tiles == 0:
        empty = torch.empty((0,), dtype=torch.int32, device=device)
        return tile_offs, empty, empty, 0

    tile_m_start = torch.empty((max_tiles,), dtype=torch.int32, device=device)
    tile_m_end = torch.empty((max_tiles,), dtype=torch.int32, device=device)
    _build_m128_tile_schedule_kernel[(1,)](
        offs,
        tile_offs,
        tile_m_start,
        tile_m_end,
        NUM_EXPERTS=num_experts,
        MAX_TILES=max_tiles,
        num_warps=1,
    )
    return tile_offs, tile_m_start, tile_m_end, max_tiles


def transpose_quant_bf16_along_m(
    src_bf16: torch.Tensor,
    tile_m_start: torch.Tensor,
    tile_m_end: torch.Tensor,
    max_tiles: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    c = src_bf16.shape[1]
    device = src_bf16.device
    out_q = torch.empty((max_tiles, c, 128), dtype=FP8_DTYPE, device=device)
    out_sf = torch.empty((max_tiles, c, 4), dtype=torch.uint8, device=device)
    if max_tiles == 0:
        return out_q, out_sf
    grid = (triton.cdiv(c, 32), 4, max_tiles)
    _transpose_quant_bf16_along_m_kernel[grid](
        src_bf16,
        tile_m_start,
        tile_m_end,
        out_q,
        out_sf,
        c,
        stride_srcm=src_bf16.stride(0),
        num_warps=4,
    )
    return out_q, out_sf


def dequant_gather_transpose_quant_mxfp8_along_m(
    src_q: torch.Tensor,
    src_sf: torch.Tensor,
    tile_m_start: torch.Tensor,
    tile_m_end: torch.Tensor,
    max_tiles: int,
    *,
    cols: int,
    gather_idx: torch.Tensor | None = None,
    route_weights: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    device = src_q.device
    out_q = torch.empty((max_tiles, cols, 128), dtype=FP8_DTYPE, device=device)
    out_sf = torch.empty((max_tiles, cols, 4), dtype=torch.uint8, device=device)
    if max_tiles == 0:
        return out_q, out_sf
    has_gather = gather_idx is not None
    has_weights = route_weights is not None
    grid = (triton.cdiv(cols, 32), 4, max_tiles)
    _dequant_gather_transpose_quant_mxfp8_along_m_kernel[grid](
        src_q,
        src_sf,
        gather_idx if has_gather else tile_m_start,
        route_weights if has_weights else tile_m_start,
        tile_m_start,
        tile_m_end,
        out_q,
        out_sf,
        cols,
        stride_qm=src_q.stride(0),
        stride_sfm=src_sf.stride(0),
        HAS_GATHER=has_gather,
        HAS_WEIGHTS=has_weights,
        num_warps=4,
    )
    return out_q, out_sf


def grouped_mxfp8_dw_gemm(
    a_tiles_q: torch.Tensor,
    a_tiles_sf: torch.Tensor,
    b_tiles_q: torch.Tensor,
    b_tiles_sf: torch.Tensor,
    tile_offs: torch.Tensor,
    *,
    num_experts: int,
    r_out: int,
    c_out: int,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    device = a_tiles_q.device
    if out is None:
        out = torch.empty((num_experts, r_out, c_out), dtype=torch.bfloat16, device=device)
    if a_tiles_q.shape[0] == 0:
        out.zero_()
        return out

    block_r = 128
    block_c = 128
    grid = (triton.cdiv(r_out, block_r) * triton.cdiv(c_out, block_c), num_experts)
    _grouped_mxfp8_dw_gemm_kernel[grid](
        a_tiles_q,
        a_tiles_sf,
        b_tiles_q,
        b_tiles_sf,
        tile_offs,
        out,
        r_out,
        c_out,
        stride_dwe=out.stride(0),
        stride_dwr=out.stride(1),
        BLOCK_R=block_r,
        BLOCK_C=block_c,
        GROUP_R=8,
        num_warps=4,
        num_stages=2,
    )
    return out


__all__ = [
    "build_m128_tile_schedule",
    "dequant_gather_transpose_quant_mxfp8_along_m",
    "fused_swiglu_bwd_dtopk_and_quant",
    "grouped_mxfp8_dw_gemm",
    "grouped_mxfp8_nt_gemm",
    "quantize_2d_mxfp8",
    "quantize_3d_rowwise_mxfp8",
    "transpose_and_quantize_3d_mxfp8",
    "transpose_quant_bf16_along_m",
]
