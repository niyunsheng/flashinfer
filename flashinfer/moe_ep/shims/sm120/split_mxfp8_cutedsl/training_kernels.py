"""SM120 Triton MXFP8 quantization, SwiGLU backward, and TMA grouped MXFP8 GEMM kernels."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor

from .weights import FP8_DTYPE, SCALE_BLOCK, round_up


# ---------------------------------------------------------------------------
# Device Helper: Exact 32-element E4M3 + UE8M0 Block Quantizer
# ---------------------------------------------------------------------------


@triton.jit
def _quant32_e4m3(x_32x32, REPLAY_FC1: tl.constexpr = False):
    """Quantize FP32 ``[32, 32]`` tile along ``axis=1`` into ``(e4m3[32, 32], ue8m0[32])``."""
    raw_amax = tl.max(tl.abs(x_32x32), axis=1)
    if REPLAY_FC1:
        # Match _stage_bf16_inputs_kernel, including the scale of zero blocks.
        # Gradients and the transposed X for dW13 retain their own range.
        raw_amax = tl.maximum(raw_amax, 1.0e-4)
    has_nz = raw_amax > 0.0
    amax = tl.maximum(raw_amax, 1.0e-30)
    bits = (amax / 448.0).to(tl.uint32, bitcast=True)
    exp = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(tl.uint32)
    exp = tl.where(has_nz, tl.minimum(tl.maximum(exp, 1), 254), 127)
    rscale = (exp << 23).to(tl.float32, bitcast=True)
    q = tl.where(
        has_nz[:, None],
        x_32x32 * (1.0 / rscale)[:, None],
        0.0,
    ).to(tl.float8e4nv)
    return q, exp.to(tl.uint8)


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

    raw_amax = tl.max(tl.abs(x_grp), axis=2)
    has_nz = raw_amax > 0.0
    amax = tl.maximum(raw_amax, 1.0e-30)
    scale_bits = (amax / 448.0).to(tl.uint32, bitcast=True)
    exp = ((scale_bits >> 23) & 0xFF) + ((scale_bits & 0x7FFFFF) != 0).to(tl.uint32)
    exp = tl.where(has_nz, tl.minimum(tl.maximum(exp, 1), 254), 127)
    rounded_scale = (exp << 23).to(tl.float32, bitcast=True)

    active = row_valid[:, None] & ((k_blks * 32)[None, :] < K) & has_nz
    q_grp = tl.where(
        active[:, :, None],
        x_grp * (1.0 / rounded_scale)[:, :, None],
        0.0,
    )
    q_flat = tl.reshape(q_grp, [BLOCK_M, BLOCKS_K * 32]).to(tl.float8e4nv)

    q_ptrs = Q_ptr + rows[:, None].to(tl.int64) * stride_qm + cols[None, :].to(tl.int64)
    tl.store(q_ptrs, q_flat, mask=row_valid[:, None] & (cols[None, :] < K_OUT))

    exp_u8 = tl.where(row_valid[:, None] & ((k_blks * 32)[None, :] < K), exp, 127).to(
        tl.uint8
    )
    sf_ptrs = (
        SF_ptr + rows[:, None].to(tl.int64) * stride_sfb + k_blks[None, :].to(tl.int64)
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
# 2. 3D Weight Row-wise & Transpose-Col-wise MXFP8 Quantization (128-padded)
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
    R_OUT: tl.constexpr,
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
    kb_cols = c_blks
    sf_cols: tl.constexpr = C_OUT // 32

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

    # W13 replay must match the forward _fused_quantize_fwd_weight_kernel.
    amax = tl.maximum(tl.max(tl.abs(w_grp), axis=2), 1.0e-4)
    scale_bits = (amax / 448.0).to(tl.uint32, bitcast=True)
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
        + pid_e.to(tl.int64) * (R_OUT * C_OUT)
        + rows[:, None].to(tl.int64) * C_OUT
        + cols[None, :].to(tl.int64)
    )
    tl.store(q_ptrs, q_flat, mask=(rows[:, None] < R_OUT) & (cols[None, :] < C_OUT))

    exp_u8 = tl.where(active, exp, 127).to(tl.uint8)
    sf_ptrs = (
        SF_ptr
        + pid_e.to(tl.int64) * (R_OUT * sf_cols)
        + rows[:, None].to(tl.int64) * sf_cols
        + kb_cols[None, :].to(tl.int64)
    )
    tl.store(
        sf_ptrs, exp_u8, mask=(rows[:, None] < R_OUT) & (kb_cols[None, :] < sf_cols)
    )


@triton.jit
def _store_m128_k64_sf(ptr, tile_id, in_tile_m, k_block, sf, SF_STRIDE: tl.constexpr):
    # Adjacent rows share 32-byte sectors. The NT GEMM reads both K32
    # scale bytes together, using the same pair layout as its K64 loop.
    offsets = (
        tile_id.to(tl.int64) * (128 * SF_STRIDE)
        + (k_block // 2) * 256
        + in_tile_m * 2
        + (k_block % 2)
    )
    tl.store(ptr + offsets, sf)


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
    C_OUT: tl.constexpr,
    R_OUT: tl.constexpr,
    TILED_SF: tl.constexpr,
):
    """Transpose ``W[E, R, C] -> WT[E, C_OUT, R_OUT]`` and quantize along ``R_OUT`` in 32x32 tiles."""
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
    q_t, exp_u8 = _quant32_e4m3(tl.trans(w_tile))

    qt_ptrs = (
        QT_ptr
        + pid_e.to(tl.int64) * (C_OUT * R_OUT)
        + offs_c[:, None].to(tl.int64) * R_OUT
        + offs_r[None, :].to(tl.int64)
    )
    tl.store(qt_ptrs, q_t, mask=offs_c[:, None] < C_OUT)

    sf_cols: tl.constexpr = R_OUT // 32
    if TILED_SF:
        tile = pid_e * (C_OUT // 128) + pid_c // 4
        _store_m128_k64_sf(SFT_ptr, tile, offs_c % 128, pid_rb, exp_u8, sf_cols)
    else:
        sft_ptrs = (
            SFT_ptr
            + pid_e.to(tl.int64) * (C_OUT * sf_cols)
            + offs_c.to(tl.int64) * sf_cols
            + pid_rb
        )
        tl.store(sft_ptrs, exp_u8, mask=offs_c < C_OUT)


def quantize_3d_rowwise_mxfp8(
    w: torch.Tensor,
    *,
    out_q: torch.Tensor | None = None,
    out_sf: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize ``w [E, R, C]`` into 128-padded ``[E, R_pad128, C_pad128]`` MXFP8."""
    e, r, c = w.shape
    r_out = round_up(r, 128)
    c_out = round_up(c, 128)
    sf_cols = c_out // SCALE_BLOCK
    if out_q is None:
        out_q = torch.empty((e, r_out, c_out), dtype=FP8_DTYPE, device=w.device)
    if out_sf is None:
        out_sf = torch.empty((e, r_out, sf_cols), dtype=torch.uint8, device=w.device)
    block_r = 16
    blocks_c = 4
    grid = (triton.cdiv(r_out, block_r), triton.cdiv(sf_cols, blocks_c), e)
    _quantize_3d_rowwise_mxfp8_kernel[grid](
        w,
        out_q,
        out_sf,
        w.stride(0),
        w.stride(1),
        w.stride(2),
        r,
        c,
        R_OUT=r_out,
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
    """Transpose ``w [E, R, C] -> [E, C_pad128, R_pad128]`` and quantize along ``R_pad128``."""
    e, r, c = w.shape
    c_out = round_up(c, 128)
    r_out = round_up(r, 128)
    sf_cols = r_out // SCALE_BLOCK
    if out_qt is None:
        out_qt = torch.empty((e, c_out, r_out), dtype=FP8_DTYPE, device=w.device)
    if out_sft is None:
        out_sft = torch.empty((e, c_out, sf_cols), dtype=torch.uint8, device=w.device)
    grid = (c_out // 32, sf_cols, e)
    _transpose_and_quantize_3d_mxfp8_kernel[grid](
        w,
        out_qt,
        out_sft,
        w.stride(0),
        w.stride(1),
        w.stride(2),
        r,
        c,
        C_OUT=c_out,
        R_OUT=r_out,
        TILED_SF=out_sft.ndim == 5,
        num_warps=4,
    )
    return out_qt, out_sft


# ---------------------------------------------------------------------------
# 3. Zero-Host-Sync 128-Token Expert Tile Schedule
# ---------------------------------------------------------------------------


@triton.jit
def _build_m128_tile_schedule_kernel(
    Offs_ptr,
    TileOffs_ptr,
    TileExp_ptr,
    TileMStart_ptr,
    TileMEnd_ptr,
    NumTiles_ptr,
    NUM_EXPERTS: tl.constexpr,
    MAX_TILES,
):
    """Single-CTA GPU schedule builder mapping 128-token M-tiles to expert ranges."""
    if tl.program_id(0) > 0:
        return

    cur_tile = tl.zeros((), dtype=tl.int32)
    tl.store(TileOffs_ptr, cur_tile)
    for e in range(NUM_EXPERTS):
        m_s = tl.load(Offs_ptr + e)
        m_e = tl.load(Offs_ptr + e + 1)
        n_t = (m_e - m_s + 127) // 128
        for t in range(n_t):
            idx = cur_tile + t
            if idx < MAX_TILES:
                tl.store(TileExp_ptr + idx, e)
                tl.store(TileMStart_ptr + idx, m_s + t * 128)
                tl.store(TileMEnd_ptr + idx, m_e)
        cur_tile += n_t
        tl.store(TileOffs_ptr + e + 1, cur_tile)

    tl.store(NumTiles_ptr, cur_tile)
    for rem in range(cur_tile, MAX_TILES):
        tl.store(TileExp_ptr + rem, -1)
        tl.store(TileMStart_ptr + rem, -1)
        tl.store(TileMEnd_ptr + rem, -1)


def build_m128_tile_schedule(
    offs: torch.Tensor,
    *,
    total_m: int,
    num_experts: int,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    int,
]:
    """Build GPU-only 128-token M-tile schedule without host synchronization."""
    device = offs.device
    max_tiles = (total_m // 128) + num_experts if total_m > 0 else 0
    tile_offs = torch.zeros((num_experts + 1,), dtype=torch.int32, device=device)
    num_active_tiles = torch.zeros((1,), dtype=torch.int32, device=device)
    if max_tiles == 0:
        empty = torch.empty((0,), dtype=torch.int32, device=device)
        return tile_offs, empty, empty, empty, num_active_tiles, 0

    tile_exp = torch.empty((max_tiles,), dtype=torch.int32, device=device)
    tile_m_start = torch.empty((max_tiles,), dtype=torch.int32, device=device)
    tile_m_end = torch.empty((max_tiles,), dtype=torch.int32, device=device)
    _build_m128_tile_schedule_kernel[(1,)](
        offs,
        tile_offs,
        tile_exp,
        tile_m_start,
        tile_m_end,
        num_active_tiles,
        NUM_EXPERTS=num_experts,
        MAX_TILES=max_tiles,
        num_warps=1,
    )
    return tile_offs, tile_exp, tile_m_start, tile_m_end, num_active_tiles, max_tiles


# ---------------------------------------------------------------------------
# 4. Fused BF16 Gather + Dual-Axis (Row & Col) Single-Pass MXFP8 Quantizer
# ---------------------------------------------------------------------------


@triton.jit
def _fused_gather_dual_quant_bf16_kernel(
    XU_ptr,
    GU_ptr,
    GatherIdx_ptr,
    Weights_ptr,
    TileMStart_ptr,
    TileMEnd_ptr,
    MPadRow_ptr,
    XRowQ_ptr,
    XRowSF_ptr,
    GRowQ_ptr,
    GRowSF_ptr,
    XColQ_ptr,
    XColSF_ptr,
    GWColQ_ptr,
    GWColSF_ptr,
    D,
    stride_xum,
    stride_gum,
    D_PAD: tl.constexpr,
    HAS_GATHER: tl.constexpr,
    NEED_X_COL: tl.constexpr,
    NEED_GW_COL: tl.constexpr,
):
    """Gather BF16 ``(x_u, g_u)`` once and emit both row-wise and M-transposed MXFP8."""
    cb = tl.program_id(0)
    mb = tl.program_id(1)
    t_id = tl.program_id(2)

    m_tile_s = tl.load(TileMStart_ptr + t_id)
    if m_tile_s < 0:
        return
    m_end = tl.load(TileMEnd_ptr + t_id)

    offs_m_glob = m_tile_s + mb * 32 + tl.arange(0, 32)
    m_valid = offs_m_glob < m_end
    offs_d = cb * 32 + tl.arange(0, 32)
    d_valid = offs_d < D
    mask = m_valid[:, None] & d_valid[None, :]

    m_pad_rows_i32 = t_id * 128 + mb * 32 + tl.arange(0, 32)
    if cb == 0:
        tl.store(MPadRow_ptr + offs_m_glob, m_pad_rows_i32, mask=m_valid)

    m_pad_rows = m_pad_rows_i32.to(tl.int64)
    d_cols64 = offs_d.to(tl.int64)
    sf_stride: tl.constexpr = D_PAD // 32
    m_col_offs = (mb * 32 + tl.arange(0, 32)).to(tl.int64)
    col_rows = t_id.to(tl.int64) * D_PAD + d_cols64

    if cb * 32 < D:
        if HAS_GATHER:
            u_rows = tl.load(GatherIdx_ptr + offs_m_glob, mask=m_valid, other=0).to(
                tl.int64
            )
        else:
            u_rows = offs_m_glob.to(tl.int64)

        x_tile = tl.load(
            XU_ptr + u_rows[:, None] * stride_xum + d_cols64[None, :],
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        g_tile = tl.load(
            GU_ptr + u_rows[:, None] * stride_gum + d_cols64[None, :],
            mask=mask,
            other=0.0,
        ).to(tl.float32)

        xq_r, xsf_r = _quant32_e4m3(x_tile, REPLAY_FC1=True)
        gq_r, gsf_r = _quant32_e4m3(g_tile)
        tl.store(XRowQ_ptr + m_pad_rows[:, None] * D_PAD + d_cols64[None, :], xq_r)
        tl.store(XRowSF_ptr + m_pad_rows * sf_stride + cb, xsf_r)
        tl.store(GRowQ_ptr + m_pad_rows[:, None] * D_PAD + d_cols64[None, :], gq_r)
        tl.store(GRowSF_ptr + m_pad_rows * sf_stride + cb, gsf_r)

        if NEED_X_COL:
            xq_c, xsf_c = _quant32_e4m3(tl.trans(x_tile))
            tl.store(XColQ_ptr + col_rows[:, None] * 128 + m_col_offs[None, :], xq_c)
            tl.store(XColSF_ptr + col_rows * 4 + mb, xsf_c)

        if NEED_GW_COL:
            w = tl.load(Weights_ptr + offs_m_glob, mask=m_valid, other=0.0).to(
                tl.float32
            )
            gwq_c, gwsf_c = _quant32_e4m3(tl.trans(g_tile * w[:, None]))
            tl.store(GWColQ_ptr + col_rows[:, None] * 128 + m_col_offs[None, :], gwq_c)
            tl.store(GWColSF_ptr + col_rows * 4 + mb, gwsf_c)
    else:
        zero_q = tl.zeros((32, 32), dtype=tl.float8e4nv)
        id_sf = tl.full((32,), 127, dtype=tl.uint8)
        tl.store(XRowQ_ptr + m_pad_rows[:, None] * D_PAD + d_cols64[None, :], zero_q)
        tl.store(XRowSF_ptr + m_pad_rows * sf_stride + cb, id_sf)
        tl.store(GRowQ_ptr + m_pad_rows[:, None] * D_PAD + d_cols64[None, :], zero_q)
        tl.store(GRowSF_ptr + m_pad_rows * sf_stride + cb, id_sf)
        if NEED_X_COL:
            tl.store(XColQ_ptr + col_rows[:, None] * 128 + m_col_offs[None, :], zero_q)
            tl.store(XColSF_ptr + col_rows * 4 + mb, id_sf)
        if NEED_GW_COL:
            tl.store(GWColQ_ptr + col_rows[:, None] * 128 + m_col_offs[None, :], zero_q)
            tl.store(GWColSF_ptr + col_rows * 4 + mb, id_sf)


def fused_gather_dual_quant_bf16(
    x_u: torch.Tensor,
    g_u: torch.Tensor,
    gather_idx: torch.Tensor | None,
    route_weights: torch.Tensor,
    tile_m_start: torch.Tensor,
    tile_m_end: torch.Tensor,
    *,
    total_m: int,
    max_tiles: int,
    hidden: int,
    need_x_col: bool,
    need_gw_col: bool,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    """Single-pass gather & dual-axis MXFP8 quantization directly from BF16 ``(x_u, g_u)``."""
    device = x_u.device
    d_pad = round_up(hidden, 128)
    m_pad = max_tiles * 128

    m_pad_row = torch.empty((total_m,), dtype=torch.int32, device=device)
    x_row_q = torch.empty((m_pad, d_pad), dtype=FP8_DTYPE, device=device)
    x_row_sf = torch.empty((m_pad, d_pad // 32), dtype=torch.uint8, device=device)
    g_row_q = torch.empty((m_pad, d_pad), dtype=FP8_DTYPE, device=device)
    g_row_sf = torch.empty((m_pad, d_pad // 32), dtype=torch.uint8, device=device)

    x_col_q = (
        torch.empty((max_tiles * d_pad, 128), dtype=FP8_DTYPE, device=device)
        if need_x_col
        else None
    )
    x_col_sf = (
        torch.empty((max_tiles * d_pad, 4), dtype=torch.uint8, device=device)
        if need_x_col
        else None
    )
    gw_col_q = (
        torch.empty((max_tiles * d_pad, 128), dtype=FP8_DTYPE, device=device)
        if need_gw_col
        else None
    )
    gw_col_sf = (
        torch.empty((max_tiles * d_pad, 4), dtype=torch.uint8, device=device)
        if need_gw_col
        else None
    )

    if max_tiles == 0:
        return (
            m_pad_row,
            x_row_q,
            x_row_sf,
            g_row_q,
            g_row_sf,
            x_col_q,
            x_col_sf,
            gw_col_q,
            gw_col_sf,
        )

    has_gather = gather_idx is not None
    dummy_q = x_row_q
    dummy_sf = x_row_sf
    grid = (d_pad // 32, 4, max_tiles)
    _fused_gather_dual_quant_bf16_kernel[grid](
        x_u,
        g_u,
        gather_idx if has_gather else tile_m_start,
        route_weights,
        tile_m_start,
        tile_m_end,
        m_pad_row,
        x_row_q,
        x_row_sf,
        g_row_q,
        g_row_sf,
        x_col_q if x_col_q is not None else dummy_q,
        x_col_sf if x_col_sf is not None else dummy_sf,
        gw_col_q if gw_col_q is not None else dummy_q,
        gw_col_sf if gw_col_sf is not None else dummy_sf,
        hidden,
        stride_xum=x_u.stride(0),
        stride_gum=g_u.stride(0),
        D_PAD=d_pad,
        HAS_GATHER=has_gather,
        NEED_X_COL=need_x_col,
        NEED_GW_COL=need_gw_col,
        num_warps=4,
    )
    return (
        m_pad_row,
        x_row_q,
        x_row_sf,
        g_row_q,
        g_row_sf,
        x_col_q,
        x_col_sf,
        gw_col_q,
        gw_col_sf,
    )


# ---------------------------------------------------------------------------
# 5. Full-TMA 2-CTA/SM SM120 Grouped MXFP8 NT GEMM
# ---------------------------------------------------------------------------


@triton.jit
def _grouped_mxfp8_nt_tma_kernel(
    a_desc,
    A_sf_ptr,
    b_desc,
    B_sf_ptr,
    c_desc,
    TileExp_ptr,
    NumTiles_ptr,
    N_PAD: tl.constexpr,
    K_PAD: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    TILED_A_SF: tl.constexpr,
    TILED_B_SF: tl.constexpr,
    GATE_UP_INTERMEDIATE: tl.constexpr,
    CLAMP_VAL: tl.constexpr,
    CLAMP_BOUNDARY_GRADS: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_n: tl.constexpr = N_PAD // BLOCK_N
    if NumTiles_ptr is None:
        num_pid_m = tl.num_programs(0) // num_pid_n
    else:
        num_pid_m = tl.load(NumTiles_ptr)
    if pid >= num_pid_m * num_pid_n:
        return

    num_in_grp = GROUP_M * num_pid_n
    grp_id = pid // num_in_grp
    first_m = grp_id * GROUP_M
    grp_sz = tl.minimum(num_pid_m - first_m, GROUP_M)
    tile_m = first_m + ((pid % num_in_grp) % grp_sz)
    pid_n = (pid % num_in_grp) // grp_sz

    e = tl.load(TileExp_ptr + tile_m)
    if e < 0:
        return

    m_row = tile_m * BLOCK_M
    b_row = e * N_PAD + pid_n * BLOCK_N
    ksf_stride: tl.constexpr = K_PAD // 32
    offs_m = m_row + tl.arange(0, BLOCK_M)
    offs_bn = b_row + tl.arange(0, BLOCK_N)
    offs_ksf = tl.arange(0, BLOCK_K // 32)

    if TILED_A_SF:
        # Read the two scale bytes per row in one contiguous 256-byte tile.
        tl.static_assert(BLOCK_M == 128 and BLOCK_K == 64)
        asf_ptrs = (
            A_sf_ptr
            + m_row.to(tl.int64) * ksf_stride
            + tl.arange(0, BLOCK_M)[:, None] * 2
            + offs_ksf[None, :]
        )
    else:
        asf_ptrs = (
            A_sf_ptr + offs_m[:, None].to(tl.int64) * ksf_stride + offs_ksf[None, :]
        )
    if TILED_B_SF:
        tl.static_assert(BLOCK_N == 128 and BLOCK_K == 64)
        bsf_ptrs = (
            B_sf_ptr
            + b_row.to(tl.int64) * ksf_stride
            + tl.arange(0, BLOCK_N)[:, None] * 2
            + offs_ksf[None, :]
        )
    else:
        bsf_ptrs = (
            B_sf_ptr + offs_bn[:, None].to(tl.int64) * ksf_stride + offs_ksf[None, :]
        )

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K_PAD, BLOCK_K):
        a = a_desc.load([m_row, k0])
        b = b_desc.load([b_row, k0])
        a_sf = tl.load(asf_ptrs)
        b_sf = tl.load(bsf_ptrs)
        acc = tl.dot_scaled(a, a_sf, "e4m3", tl.trans(b), b_sf, "e4m3", acc)
        asf_ptrs += BLOCK_M * 2 if TILED_A_SF else BLOCK_K // 32
        bsf_ptrs += BLOCK_N * 2 if TILED_B_SF else BLOCK_K // 32

    if GATE_UP_INTERMEDIATE > 0:
        # Mirror K1's _pack_fc1_snapshot before the BF16 round-trip.
        # The up half starts at the logical I, even for a padded GEMM.
        up_col = pid_n * BLOCK_N + tl.arange(0, BLOCK_N) >= GATE_UP_INTERMEDIATE
        gate_hi = acc > CLAMP_VAL if CLAMP_BOUNDARY_GRADS[0] else acc >= CLAMP_VAL
        up_hi = acc > CLAMP_VAL if CLAMP_BOUNDARY_GRADS[1] else acc >= CLAMP_VAL
        up_lo = acc < -CLAMP_VAL if CLAMP_BOUNDARY_GRADS[2] else acc <= -CLAMP_VAL
        acc = tl.where(tl.where(up_col[None, :], up_hi, gate_hi), float("inf"), acc)
        acc = tl.where(up_col[None, :] & up_lo, -float("inf"), acc)
    c_desc.store([m_row, pid_n * BLOCK_N], acc.to(tl.bfloat16))


def grouped_mxfp8_nt_gemm_tiled(
    a_pad_q: torch.Tensor,
    a_pad_sf: torch.Tensor,
    b_pad_q: torch.Tensor,
    b_pad_sf: torch.Tensor,
    tile_exp: torch.Tensor,
    num_active_tiles: torch.Tensor | None,
    *,
    max_tiles: int,
    out: torch.Tensor | None = None,
    gate_up_intermediate: int | None = None,
    gate_up_clamp: float | None = None,
) -> torch.Tensor:
    """Compute grouped C = A @ B[e]^T, optionally encoding clamped FC1 for replay.

    A saved expert range has an exact launch grid (num_active_tiles=None).
    Recompute may overlaunch and use the device-resident active tile count.
    Scales are linear or tiled as [..., rows/128, K/64, 128, 2].
    """
    boundary_grads = (True, True, True)
    if gate_up_clamp is not None:
        from moe_sm120_mxfp8_split.api import _clamp_boundary_grads

        if not gate_up_intermediate:
            raise ValueError(
                "clamped FC1 replay requires the logical intermediate size"
            )
        boundary_grads = _clamp_boundary_grads()
    num_experts, n_pad, k_pad = b_pad_q.shape
    m_pad = max_tiles * 128
    if out is None:
        out = torch.empty((m_pad, n_pad), dtype=torch.bfloat16, device=a_pad_q.device)
    if max_tiles == 0 or n_pad == 0:
        return out

    block_m, block_n, block_k = 128, 128, 64
    a_desc = TensorDescriptor.from_tensor(a_pad_q, [block_m, block_k])
    b_desc = TensorDescriptor.from_tensor(
        b_pad_q.view(num_experts * n_pad, k_pad), [block_n, block_k]
    )
    c_desc = TensorDescriptor.from_tensor(out, [block_m, block_n])

    grid = (max_tiles * (n_pad // block_n),)
    _grouped_mxfp8_nt_tma_kernel[grid](
        a_desc,
        a_pad_sf,
        b_desc,
        b_pad_sf,
        c_desc,
        tile_exp,
        num_active_tiles,
        N_PAD=n_pad,
        K_PAD=k_pad,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        GROUP_M=4,
        TILED_A_SF=a_pad_sf.ndim == 4,
        TILED_B_SF=b_pad_sf.ndim == 5,
        GATE_UP_INTERMEDIATE=gate_up_intermediate if gate_up_clamp is not None else 0,
        CLAMP_VAL=float(gate_up_clamp) if gate_up_clamp is not None else 0.0,
        CLAMP_BOUNDARY_GRADS=boundary_grads,
        num_warps=4,
        num_stages=3,
    )
    return out


# ---------------------------------------------------------------------------
# 6. Fused 32x32 SwiGLU Backward + d_topk + Row & Col Dual-Axis MXFP8 Quant
# ---------------------------------------------------------------------------


@triton.jit
def _decode_clamped_fc1(gate, up, limit):
    # Only K1 / replay's FP32 comparison decides saturation. A finite BF16
    # snapshot can round above a non-representable limit and still need grad.
    gate_m = (gate < float("inf")).to(tl.float32)
    up_m = (tl.abs(up) < float("inf")).to(tl.float32)
    gate_c = tl.minimum(gate, limit)
    up_c = tl.minimum(tl.maximum(up, -limit), limit)
    return gate_c, up_c, gate_m, up_m


@triton.jit
def _fused_swiglu_bwd_dual_quant_tiled_kernel(
    GateUp_ptr,
    DTilde_ptr,
    Weights_ptr,
    TileMStart_ptr,
    TileMEnd_ptr,
    DTopk_ptr,
    DGURowQ_ptr,
    DGURowSF_ptr,
    ActColQ_ptr,
    ActColSF_ptr,
    DGUColQ_ptr,
    DGUColSF_ptr,
    CLAMP_VAL,
    I: tl.constexpr,
    I_PAD: tl.constexpr,
    GU_PAD: tl.constexpr,
    HAS_CLAMP: tl.constexpr,
    NEED_DX: tl.constexpr,
    NEED_DW2: tl.constexpr,
    NEED_DW13: tl.constexpr,
):
    ib = tl.program_id(0)
    mb = tl.program_id(1)
    t_id = tl.program_id(2)

    m_tile_s = tl.load(TileMStart_ptr + t_id)
    if m_tile_s < 0:
        return
    m_end = tl.load(TileMEnd_ptr + t_id)

    offs_m_glob = m_tile_s + mb * 32 + tl.arange(0, 32)
    m_valid = offs_m_glob < m_end
    m_pad_rows = (t_id * 128 + mb * 32 + tl.arange(0, 32)).to(tl.int64)
    m_col_offs = (mb * 32 + tl.arange(0, 32)).to(tl.int64)
    offs_i = ib * 32 + tl.arange(0, 32)
    i_cols64 = offs_i.to(tl.int64)
    gu_sf_stride: tl.constexpr = GU_PAD // 32
    i_blocks: tl.constexpr = I // 32

    if ib < i_blocks:
        gate = tl.load(
            GateUp_ptr + m_pad_rows[:, None] * GU_PAD + i_cols64[None, :],
            mask=m_valid[:, None],
            other=0.0,
        ).to(tl.float32)
        up = tl.load(
            GateUp_ptr + m_pad_rows[:, None] * GU_PAD + (I + i_cols64)[None, :],
            mask=m_valid[:, None],
            other=0.0,
        ).to(tl.float32)
        dt = tl.load(
            DTilde_ptr + m_pad_rows[:, None] * I_PAD + i_cols64[None, :],
            mask=m_valid[:, None],
            other=0.0,
        ).to(tl.float32)

        if HAS_CLAMP:
            gate_c, up_c, gate_m, up_m = _decode_clamped_fc1(gate, up, CLAMP_VAL)
        else:
            gate_c = gate
            up_c = up
            gate_m = 1.0
            up_m = 1.0

        sig = tl.sigmoid(gate_c)
        silu = gate_c * sig
        act = tl.where(m_valid[:, None], silu * up_c, 0.0)

        part_dtopk = tl.sum(dt * act, axis=1)
        tl.atomic_add(DTopk_ptr + offs_m_glob, part_dtopk, mask=m_valid)

        if NEED_DW2:
            act_qc, act_sfc = _quant32_e4m3(tl.trans(act))
            act_rows = t_id.to(tl.int64) * I_PAD + i_cols64
            tl.store(
                ActColQ_ptr + act_rows[:, None] * 128 + m_col_offs[None, :], act_qc
            )
            tl.store(ActColSF_ptr + act_rows * 4 + mb, act_sfc)

        if NEED_DX or NEED_DW13:
            w = tl.load(Weights_ptr + offs_m_glob, mask=m_valid, other=0.0).to(
                tl.float32
            )
            d_act = w[:, None] * dt
            d_up = tl.where(m_valid[:, None], d_act * silu * up_m, 0.0)
            dsilu = sig * (1.0 + gate_c * (1.0 - sig))
            d_gate = tl.where(m_valid[:, None], d_act * up_c * dsilu * gate_m, 0.0)

            if NEED_DX:
                dg_qr, dg_sfr = _quant32_e4m3(d_gate)
                du_qr, du_sfr = _quant32_e4m3(d_up)
                tl.store(
                    DGURowQ_ptr + m_pad_rows[:, None] * GU_PAD + i_cols64[None, :],
                    dg_qr,
                )
                tl.store(DGURowSF_ptr + m_pad_rows * gu_sf_stride + ib, dg_sfr)
                tl.store(
                    DGURowQ_ptr
                    + m_pad_rows[:, None] * GU_PAD
                    + (I + i_cols64)[None, :],
                    du_qr,
                )
                tl.store(
                    DGURowSF_ptr + m_pad_rows * gu_sf_stride + (i_blocks + ib), du_sfr
                )

            if NEED_DW13:
                dg_qc, dg_sfc = _quant32_e4m3(tl.trans(d_gate))
                du_qc, du_sfc = _quant32_e4m3(tl.trans(d_up))
                dg_rows = t_id.to(tl.int64) * GU_PAD + i_cols64
                du_rows = t_id.to(tl.int64) * GU_PAD + (I + i_cols64)
                tl.store(
                    DGUColQ_ptr + dg_rows[:, None] * 128 + m_col_offs[None, :], dg_qc
                )
                tl.store(DGUColSF_ptr + dg_rows * 4 + mb, dg_sfc)
                tl.store(
                    DGUColQ_ptr + du_rows[:, None] * 128 + m_col_offs[None, :], du_qc
                )
                tl.store(DGUColSF_ptr + du_rows * 4 + mb, du_sfc)
    else:
        zero_q = tl.zeros((32, 32), dtype=tl.float8e4nv)
        id_sf = tl.full((32,), 127, dtype=tl.uint8)
        if NEED_DW2:
            act_rows = t_id.to(tl.int64) * I_PAD + i_cols64
            tl.store(
                ActColQ_ptr + act_rows[:, None] * 128 + m_col_offs[None, :], zero_q
            )
            tl.store(ActColSF_ptr + act_rows * 4 + mb, id_sf)
        pad_idx = ib - i_blocks
        for half in tl.static_range(0, 2):
            gu_blk = 2 * i_blocks + pad_idx * 2 + half
            if gu_blk < gu_sf_stride:
                gu_cols = gu_blk * 32 + tl.arange(0, 32).to(tl.int64)
                if NEED_DX:
                    tl.store(
                        DGURowQ_ptr + m_pad_rows[:, None] * GU_PAD + gu_cols[None, :],
                        zero_q,
                    )
                    tl.store(DGURowSF_ptr + m_pad_rows * gu_sf_stride + gu_blk, id_sf)
                if NEED_DW13:
                    gu_rows = t_id.to(tl.int64) * GU_PAD + gu_cols
                    tl.store(
                        DGUColQ_ptr + gu_rows[:, None] * 128 + m_col_offs[None, :],
                        zero_q,
                    )
                    tl.store(DGUColSF_ptr + gu_rows * 4 + mb, id_sf)


def fused_swiglu_bwd_dual_quant_tiled(
    gate_up: torch.Tensor,
    d_tilde: torch.Tensor,
    route_weights: torch.Tensor,
    tile_m_start: torch.Tensor,
    tile_m_end: torch.Tensor,
    *,
    total_m: int,
    max_tiles: int,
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
    torch.Tensor | None,
    torch.Tensor | None,
]:
    """Single-pass 32x32 SwiGLU backward + ``d_topk`` + row & col MXFP8 outputs (zero BF16 roundtrip)."""
    device = gate_up.device
    i_pad = round_up(intermediate, 128)
    gu_pad = round_up(2 * intermediate, 128)
    m_pad = max_tiles * 128

    d_topk = torch.zeros((total_m,), dtype=torch.float32, device=device)
    dgu_row_q = (
        torch.empty((m_pad, gu_pad), dtype=FP8_DTYPE, device=device)
        if need_dx
        else None
    )
    dgu_row_sf = (
        torch.empty((m_pad, gu_pad // 32), dtype=torch.uint8, device=device)
        if need_dx
        else None
    )
    act_col_q = (
        torch.empty((max_tiles * i_pad, 128), dtype=FP8_DTYPE, device=device)
        if need_dw2
        else None
    )
    act_col_sf = (
        torch.empty((max_tiles * i_pad, 4), dtype=torch.uint8, device=device)
        if need_dw2
        else None
    )
    dgu_col_q = (
        torch.empty((max_tiles * gu_pad, 128), dtype=FP8_DTYPE, device=device)
        if need_dw13
        else None
    )
    dgu_col_sf = (
        torch.empty((max_tiles * gu_pad, 4), dtype=torch.uint8, device=device)
        if need_dw13
        else None
    )

    if max_tiles == 0:
        return (
            d_topk,
            dgu_row_q,
            dgu_row_sf,
            act_col_q,
            act_col_sf,
            dgu_col_q,
            dgu_col_sf,
        )

    dummy = gate_up
    grid = (i_pad // 32, 4, max_tiles)
    _fused_swiglu_bwd_dual_quant_tiled_kernel[grid](
        gate_up,
        d_tilde,
        route_weights,
        tile_m_start,
        tile_m_end,
        d_topk,
        dgu_row_q if dgu_row_q is not None else dummy,
        dgu_row_sf if dgu_row_sf is not None else dummy,
        act_col_q if act_col_q is not None else dummy,
        act_col_sf if act_col_sf is not None else dummy,
        dgu_col_q if dgu_col_q is not None else dummy,
        dgu_col_sf if dgu_col_sf is not None else dummy,
        float(gate_up_clamp) if gate_up_clamp is not None else 0.0,
        I=intermediate,
        I_PAD=i_pad,
        GU_PAD=gu_pad,
        HAS_CLAMP=gate_up_clamp is not None,
        NEED_DX=need_dx,
        NEED_DW2=need_dw2,
        NEED_DW13=need_dw13,
        num_warps=4,
    )
    return (
        d_topk,
        dgu_row_q,
        dgu_row_sf,
        act_col_q,
        act_col_sf,
        dgu_col_q,
        dgu_col_sf,
    )


# ---------------------------------------------------------------------------
# 7. Flat-Loop Host-TMA 2-CTA/SM SM120 Grouped MXFP8 dW GEMM
# ---------------------------------------------------------------------------


@triton.jit
def _grouped_mxfp8_dw_flat_tma_kernel(
    a_desc,
    ASF_ptr,
    b_desc,
    BSF_ptr,
    TileOffs_ptr,
    DW_ptr,
    R_OUT,
    C_OUT,
    R_PAD: tl.constexpr,
    C_PAD: tl.constexpr,
    stride_dwe,
    stride_dwr,
    BLOCK_R: tl.constexpr,
    BLOCK_C: tl.constexpr,
    GROUP_R: tl.constexpr,
):
    """Compute ``dW[e, R_OUT, C_OUT]`` via pipelined flat-loop Host TMA on SM120."""
    pid_rc = tl.program_id(0)
    e = tl.program_id(1)

    num_pid_r: tl.constexpr = R_PAD // BLOCK_R
    num_pid_c: tl.constexpr = C_PAD // BLOCK_C
    num_in_grp = GROUP_R * num_pid_c
    grp_id = pid_rc // num_in_grp
    first_r = grp_id * GROUP_R
    grp_sz = tl.minimum(num_pid_r - first_r, GROUP_R)
    pid_r = first_r + ((pid_rc % num_in_grp) % grp_sz)
    pid_c = (pid_rc % num_in_grp) // grp_sz

    offs_r = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
    offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    offs_sf2 = tl.arange(0, 2)

    t_start = tl.load(TileOffs_ptr + e)
    t_end = tl.load(TileOffs_ptr + e + 1)
    num_steps = (t_end - t_start) * 2

    acc = tl.zeros((BLOCK_R, BLOCK_C), dtype=tl.float32)
    for step in range(num_steps):
        t_id = t_start + (step >> 1)
        sub = step & 1
        a_row = t_id * R_PAD + pid_r * BLOCK_R
        b_row = t_id * C_PAD + pid_c * BLOCK_C
        a = a_desc.load([a_row, sub * 64])
        b = b_desc.load([b_row, sub * 64])
        a_sf = tl.load(
            ASF_ptr
            + (t_id.to(tl.int64) * R_PAD + offs_r[:, None].to(tl.int64)) * 4
            + (sub * 2 + offs_sf2[None, :])
        )
        b_sf = tl.load(
            BSF_ptr
            + (t_id.to(tl.int64) * C_PAD + offs_c[:, None].to(tl.int64)) * 4
            + (sub * 2 + offs_sf2[None, :])
        )
        acc = tl.dot_scaled(a, a_sf, "e4m3", tl.trans(b), b_sf, "e4m3", acc)

    r_valid = offs_r < R_OUT
    c_valid = offs_c < C_OUT
    dw_ptrs = (
        DW_ptr
        + e.to(tl.int64) * stride_dwe
        + offs_r[:, None].to(tl.int64) * stride_dwr
        + offs_c[None, :].to(tl.int64)
    )
    tl.store(dw_ptrs, acc.to(tl.bfloat16), mask=r_valid[:, None] & c_valid[None, :])


def grouped_mxfp8_dw_gemm_tiled(
    a_col_q: torch.Tensor,
    a_col_sf: torch.Tensor,
    b_col_q: torch.Tensor,
    b_col_sf: torch.Tensor,
    tile_offs: torch.Tensor,
    *,
    num_experts: int,
    r_out: int,
    c_out: int,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute grouped weight gradient ``dW[E, r_out, c_out]`` via Host TMA on SM120."""
    device = a_col_q.device
    if out is None:
        out = torch.empty(
            (num_experts, r_out, c_out), dtype=torch.bfloat16, device=device
        )
    if a_col_q.shape[0] == 0:
        out.zero_()
        return out

    r_pad = round_up(r_out, 128)
    c_pad = round_up(c_out, 128)
    a_desc = TensorDescriptor.from_tensor(a_col_q, [128, 64])
    b_desc = TensorDescriptor.from_tensor(b_col_q, [128, 64])

    grid = ((r_pad // 128) * (c_pad // 128), num_experts)
    _grouped_mxfp8_dw_flat_tma_kernel[grid](
        a_desc,
        a_col_sf,
        b_desc,
        b_col_sf,
        tile_offs,
        out,
        r_out,
        c_out,
        R_PAD=r_pad,
        C_PAD=c_pad,
        stride_dwe=out.stride(0),
        stride_dwr=out.stride(1),
        BLOCK_R=128,
        BLOCK_C=128,
        GROUP_R=4,
        num_warps=4,
        num_stages=3,
    )
    return out


# ---------------------------------------------------------------------------
# 8. Zero-Recompute Pool-Aligned Gather/Quant & Packed SwiGLU Backward Kernels
# ---------------------------------------------------------------------------


@triton.jit
def _fused_gather_dy_quant_pool_bf16_kernel(
    GU_ptr,
    PoolSrcMeta_ptr,
    PoolTopkW_ptr,
    PtToURecv_ptr,
    TilePoolStart_ptr,
    TileValidM_ptr,
    MPadRowKey_ptr,
    GRowQ_ptr,
    GRowSF_ptr,
    GWColQ_ptr,
    GWColSF_ptr,
    D,
    NUM_SRC_ROWS,
    MAX_TOKENS,
    stride_gum,
    D_PAD: tl.constexpr,
    IS_MULTI_RANK: tl.constexpr,
    NEED_GW_COL: tl.constexpr,
):
    """Gather BF16 ``dY`` using K1 pool routing metadata and emit row & M-col MXFP8."""
    cb = tl.program_id(0)
    mb = tl.program_id(1)
    t_id = tl.program_id(2)

    pool_s = tl.load(TilePoolStart_ptr + t_id)
    valid_m = tl.load(TileValidM_ptr + t_id)

    in_tile_m = mb * 32 + tl.arange(0, 32)
    m_valid = in_tile_m < valid_m
    pool_rows = (pool_s + in_tile_m).to(tl.int64)
    m_pad_rows = (t_id * 128 + in_tile_m).to(tl.int64)

    offs_d = cb * 32 + tl.arange(0, 32)
    d_valid = offs_d < D
    d_cols64 = offs_d.to(tl.int64)
    sf_stride: tl.constexpr = D_PAD // 32
    m_col_offs = (mb * 32 + tl.arange(0, 32)).to(tl.int64)
    col_rows = t_id.to(tl.int64) * D_PAD + d_cols64

    if cb * 32 < D:
        meta = tl.load(PoolSrcMeta_ptr + pool_rows, mask=m_valid, other=0)
        src_tok = (meta & 0xFFFFFFFF).to(tl.int32)
        if IS_MULTI_RANK:
            src_rank = ((meta >> 48) & 0xFFFF).to(tl.int32)
            row_key = tl.load(
                PtToURecv_ptr
                + src_rank.to(tl.int64) * MAX_TOKENS
                + src_tok.to(tl.int64),
                mask=m_valid,
                other=NUM_SRC_ROWS,
            )
        else:
            row_key = tl.where(m_valid, src_tok, NUM_SRC_ROWS)

        if cb == 0:
            tl.store(
                MPadRowKey_ptr + m_pad_rows,
                tl.where(m_valid, row_key, NUM_SRC_ROWS),
            )

        safe_r = tl.where(m_valid, row_key, 0).to(tl.int64)
        g_tile = tl.load(
            GU_ptr + safe_r[:, None] * stride_gum + d_cols64[None, :],
            mask=m_valid[:, None] & d_valid[None, :],
            other=0.0,
        ).to(tl.float32)

        gq_r, gsf_r = _quant32_e4m3(g_tile)
        tl.store(GRowQ_ptr + m_pad_rows[:, None] * D_PAD + d_cols64[None, :], gq_r)
        _store_m128_k64_sf(GRowSF_ptr, t_id, in_tile_m, cb, gsf_r, sf_stride)

        if NEED_GW_COL:
            w = tl.load(PoolTopkW_ptr + pool_rows, mask=m_valid, other=0.0).to(
                tl.float32
            )
            gwq_c, gwsf_c = _quant32_e4m3(tl.trans(g_tile * w[:, None]))
            tl.store(GWColQ_ptr + col_rows[:, None] * 128 + m_col_offs[None, :], gwq_c)
            tl.store(GWColSF_ptr + col_rows * 4 + mb, gwsf_c)
    else:
        zero_q = tl.zeros((32, 32), dtype=tl.float8e4nv)
        id_sf = tl.full((32,), 127, dtype=tl.uint8)
        tl.store(GRowQ_ptr + m_pad_rows[:, None] * D_PAD + d_cols64[None, :], zero_q)
        _store_m128_k64_sf(GRowSF_ptr, t_id, in_tile_m, cb, id_sf, sf_stride)
        if NEED_GW_COL:
            tl.store(GWColQ_ptr + col_rows[:, None] * 128 + m_col_offs[None, :], zero_q)
            tl.store(GWColSF_ptr + col_rows * 4 + mb, id_sf)


def _column_pair(
    tiles: int,
    width: int,
    device: torch.device,
    enabled: bool,
    out: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Allocate M128 column data or reuse a range of the full dW input."""
    if not enabled:
        return None, None
    if out is not None:
        return out
    return (
        torch.empty((tiles * width, 128), dtype=FP8_DTYPE, device=device),
        torch.empty((tiles * width, 4), dtype=torch.uint8, device=device),
    )


def fused_gather_dy_quant_pool_bf16(
    g_u: torch.Tensor,
    pool_src_meta: torch.Tensor,
    pool_topk_w: torch.Tensor,
    pt_to_urecv: torch.Tensor | None,
    tile_pool_start: torch.Tensor,
    tile_valid_m: torch.Tensor,
    *,
    num_src_rows: int,
    max_tokens_per_rank: int,
    max_tiles: int,
    hidden: int,
    need_gw_col: bool,
    out_key: torch.Tensor | None = None,
    out_gw: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    """Gather BF16 ``dY`` per K1 pool tile, populate ``m_pad_row_key``, and quantize to MXFP8."""
    device = g_u.device
    d_pad = round_up(hidden, 128)
    m_pad = max_tiles * 128

    m_pad_row_key = (
        out_key
        if out_key is not None
        else torch.empty((m_pad,), dtype=torch.int32, device=device)
    )
    g_row_q = torch.empty((m_pad, d_pad), dtype=FP8_DTYPE, device=device)
    g_row_sf = torch.empty(
        (max_tiles, d_pad // 64, 128, 2), dtype=torch.uint8, device=device
    )
    gw_col_q, gw_col_sf = _column_pair(max_tiles, d_pad, device, need_gw_col, out_gw)

    if max_tiles == 0:
        return m_pad_row_key, g_row_q, g_row_sf, gw_col_q, gw_col_sf

    is_multi_rank = pt_to_urecv is not None
    dummy_q = g_row_q
    dummy_sf = g_row_sf
    grid = (d_pad // 32, 4, max_tiles)
    _fused_gather_dy_quant_pool_bf16_kernel[grid](
        g_u,
        pool_src_meta,
        pool_topk_w,
        pt_to_urecv if is_multi_rank else tile_pool_start,
        tile_pool_start,
        tile_valid_m,
        m_pad_row_key,
        g_row_q,
        g_row_sf,
        gw_col_q if gw_col_q is not None else dummy_q,
        gw_col_sf if gw_col_sf is not None else dummy_sf,
        hidden,
        num_src_rows,
        max_tokens_per_rank,
        stride_gum=g_u.stride(0),
        D_PAD=d_pad,
        IS_MULTI_RANK=is_multi_rank,
        NEED_GW_COL=need_gw_col,
        num_warps=4,
    )
    return m_pad_row_key, g_row_q, g_row_sf, gw_col_q, gw_col_sf


@triton.jit
def _fused_swiglu_bwd_packed_dual_quant_tiled_kernel(
    GateUpPacked_ptr,
    DTilde_ptr,
    PoolTopkW_ptr,
    PoolSrcMeta_ptr,
    MPadRowKey_ptr,
    TilePoolStart_ptr,
    TileValidM_ptr,
    DTopkRow_ptr,
    DGURowQ_ptr,
    DGURowSF_ptr,
    ActColQ_ptr,
    ActColSF_ptr,
    DGUColQ_ptr,
    DGUColSF_ptr,
    stride_gum,
    CLAMP_VAL,
    TOP_K: tl.constexpr,
    I: tl.constexpr,
    I_PAD: tl.constexpr,
    GU_PAD: tl.constexpr,
    HAS_CLAMP: tl.constexpr,
    NEED_DTOPK: tl.constexpr,
    NEED_DX: tl.constexpr,
    NEED_DW2: tl.constexpr,
    NEED_DW13: tl.constexpr,
):
    """Unpack forward-saved ``bf16x2 (gate, up)``, run SwiGLU bwd, and emit dual-axis MXFP8."""
    ib = tl.program_id(0)
    mb = tl.program_id(1)
    t_id = tl.program_id(2)

    pool_s = tl.load(TilePoolStart_ptr + t_id)
    valid_m = tl.load(TileValidM_ptr + t_id)

    in_tile_m = mb * 32 + tl.arange(0, 32)
    m_valid = in_tile_m < valid_m
    pool_rows = (pool_s + in_tile_m).to(tl.int64)
    m_pad_rows = (t_id * 128 + in_tile_m).to(tl.int64)
    m_col_offs = (mb * 32 + tl.arange(0, 32)).to(tl.int64)
    offs_i = ib * 32 + tl.arange(0, 32)
    i_cols64 = offs_i.to(tl.int64)
    gu_sf_stride: tl.constexpr = GU_PAD // 32
    i_blocks: tl.constexpr = I // 32

    if ib < i_blocks:
        packed_i32 = tl.load(
            GateUpPacked_ptr + pool_rows[:, None] * stride_gum + i_cols64[None, :],
            mask=m_valid[:, None],
            other=0,
        )
        packed_u32 = packed_i32.to(tl.uint32, bitcast=True)
        gate = (packed_u32 << 16).to(tl.float32, bitcast=True)
        up = (packed_u32 & 0xFFFF0000).to(tl.float32, bitcast=True)

        dt = tl.load(
            DTilde_ptr + m_pad_rows[:, None] * I_PAD + i_cols64[None, :],
            mask=m_valid[:, None],
            other=0.0,
        ).to(tl.float32)

        if HAS_CLAMP:
            gate_c, up_c, gate_m, up_m = _decode_clamped_fc1(gate, up, CLAMP_VAL)
        else:
            gate_c = gate
            up_c = up
            gate_m = 1.0
            up_m = 1.0

        sig = tl.sigmoid(gate_c)
        silu = gate_c * sig
        act = tl.where(m_valid[:, None], silu * up_c, 0.0)

        if NEED_DTOPK:
            part_dtopk = tl.sum(dt * act, axis=1)
            meta = tl.load(PoolSrcMeta_ptr + pool_rows, mask=m_valid, other=0)
            src_topk = ((meta >> 32) & 0xFFFF).to(tl.int64)
            row_key = tl.load(MPadRowKey_ptr + m_pad_rows, mask=m_valid, other=0).to(
                tl.int64
            )
            tl.atomic_add(
                DTopkRow_ptr + row_key * TOP_K + src_topk, part_dtopk, mask=m_valid
            )

        if NEED_DW2:
            act_qc, act_sfc = _quant32_e4m3(tl.trans(act))
            act_rows = t_id.to(tl.int64) * I_PAD + i_cols64
            tl.store(
                ActColQ_ptr + act_rows[:, None] * 128 + m_col_offs[None, :], act_qc
            )
            tl.store(ActColSF_ptr + act_rows * 4 + mb, act_sfc)

        if NEED_DX or NEED_DW13:
            w = tl.load(PoolTopkW_ptr + pool_rows, mask=m_valid, other=0.0).to(
                tl.float32
            )
            d_act = w[:, None] * dt
            d_up = tl.where(m_valid[:, None], d_act * silu * up_m, 0.0)
            dsilu = sig * (1.0 + gate_c * (1.0 - sig))
            d_gate = tl.where(m_valid[:, None], d_act * up_c * dsilu * gate_m, 0.0)

            if NEED_DX:
                dg_qr, dg_sfr = _quant32_e4m3(d_gate)
                du_qr, du_sfr = _quant32_e4m3(d_up)
                tl.store(
                    DGURowQ_ptr + m_pad_rows[:, None] * GU_PAD + i_cols64[None, :],
                    dg_qr,
                )
                _store_m128_k64_sf(
                    DGURowSF_ptr, t_id, in_tile_m, ib, dg_sfr, gu_sf_stride
                )
                tl.store(
                    DGURowQ_ptr
                    + m_pad_rows[:, None] * GU_PAD
                    + (I + i_cols64)[None, :],
                    du_qr,
                )
                _store_m128_k64_sf(
                    DGURowSF_ptr, t_id, in_tile_m, i_blocks + ib, du_sfr, gu_sf_stride
                )

            if NEED_DW13:
                dg_qc, dg_sfc = _quant32_e4m3(tl.trans(d_gate))
                du_qc, du_sfc = _quant32_e4m3(tl.trans(d_up))
                dg_rows = t_id.to(tl.int64) * GU_PAD + i_cols64
                du_rows = t_id.to(tl.int64) * GU_PAD + (I + i_cols64)
                tl.store(
                    DGUColQ_ptr + dg_rows[:, None] * 128 + m_col_offs[None, :], dg_qc
                )
                tl.store(DGUColSF_ptr + dg_rows * 4 + mb, dg_sfc)
                tl.store(
                    DGUColQ_ptr + du_rows[:, None] * 128 + m_col_offs[None, :], du_qc
                )
                tl.store(DGUColSF_ptr + du_rows * 4 + mb, du_sfc)
    else:
        zero_q = tl.zeros((32, 32), dtype=tl.float8e4nv)
        id_sf = tl.full((32,), 127, dtype=tl.uint8)
        if NEED_DW2:
            act_rows = t_id.to(tl.int64) * I_PAD + i_cols64
            tl.store(
                ActColQ_ptr + act_rows[:, None] * 128 + m_col_offs[None, :], zero_q
            )
            tl.store(ActColSF_ptr + act_rows * 4 + mb, id_sf)
        pad_idx = ib - i_blocks
        for half in tl.static_range(0, 2):
            gu_blk = 2 * i_blocks + pad_idx * 2 + half
            if gu_blk < gu_sf_stride:
                gu_cols = gu_blk * 32 + tl.arange(0, 32).to(tl.int64)
                if NEED_DX:
                    tl.store(
                        DGURowQ_ptr + m_pad_rows[:, None] * GU_PAD + gu_cols[None, :],
                        zero_q,
                    )
                    _store_m128_k64_sf(
                        DGURowSF_ptr, t_id, in_tile_m, gu_blk, id_sf, gu_sf_stride
                    )
                if NEED_DW13:
                    gu_rows = t_id.to(tl.int64) * GU_PAD + gu_cols
                    tl.store(
                        DGUColQ_ptr + gu_rows[:, None] * 128 + m_col_offs[None, :],
                        zero_q,
                    )
                    tl.store(DGUColSF_ptr + gu_rows * 4 + mb, id_sf)


def fused_swiglu_bwd_packed_dual_quant_tiled(
    gate_up_packed: torch.Tensor,
    d_tilde: torch.Tensor,
    pool_topk_w: torch.Tensor,
    pool_src_meta: torch.Tensor,
    m_pad_row_key: torch.Tensor,
    tile_pool_start: torch.Tensor,
    tile_valid_m: torch.Tensor,
    *,
    num_dtopk_rows: int,
    top_k: int,
    max_tiles: int,
    intermediate: int,
    gate_up_clamp: float | None,
    need_dtopk: bool,
    need_dx: bool,
    need_dw2: bool,
    need_dw13: bool,
    out_dtopk: torch.Tensor | None = None,
    out_act: tuple[torch.Tensor, torch.Tensor] | None = None,
    out_dgu: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    """Single-pass SwiGLU bwd from forward-saved ``bf16x2 (gate, up)`` + dual-axis MXFP8."""
    device = d_tilde.device
    i_pad = round_up(intermediate, 128)
    gu_pad = round_up(2 * intermediate, 128)
    m_pad = max_tiles * 128

    dtopk_row = out_dtopk
    if need_dtopk and dtopk_row is None:
        dtopk_row = torch.zeros(
            (num_dtopk_rows, top_k), dtype=torch.float32, device=device
        )
    dgu_row_q = (
        torch.empty((m_pad, gu_pad), dtype=FP8_DTYPE, device=device)
        if need_dx
        else None
    )
    dgu_row_sf = (
        torch.empty((max_tiles, gu_pad // 64, 128, 2), dtype=torch.uint8, device=device)
        if need_dx
        else None
    )
    act_col_q, act_col_sf = _column_pair(max_tiles, i_pad, device, need_dw2, out_act)
    dgu_col_q, dgu_col_sf = _column_pair(max_tiles, gu_pad, device, need_dw13, out_dgu)

    if max_tiles == 0:
        return (
            dtopk_row,
            dgu_row_q,
            dgu_row_sf,
            act_col_q,
            act_col_sf,
            dgu_col_q,
            dgu_col_sf,
        )

    dummy = d_tilde
    grid = (i_pad // 32, 4, max_tiles)
    _fused_swiglu_bwd_packed_dual_quant_tiled_kernel[grid](
        gate_up_packed,
        d_tilde,
        pool_topk_w,
        pool_src_meta,
        m_pad_row_key,
        tile_pool_start,
        tile_valid_m,
        dtopk_row if dtopk_row is not None else dummy,
        dgu_row_q if dgu_row_q is not None else dummy,
        dgu_row_sf if dgu_row_sf is not None else dummy,
        act_col_q if act_col_q is not None else dummy,
        act_col_sf if act_col_sf is not None else dummy,
        dgu_col_q if dgu_col_q is not None else dummy,
        dgu_col_sf if dgu_col_sf is not None else dummy,
        gate_up_packed.stride(0),
        float(gate_up_clamp) if gate_up_clamp is not None else 0.0,
        TOP_K=top_k,
        I=intermediate,
        I_PAD=i_pad,
        GU_PAD=gu_pad,
        HAS_CLAMP=gate_up_clamp is not None,
        NEED_DTOPK=need_dtopk,
        NEED_DX=need_dx,
        NEED_DW2=need_dw2,
        NEED_DW13=need_dw13,
        num_warps=4,
    )
    return (
        dtopk_row,
        dgu_row_q,
        dgu_row_sf,
        act_col_q,
        act_col_sf,
        dgu_col_q,
        dgu_col_sf,
    )


@triton.jit
def _gather_x_col_quant_bf16_kernel(
    XU_ptr,
    MPadRowKey_ptr,
    XColQ_ptr,
    XColSF_ptr,
    D,
    NUM_SRC_ROWS,
    stride_xum,
    D_PAD: tl.constexpr,
):
    """Gather BF16 ``X`` after background A2A and emit M-transposed MXFP8 for ``dW13``."""
    cb = tl.program_id(0)
    mb = tl.program_id(1)
    t_id = tl.program_id(2)

    in_tile_m = mb * 32 + tl.arange(0, 32)
    m_pad_rows = (t_id * 128 + in_tile_m).to(tl.int64)
    offs_d = cb * 32 + tl.arange(0, 32)
    d_cols64 = offs_d.to(tl.int64)
    m_col_offs = (mb * 32 + tl.arange(0, 32)).to(tl.int64)
    col_rows = t_id.to(tl.int64) * D_PAD + d_cols64

    if cb * 32 < D:
        row_key = tl.load(MPadRowKey_ptr + m_pad_rows)
        m_valid = row_key < NUM_SRC_ROWS
        safe_r = tl.where(m_valid, row_key, 0).to(tl.int64)
        x_tile = tl.load(
            XU_ptr + safe_r[:, None] * stride_xum + d_cols64[None, :],
            mask=m_valid[:, None] & (offs_d[None, :] < D),
            other=0.0,
        ).to(tl.float32)
        xq_c, xsf_c = _quant32_e4m3(tl.trans(x_tile))
        tl.store(XColQ_ptr + col_rows[:, None] * 128 + m_col_offs[None, :], xq_c)
        tl.store(XColSF_ptr + col_rows * 4 + mb, xsf_c)
    else:
        zero_q = tl.zeros((32, 32), dtype=tl.float8e4nv)
        id_sf = tl.full((32,), 127, dtype=tl.uint8)
        tl.store(XColQ_ptr + col_rows[:, None] * 128 + m_col_offs[None, :], zero_q)
        tl.store(XColSF_ptr + col_rows * 4 + mb, id_sf)


def gather_x_col_quant_bf16(
    x_u: torch.Tensor,
    m_pad_row_key: torch.Tensor,
    *,
    num_src_rows: int,
    max_tiles: int,
    hidden: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather BF16 ``X`` into M128-transposed MXFP8 ``(x_col_q, x_col_sf)`` for ``dW13``."""
    device = x_u.device
    d_pad = round_up(hidden, 128)
    x_col_q = torch.empty((max_tiles * d_pad, 128), dtype=FP8_DTYPE, device=device)
    x_col_sf = torch.empty((max_tiles * d_pad, 4), dtype=torch.uint8, device=device)
    if max_tiles == 0:
        return x_col_q, x_col_sf

    grid = (d_pad // 32, 4, max_tiles)
    _gather_x_col_quant_bf16_kernel[grid](
        x_u,
        m_pad_row_key,
        x_col_q,
        x_col_sf,
        hidden,
        num_src_rows,
        stride_xum=x_u.stride(0),
        D_PAD=d_pad,
        num_warps=4,
    )
    return x_col_q, x_col_sf


__all__ = [
    "build_m128_tile_schedule",
    "fused_gather_dual_quant_bf16",
    "fused_gather_dy_quant_pool_bf16",
    "fused_swiglu_bwd_dual_quant_tiled",
    "fused_swiglu_bwd_packed_dual_quant_tiled",
    "gather_x_col_quant_bf16",
    "grouped_mxfp8_dw_gemm_tiled",
    "grouped_mxfp8_nt_gemm_tiled",
    "quantize_2d_mxfp8",
    "quantize_3d_rowwise_mxfp8",
    "transpose_and_quantize_3d_mxfp8",
]
