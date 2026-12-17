"""SM120 MXFP8 Expert-Parallel autograd runtime with strict single-quantization
BF16 backward dispatch and dual-overlapped TMA MXFP8 compute."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist
import triton
import triton.language as tl

from .training_kernels import (
    build_m128_tile_schedule,
    fused_gather_dual_quant_bf16,
    fused_swiglu_bwd_dual_quant_tiled,
    grouped_mxfp8_dw_gemm_tiled,
    grouped_mxfp8_nt_gemm_tiled,
    quantize_3d_rowwise_mxfp8,
    transpose_and_quantize_3d_mxfp8,
)
from .weights import FP8_DTYPE, SCALE_BLOCK, round_up


# ---------------------------------------------------------------------------
# Helper Triton Kernels: Deduplicated BF16 (x, dY) Pack & Deterministic CSR Sum
# ---------------------------------------------------------------------------


@triton.jit
def _gather_pack_bf16_pair_kernel(
    TokIdx_ptr,
    X_ptr,
    G_ptr,
    Out_ptr,
    U,
    D,
    stride_xm,
    stride_gm,
    stride_outm,
    BLOCK_COL: tl.constexpr,
):
    """Gather deduplicated BF16 ``x[t]`` and ``g[t]`` into ``Out[u, 2 * D]``."""
    u = tl.program_id(0)
    pid_c = tl.program_id(1)
    if u >= U:
        return
    cols = pid_c * BLOCK_COL + tl.arange(0, BLOCK_COL)
    in_d = cols < D

    u64 = u.to(tl.int64)
    t64 = tl.load(TokIdx_ptr + u64).to(tl.int64)
    out_row = Out_ptr + u64 * stride_outm

    x_val = tl.load(X_ptr + t64 * stride_xm + cols, mask=in_d, other=0.0)
    g_val = tl.load(G_ptr + t64 * stride_gm + cols, mask=in_d, other=0.0)
    tl.store(out_row + cols, x_val, mask=in_d)
    tl.store(out_row + D + cols, g_val, mask=in_d)


@triton.jit
def _csr_reduce_rows_bf16_kernel(
    Src_ptr,
    Perm_ptr,
    RowMap_ptr,
    CSROffs_ptr,
    Dst_ptr,
    N_DST,
    D,
    stride_srcm,
    stride_dstm,
    HAS_ROW_MAP: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    dst_r = tl.program_id(0)
    pid_d = tl.program_id(1)
    if dst_r >= N_DST:
        return

    cols = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    col_valid = cols < D

    s = tl.load(CSROffs_ptr + dst_r)
    e = tl.load(CSROffs_ptr + dst_r + 1)

    acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
    for idx in range(s, e):
        logical_r = tl.load(Perm_ptr + idx)
        if HAS_ROW_MAP:
            src_r = tl.load(RowMap_ptr + logical_r).to(tl.int64)
        else:
            src_r = logical_r.to(tl.int64)
        val = tl.load(
            Src_ptr + src_r * stride_srcm + cols, mask=col_valid, other=0.0
        ).to(tl.float32)
        acc += val

    tl.store(
        Dst_ptr + dst_r.to(tl.int64) * stride_dstm + cols,
        acc.to(tl.bfloat16),
        mask=col_valid,
    )


def _csr_reduce_rows_bf16(
    src_bf16: torch.Tensor,
    row_keys: torch.Tensor,
    num_dst_rows: int,
    cols: int,
    *,
    row_map: torch.Tensor | None = None,
) -> torch.Tensor:
    """Deterministically sum ``src_bf16`` rows grouped by ``row_keys in [0, num_dst_rows)``."""
    device = src_bf16.device
    dst = torch.empty((num_dst_rows, cols), dtype=torch.bfloat16, device=device)
    if num_dst_rows == 0:
        return dst
    if row_keys.numel() == 0:
        dst.zero_()
        return dst

    sorted_keys, perm = torch.sort(row_keys)
    counts = torch.bincount(sorted_keys.to(torch.int64), minlength=num_dst_rows).to(
        torch.int32
    )
    csr_offs = torch.zeros((num_dst_rows + 1,), dtype=torch.int32, device=device)
    csr_offs[1:] = torch.cumsum(counts, dim=0)

    has_map = row_map is not None
    perm_i32 = perm.to(torch.int32)
    block_d = 256
    grid = (num_dst_rows, triton.cdiv(cols, block_d))
    _csr_reduce_rows_bf16_kernel[grid](
        src_bf16,
        perm_i32,
        row_map if has_map else perm_i32,
        csr_offs,
        dst,
        num_dst_rows,
        cols,
        stride_srcm=src_bf16.stride(0),
        stride_dstm=dst.stride(0),
        HAS_ROW_MAP=has_map,
        BLOCK_D=block_d,
        num_warps=4,
    )
    return dst


@triton.jit
def _expand_peer_base_kernel(
    PeerCounts_ptr,
    PeerBaseVal_ptr,
    Out_ptr,
    WORLD_SIZE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Populate ``Out[m] = PeerBaseVal[p]`` for each peer segment ``p`` of length ``PeerCounts[p]``."""
    p = tl.program_id(0)
    blk = tl.program_id(1)
    if p >= WORLD_SIZE:
        return
    cnt = tl.load(PeerCounts_ptr + p)
    pos = blk * BLOCK + tl.arange(0, BLOCK)
    if blk * BLOCK >= cnt:
        return
    m_offset = tl.zeros((), dtype=tl.int32)
    for prev in range(WORLD_SIZE):
        if prev < p:
            m_offset += tl.load(PeerCounts_ptr + prev)
    base_val = tl.load(PeerBaseVal_ptr + p)
    tl.store(Out_ptr + (m_offset + pos), base_val, mask=pos < cnt)


# ---------------------------------------------------------------------------
# Process-wide Shared Backward Scratch & Communication Stream Pool
# ---------------------------------------------------------------------------


@dataclass
class _BackwardSharedScratch:
    w13_row_q: torch.Tensor
    w13_row_sf: torch.Tensor
    w2_col_q: torch.Tensor
    w2_col_sf: torch.Tensor
    w13_col_q: torch.Tensor
    w13_col_sf: torch.Tensor
    comm_stream: torch.cuda.Stream
    cached_key: tuple[int, int, int, int] | None = None


_BWD_SCRATCH_POOL: dict[tuple[int, int, int, int], _BackwardSharedScratch] = {}


def _get_backward_shared_scratch(
    device: torch.device,
    local_experts: int,
    hidden: int,
    intermediate: int,
) -> _BackwardSharedScratch:
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    key = (dev_idx, local_experts, hidden, intermediate)
    entry = _BWD_SCRATCH_POOL.get(key)
    if entry is not None:
        return entry

    d_pad128 = round_up(hidden, 128)
    i_pad128 = round_up(intermediate, 128)
    gu_pad128 = round_up(2 * intermediate, 128)

    with torch.cuda.device(dev_idx):
        entry = _BackwardSharedScratch(
            w13_row_q=torch.empty(
                (local_experts, gu_pad128, d_pad128), dtype=FP8_DTYPE, device=device
            ),
            w13_row_sf=torch.empty(
                (local_experts, gu_pad128, d_pad128 // SCALE_BLOCK),
                dtype=torch.uint8,
                device=device,
            ),
            w2_col_q=torch.empty(
                (local_experts, i_pad128, d_pad128), dtype=FP8_DTYPE, device=device
            ),
            w2_col_sf=torch.empty(
                (local_experts, i_pad128, d_pad128 // SCALE_BLOCK),
                dtype=torch.uint8,
                device=device,
            ),
            w13_col_q=torch.empty(
                (local_experts, d_pad128, gu_pad128), dtype=FP8_DTYPE, device=device
            ),
            w13_col_sf=torch.empty(
                (local_experts, d_pad128, gu_pad128 // SCALE_BLOCK),
                dtype=torch.uint8,
                device=device,
            ),
            comm_stream=torch.cuda.Stream(device=device, priority=-1),
        )
    _BWD_SCRATCH_POOL[key] = entry
    return entry


def _prepare_backward_weights(
    w13: torch.Tensor,
    w2: torch.Tensor,
    scratch: _BackwardSharedScratch,
    *,
    need_dx: bool,
) -> None:
    sig = (w13.data_ptr(), w13._version, w2.data_ptr(), w2._version)
    if scratch.cached_key == sig:
        return

    quantize_3d_rowwise_mxfp8(
        w13, out_q=scratch.w13_row_q, out_sf=scratch.w13_row_sf
    )
    transpose_and_quantize_3d_mxfp8(
        w2, out_qt=scratch.w2_col_q, out_sft=scratch.w2_col_sf
    )
    if need_dx:
        transpose_and_quantize_3d_mxfp8(
            w13, out_qt=scratch.w13_col_q, out_sft=scratch.w13_col_sf
        )
        scratch.cached_key = sig
    else:
        scratch.cached_key = None


# ---------------------------------------------------------------------------
# Expert-Local SM120 MXFP8 Backward Core (shared by EP=1 and EP>1)
# ---------------------------------------------------------------------------


def _run_expert_local_compute_pre_dw(
    x_u_bf16: torch.Tensor,
    g_u_bf16: torch.Tensor,
    gather_u_idx: torch.Tensor,
    w_sorted: torch.Tensor,
    offs: torch.Tensor,
    scratch: _BackwardSharedScratch,
    *,
    m_recv: int,
    local_experts: int,
    hidden: int,
    intermediate: int,
    gate_up_clamp: float | None,
    need_dx: bool,
    need_dw2: bool,
    need_dw13: bool,
) -> tuple[
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor,
    torch.Tensor,
    int,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    """Single-quantization FC1 recompute, FC2 dAct, 32x32 SwiGLU bwd, and FC1 dX."""
    tile_offs, tile_exp, tile_m_start, tile_m_end, num_active_tiles, max_tiles = (
        build_m128_tile_schedule(offs, total_m=m_recv, num_experts=local_experts)
    )

    if max_tiles == 0:
        d_topk_empty = torch.empty((0,), dtype=torch.float32, device=offs.device)
        m_pad_empty = torch.empty((0,), dtype=torch.int32, device=offs.device)
        return (
            d_topk_empty,
            None,
            m_pad_empty,
            tile_offs,
            0,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )

    # 1. Single-pass BF16 gather + dual-axis (row & col) MXFP8 quantization (zero double-quant)
    (
        m_pad_row,
        x_row_q,
        x_row_sf,
        g_row_q,
        g_row_sf,
        x_col_q,
        x_col_sf,
        gw_col_q,
        gw_col_sf,
    ) = fused_gather_dual_quant_bf16(
        x_u_bf16,
        g_u_bf16,
        gather_u_idx,
        w_sorted,
        tile_m_start,
        tile_m_end,
        total_m=m_recv,
        max_tiles=max_tiles,
        hidden=hidden,
        need_x_col=need_dw13,
        need_gw_col=need_dw2,
    )

    # 2. Recompute FC1 via Host TMA: gate_up [M_pad, GU_pad] = X_row @ W13^T
    gate_up = grouped_mxfp8_nt_gemm_tiled(
        x_row_q,
        x_row_sf,
        scratch.w13_row_q,
        scratch.w13_row_sf,
        tile_exp,
        num_active_tiles,
        max_tiles=max_tiles,
    )
    del x_row_q, x_row_sf

    # 3. FC2 unweighted input gradient via Host TMA: d_tilde [M_pad, I_pad] = G_row @ W2
    d_tilde = grouped_mxfp8_nt_gemm_tiled(
        g_row_q,
        g_row_sf,
        scratch.w2_col_q,
        scratch.w2_col_sf,
        tile_exp,
        num_active_tiles,
        max_tiles=max_tiles,
    )
    del g_row_q, g_row_sf

    # 4. Fused 32x32 SwiGLU bwd + exact d_topk + row & col MXFP8 outputs (zero BF16 roundtrip)
    (
        d_topk_sorted,
        dgu_row_q,
        dgu_row_sf,
        act_col_q,
        act_col_sf,
        dgu_col_q,
        dgu_col_sf,
    ) = fused_swiglu_bwd_dual_quant_tiled(
        gate_up,
        d_tilde,
        w_sorted,
        tile_m_start,
        tile_m_end,
        total_m=m_recv,
        max_tiles=max_tiles,
        intermediate=intermediate,
        gate_up_clamp=gate_up_clamp,
        need_dx=need_dx,
        need_dw2=need_dw2,
        need_dw13=need_dw13,
    )
    del gate_up, d_tilde

    # 5. FC1 input gradient via Host TMA: dx_pad [M_pad, D_pad] = DGU_row @ W13
    if need_dx:
        assert dgu_row_q is not None and dgu_row_sf is not None
        dx_pad = grouped_mxfp8_nt_gemm_tiled(
            dgu_row_q,
            dgu_row_sf,
            scratch.w13_col_q,
            scratch.w13_col_sf,
            tile_exp,
            num_active_tiles,
            max_tiles=max_tiles,
        )
        del dgu_row_q, dgu_row_sf
    else:
        dx_pad = None

    return (
        d_topk_sorted,
        dx_pad,
        m_pad_row,
        tile_offs,
        max_tiles,
        x_col_q,
        x_col_sf,
        gw_col_q,
        gw_col_sf,
        act_col_q,
        act_col_sf,
        dgu_col_q,
        dgu_col_sf,
    )


def _run_expert_local_dw(
    tile_offs: torch.Tensor,
    max_tiles: int,
    x_col_q: torch.Tensor | None,
    x_col_sf: torch.Tensor | None,
    gw_col_q: torch.Tensor | None,
    gw_col_sf: torch.Tensor | None,
    act_col_q: torch.Tensor | None,
    act_col_sf: torch.Tensor | None,
    dgu_col_q: torch.Tensor | None,
    dgu_col_sf: torch.Tensor | None,
    *,
    device: torch.device,
    local_experts: int,
    hidden: int,
    intermediate: int,
    w13_dtype: torch.dtype,
    w2_dtype: torch.dtype,
    need_dw13: bool,
    need_dw2: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Compute dW2 and dW13 via pipelined Host-TMA MXFP8 GEMMs (overlapped with Combine)."""
    if not need_dw13 and not need_dw2:
        return None, None

    if max_tiles == 0:
        dw13_z = (
            torch.zeros(
                (local_experts, 2 * intermediate, hidden), dtype=w13_dtype, device=device
            )
            if need_dw13
            else None
        )
        dw2_z = (
            torch.zeros(
                (local_experts, hidden, intermediate), dtype=w2_dtype, device=device
            )
            if need_dw2
            else None
        )
        return dw13_z, dw2_z

    dw2: torch.Tensor | None = None
    if need_dw2:
        assert (
            gw_col_q is not None
            and gw_col_sf is not None
            and act_col_q is not None
            and act_col_sf is not None
        )
        dw2_bf16 = grouped_mxfp8_dw_gemm_tiled(
            gw_col_q,
            gw_col_sf,
            act_col_q,
            act_col_sf,
            tile_offs,
            num_experts=local_experts,
            r_out=hidden,
            c_out=intermediate,
        )
        del gw_col_q, gw_col_sf, act_col_q, act_col_sf
        dw2 = dw2_bf16 if w2_dtype == torch.bfloat16 else dw2_bf16.to(w2_dtype)

    dw13: torch.Tensor | None = None
    if need_dw13:
        assert (
            dgu_col_q is not None
            and dgu_col_sf is not None
            and x_col_q is not None
            and x_col_sf is not None
        )
        dw13_bf16 = grouped_mxfp8_dw_gemm_tiled(
            dgu_col_q,
            dgu_col_sf,
            x_col_q,
            x_col_sf,
            tile_offs,
            num_experts=local_experts,
            r_out=2 * intermediate,
            c_out=hidden,
        )
        del dgu_col_q, dgu_col_sf, x_col_q, x_col_sf
        dw13 = dw13_bf16 if w13_dtype == torch.bfloat16 else dw13_bf16.to(w13_dtype)

    return dw13, dw2


# ---------------------------------------------------------------------------
# Full Distributed & Single-Rank Backward Orchestration
# ---------------------------------------------------------------------------


def run_sm120_mxfp8_backward(
    grad_output: torch.Tensor,
    x_saved: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    *,
    world_size: int,
    ep_group: Any,
    hidden: int,
    intermediate: int,
    gate_up_clamp: float | None,
    hidden_dtype: torch.dtype,
    need_dx: bool,
    need_dtopk: bool,
    need_dw13: bool,
    need_dw2: bool,
) -> tuple[
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    if not (need_dx or need_dtopk or need_dw13 or need_dw2):
        return None, None, None, None

    device = grad_output.device
    num_tokens, top_k = topk_ids.shape
    local_experts = w13.shape[0]
    total_experts = world_size * local_experts

    x_bf16 = (
        x_saved
        if x_saved.dtype == torch.bfloat16 and x_saved.is_contiguous()
        else x_saved.to(torch.bfloat16).contiguous()
    )
    g_bf16 = (
        grad_output
        if grad_output.dtype == torch.bfloat16 and grad_output.is_contiguous()
        else grad_output.to(torch.bfloat16).contiguous()
    )

    scratch = _get_backward_shared_scratch(device, local_experts, hidden, intermediate)

    # ------------------------------------------------------------------
    # Fast Single-Rank Path (EP = 1): Zero communication, zero packing
    # ------------------------------------------------------------------
    if world_size == 1:
        _prepare_backward_weights(w13, w2, scratch, need_dx=need_dx)

        valid = (topk_ids >= 0) & (topk_ids < local_experts)
        flat_valid = torch.nonzero(valid.reshape(-1), as_tuple=False).squeeze(-1)
        m_recv = int(flat_valid.numel())

        if m_recv == 0:
            dx = (
                torch.zeros((num_tokens, hidden), dtype=hidden_dtype, device=device)
                if need_dx
                else None
            )
            dtopk = torch.zeros_like(topk_weights) if need_dtopk else None
            dw13 = torch.zeros_like(w13) if need_dw13 else None
            dw2 = torch.zeros_like(w2) if need_dw2 else None
            return dx, dtopk, dw13, dw2

        flat_exp = topk_ids.reshape(-1).index_select(0, flat_valid).to(torch.int32)
        exp_order = torch.argsort(flat_exp, stable=True)
        sorted_slot = flat_valid.index_select(0, exp_order)
        gather_tok_idx = torch.div(sorted_slot, top_k, rounding_mode="floor").to(
            torch.int32
        )
        w_sorted = (
            topk_weights.reshape(-1).to(torch.float32).index_select(0, sorted_slot)
        )

        counts = torch.bincount(flat_exp.to(torch.int64), minlength=local_experts).to(
            torch.int32
        )
        offs = torch.zeros((local_experts + 1,), dtype=torch.int32, device=device)
        offs[1:] = torch.cumsum(counts, dim=0)

        (
            d_topk_sorted,
            dx_pad,
            m_pad_row,
            tile_offs,
            max_tiles,
            x_col_q,
            x_col_sf,
            gw_col_q,
            gw_col_sf,
            act_col_q,
            act_col_sf,
            dgu_col_q,
            dgu_col_sf,
        ) = _run_expert_local_compute_pre_dw(
            x_bf16,
            g_bf16,
            gather_tok_idx,
            w_sorted,
            offs,
            scratch,
            m_recv=m_recv,
            local_experts=local_experts,
            hidden=hidden,
            intermediate=intermediate,
            gate_up_clamp=gate_up_clamp,
            need_dx=need_dx,
            need_dw2=need_dw2,
            need_dw13=need_dw13,
        )

        dx: torch.Tensor | None = None
        if need_dx:
            assert dx_pad is not None
            dx_bf16 = _csr_reduce_rows_bf16(
                dx_pad, gather_tok_idx, num_tokens, hidden, row_map=m_pad_row
            )
            del dx_pad
            dx = dx_bf16 if hidden_dtype == torch.bfloat16 else dx_bf16.to(hidden_dtype)

        dw13, dw2 = _run_expert_local_dw(
            tile_offs,
            max_tiles,
            x_col_q,
            x_col_sf,
            gw_col_q,
            gw_col_sf,
            act_col_q,
            act_col_sf,
            dgu_col_q,
            dgu_col_sf,
            device=device,
            local_experts=local_experts,
            hidden=hidden,
            intermediate=intermediate,
            w13_dtype=w13.dtype,
            w2_dtype=w2.dtype,
            need_dw13=need_dw13,
            need_dw2=need_dw2,
        )

        dtopk: torch.Tensor | None = None
        if need_dtopk:
            dtopk_flat = torch.zeros(
                (num_tokens * top_k,), dtype=torch.float32, device=device
            )
            dtopk_flat.scatter_(0, sorted_slot, d_topk_sorted)
            dtopk = dtopk_flat.view(num_tokens, top_k).to(topk_weights.dtype)

        return dx, dtopk, dw13, dw2

    # ------------------------------------------------------------------
    # Multi-Rank EP > 1 Path:
    #   - Deduplicated BF16 (x, dY) Dispatch (overlapped with weight prep!)
    #   - Single-quantization TMA MXFP8 Expert Compute
    #   - Owner-Partial BF16 Combine (overlapped with dW2 + dW13!)
    # ------------------------------------------------------------------
    valid = (topk_ids >= 0) & (topk_ids < total_experts)
    dst_rank = torch.where(
        valid,
        torch.div(topk_ids, local_experts, rounding_mode="floor"),
        -1,
    ).to(torch.int32)
    local_exp = torch.where(valid, topk_ids % local_experts, -1).to(torch.int32)

    if num_tokens > 0:
        peer_ids = torch.arange(world_size, device=device, dtype=torch.int32).view(
            world_size, 1, 1
        )
        hit_pt = (dst_rank.unsqueeze(0) == peer_ids).any(dim=2)  # [W, T]
        u_send_counts_gpu = hit_pt.sum(dim=1, dtype=torch.int32)
        pt_pairs = torch.nonzero(hit_pt, as_tuple=False)
        u_send_tok_idx = pt_pairs[:, 1].to(torch.int32)
        u_send_total_local = int(pt_pairs.shape[0])

        p_u_offsets = torch.zeros((world_size,), dtype=torch.int32, device=device)
        p_u_offsets[1:] = torch.cumsum(u_send_counts_gpu[:-1], dim=0)
        u_local_in_p = (
            torch.arange(u_send_total_local, device=device, dtype=torch.int32)
            - p_u_offsets.index_select(0, pt_pairs[:, 0])
        )
        pt_to_ulocal = torch.full(
            (world_size, num_tokens), -1, dtype=torch.int32, device=device
        )
        pt_to_ulocal[pt_pairs[:, 0], pt_pairs[:, 1]] = u_local_in_p

        flat_valid = torch.nonzero(valid.reshape(-1), as_tuple=False).squeeze(-1)
        route_p_raw = dst_rank.reshape(-1).index_select(0, flat_valid)
        p_order = torch.argsort(route_p_raw, stable=True)
        send_flat_slot = flat_valid.index_select(0, p_order)

        send_p = route_p_raw.index_select(0, p_order)
        send_t = torch.div(send_flat_slot, top_k, rounding_mode="floor")
        send_e = local_exp.reshape(-1).index_select(0, send_flat_slot)
        send_w = topk_weights.reshape(-1).to(torch.float32).index_select(0, send_flat_slot)
        send_ulocal = pt_to_ulocal[send_p.to(torch.int64), send_t]
        m_send_counts_gpu = torch.bincount(
            send_p.to(torch.int64), minlength=world_size
        ).to(torch.int32)
    else:
        u_send_counts_gpu = torch.zeros((world_size,), dtype=torch.int32, device=device)
        m_send_counts_gpu = torch.zeros((world_size,), dtype=torch.int32, device=device)
        u_send_tok_idx = torch.empty((0,), dtype=torch.int32, device=device)
        send_flat_slot = torch.empty((0,), dtype=torch.int64, device=device)
        send_ulocal = torch.empty((0,), dtype=torch.int32, device=device)
        send_e = torch.empty((0,), dtype=torch.int32, device=device)
        send_w = torch.empty((0,), dtype=torch.float32, device=device)

    # 1. Tiny 128-byte metadata exchange (single D2H sync for split sizes)
    meta_send = torch.stack([u_send_counts_gpu, m_send_counts_gpu], dim=1).to(
        torch.int64
    )
    meta_recv = torch.empty_like(meta_send)
    dist.all_to_all_single(meta_recv, meta_send, group=ep_group)

    meta_cpu = torch.cat([meta_send, meta_recv], dim=0).cpu().tolist()
    u_send_splits = [int(r[0]) for r in meta_cpu[:world_size]]
    m_send_splits = [int(r[1]) for r in meta_cpu[:world_size]]
    u_recv_splits = [int(r[0]) for r in meta_cpu[world_size:]]
    m_recv_splits = [int(r[1]) for r in meta_cpu[world_size:]]

    u_send = sum(u_send_splits)
    m_send = sum(m_send_splits)
    u_recv = sum(u_recv_splits)
    m_recv = sum(m_recv_splits)

    # 2. Pack deduplicated BF16 (x, dY) & launch Dispatch A2A on comm_stream
    #    OVERLAPPED with _prepare_backward_weights on compute_stream!
    send_u_bf16 = torch.empty(
        (u_send, 2 * hidden), dtype=torch.bfloat16, device=device
    )
    if u_send > 0:
        block_col = 256
        _gather_pack_bf16_pair_kernel[(u_send, triton.cdiv(hidden, block_col))](
            u_send_tok_idx,
            x_bf16,
            g_bf16,
            send_u_bf16,
            u_send,
            hidden,
            stride_xm=x_bf16.stride(0),
            stride_gm=g_bf16.stride(0),
            stride_outm=send_u_bf16.stride(0),
            BLOCK_COL=block_col,
            num_warps=4,
        )

    send_route_desc = (
        torch.stack([send_ulocal, send_e, send_w.view(torch.int32)], dim=1).contiguous()
        if m_send > 0
        else torch.empty((0, 3), dtype=torch.int32, device=device)
    )
    recv_u_bf16 = torch.empty(
        (u_recv, 2 * hidden), dtype=torch.bfloat16, device=device
    )
    recv_route_desc = torch.empty((m_recv, 3), dtype=torch.int32, device=device)

    compute_stream = torch.cuda.current_stream(device)
    comm_stream = scratch.comm_stream
    comm_stream.wait_stream(compute_stream)
    with torch.cuda.stream(comm_stream):
        send_u_bf16.record_stream(comm_stream)
        recv_u_bf16.record_stream(comm_stream)
        send_route_desc.record_stream(comm_stream)
        recv_route_desc.record_stream(comm_stream)
        dist.all_to_all_single(
            recv_u_bf16,
            send_u_bf16,
            output_split_sizes=u_recv_splits,
            input_split_sizes=u_send_splits,
            group=ep_group,
        )
        dist.all_to_all_single(
            recv_route_desc,
            send_route_desc,
            output_split_sizes=m_recv_splits,
            input_split_sizes=m_send_splits,
            group=ep_group,
        )

    # Concurrently quantize & transpose local weights while Dispatch A2A runs over PCIe!
    _prepare_backward_weights(w13, w2, scratch, need_dx=need_dx)

    route_u_base: torch.Tensor | None = None
    if m_recv > 0:
        m_recv_counts_gpu = meta_recv[:, 1].to(torch.int32).contiguous()
        u_recv_counts_gpu = meta_recv[:, 0].to(torch.int32)
        u_recv_peer_base = torch.zeros((world_size,), dtype=torch.int32, device=device)
        u_recv_peer_base[1:] = torch.cumsum(u_recv_counts_gpu[:-1], dim=0)
        max_peer_m = max(m_recv_splits)
        route_u_base = torch.empty((m_recv,), dtype=torch.int32, device=device)
        _expand_peer_base_kernel[(world_size, triton.cdiv(max_peer_m, 256))](
            m_recv_counts_gpu,
            u_recv_peer_base,
            route_u_base,
            WORLD_SIZE=world_size,
            BLOCK=256,
            num_warps=4,
        )

    compute_stream.wait_stream(comm_stream)
    del send_u_bf16, send_route_desc

    # Zero-copy 64B-aligned views into received deduplicated BF16 (x_u, g_u)
    x_u_bf16 = recv_u_bf16[:, :hidden]
    g_u_bf16 = recv_u_bf16[:, hidden:]

    if m_recv > 0:
        assert route_u_base is not None
        u_global_recv = recv_route_desc[:, 0] + route_u_base
        e_recv = recv_route_desc[:, 1]
        w_recv = recv_route_desc[:, 2].view(torch.float32)

        exp_order = torch.argsort(e_recv, stable=True)
        gather_u_idx = u_global_recv.index_select(0, exp_order)
        w_sorted = w_recv.index_select(0, exp_order)
        counts = torch.bincount(e_recv.to(torch.int64), minlength=local_experts).to(
            torch.int32
        )
        offs = torch.zeros((local_experts + 1,), dtype=torch.int32, device=device)
        offs[1:] = torch.cumsum(counts, dim=0)
    else:
        exp_order = torch.empty((0,), dtype=torch.int64, device=device)
        gather_u_idx = torch.empty((0,), dtype=torch.int32, device=device)
        w_sorted = torch.empty((0,), dtype=torch.float32, device=device)
        offs = torch.zeros((local_experts + 1,), dtype=torch.int32, device=device)

    # 3. Run single-quantization FC1 recompute + FC2 dAct + SwiGLU bwd + FC1 dX
    (
        d_topk_sorted,
        dx_pad,
        m_pad_row,
        tile_offs,
        max_tiles,
        x_col_q,
        x_col_sf,
        gw_col_q,
        gw_col_sf,
        act_col_q,
        act_col_sf,
        dgu_col_q,
        dgu_col_sf,
    ) = _run_expert_local_compute_pre_dw(
        x_u_bf16,
        g_u_bf16,
        gather_u_idx,
        w_sorted,
        offs,
        scratch,
        m_recv=m_recv,
        local_experts=local_experts,
        hidden=hidden,
        intermediate=intermediate,
        gate_up_clamp=gate_up_clamp,
        need_dx=need_dx,
        need_dw2=need_dw2,
        need_dw13=need_dw13,
    )
    del recv_u_bf16, x_u_bf16, g_u_bf16

    # 4. Reduce owner-rank BF16 partial dX & launch Combine A2A on comm_stream
    #    OVERLAPPED with dW2 & dW13 Host-TMA Grouped GEMMs on compute_stream!
    dx_u_partial: torch.Tensor | None = None
    recv_dx_u_back: torch.Tensor | None = None
    if need_dx:
        if dx_pad is not None:
            dx_u_partial = _csr_reduce_rows_bf16(
                dx_pad, gather_u_idx, u_recv, hidden, row_map=m_pad_row
            )
            del dx_pad
        else:
            dx_u_partial = torch.zeros(
                (u_recv, hidden), dtype=torch.bfloat16, device=device
            )
        recv_dx_u_back = torch.empty(
            (u_send, hidden), dtype=torch.bfloat16, device=device
        )

    dtopk_recv_order: torch.Tensor | None = None
    recv_dtopk_back: torch.Tensor | None = None
    if need_dtopk:
        dtopk_recv_order = torch.empty((m_recv,), dtype=torch.float32, device=device)
        if m_recv > 0:
            dtopk_recv_order.scatter_(0, exp_order, d_topk_sorted)
        recv_dtopk_back = torch.empty((m_send,), dtype=torch.float32, device=device)

    if need_dx or need_dtopk:
        comm_stream.wait_stream(compute_stream)
        with torch.cuda.stream(comm_stream):
            if need_dx:
                assert dx_u_partial is not None and recv_dx_u_back is not None
                dx_u_partial.record_stream(comm_stream)
                recv_dx_u_back.record_stream(comm_stream)
                dist.all_to_all_single(
                    recv_dx_u_back,
                    dx_u_partial,
                    output_split_sizes=u_send_splits,
                    input_split_sizes=u_recv_splits,
                    group=ep_group,
                )
            if need_dtopk:
                assert dtopk_recv_order is not None and recv_dtopk_back is not None
                dtopk_recv_order.record_stream(comm_stream)
                recv_dtopk_back.record_stream(comm_stream)
                dist.all_to_all_single(
                    recv_dtopk_back,
                    dtopk_recv_order,
                    output_split_sizes=m_send_splits,
                    input_split_sizes=m_recv_splits,
                    group=ep_group,
                )

    # Concurrently compute dW2 and dW13 while Combine A2A runs!
    dw13, dw2 = _run_expert_local_dw(
        tile_offs,
        max_tiles,
        x_col_q,
        x_col_sf,
        gw_col_q,
        gw_col_sf,
        act_col_q,
        act_col_sf,
        dgu_col_q,
        dgu_col_sf,
        device=device,
        local_experts=local_experts,
        hidden=hidden,
        intermediate=intermediate,
        w13_dtype=w13.dtype,
        w2_dtype=w2.dtype,
        need_dw13=need_dw13,
        need_dw2=need_dw2,
    )

    if need_dx or need_dtopk:
        compute_stream.wait_stream(comm_stream)

    # 5. Finalize source-rank BF16 dX and d_topk_weights
    dx_out: torch.Tensor | None = None
    if need_dx:
        assert recv_dx_u_back is not None
        dx_bf16 = _csr_reduce_rows_bf16(
            recv_dx_u_back, u_send_tok_idx, num_tokens, hidden
        )
        dx_out = (
            dx_bf16 if hidden_dtype == torch.bfloat16 else dx_bf16.to(hidden_dtype)
        )

    dtopk_out: torch.Tensor | None = None
    if need_dtopk:
        assert recv_dtopk_back is not None
        dtopk_flat = torch.zeros(
            (num_tokens * top_k,), dtype=torch.float32, device=device
        )
        if m_send > 0:
            dtopk_flat.scatter_(0, send_flat_slot, recv_dtopk_back)
        dtopk_out = dtopk_flat.view(num_tokens, top_k).to(topk_weights.dtype)

    return dx_out, dtopk_out, dw13, dw2


# ---------------------------------------------------------------------------
# PyTorch Autograd Function wrapping PR #10618 Forward + SM120 MXFP8 Backward
# ---------------------------------------------------------------------------


class Sm120Mxfp8MegaMoEAutogradFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        w13: torch.Tensor,
        w2: torch.Tensor,
        topk_ids: torch.Tensor,
        kernel: Any,
        backend_workspace: Any,
        transformed_weights: Any,
        tensors_obj: Any,
        world_size: int,
        ep_group: Any,
        hidden_size: int,
        logical_intermediate: int,
        gate_up_clamp: float | None,
    ) -> torch.Tensor:
        num_tokens = hidden_states.shape[0]

        # Stage inputs into pooled workspace (quantizes BF16 hidden_states -> MXFP8 for forward dispatch)
        kernel.stage_inputs(tensors_obj, backend_workspace, quantize_input=True)

        # Use output=None so forward always hits the cached Green Context Graph
        # bound to workspace.output, then clone the live slice into an owned tensor.
        out_view = kernel.compute(
            backend_workspace,
            transformed_weights,
            output=None,
        )
        out = out_view[:num_tokens].clone()

        # Save BF16 hidden_states so backward dispatches BF16 (x, dY) with zero double-quantization!
        x_to_save = (
            hidden_states
            if hidden_states.is_contiguous()
            else hidden_states.contiguous()
        )
        ctx.save_for_backward(
            x_to_save,
            topk_ids.to(torch.int32).contiguous(),
            topk_weights,
            w13,
            w2,
        )
        ctx.world_size = world_size
        ctx.ep_group = ep_group
        ctx.hidden_size = hidden_size
        ctx.logical_intermediate = logical_intermediate
        ctx.gate_up_clamp = gate_up_clamp
        ctx.hidden_dtype = hidden_states.dtype
        return out

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor):
        x_saved, topk_ids, topk_weights, w13, w2 = ctx.saved_tensors
        need_dx = bool(ctx.needs_input_grad[0])
        need_dtopk = bool(ctx.needs_input_grad[1])
        need_dw13 = bool(ctx.needs_input_grad[2])
        need_dw2 = bool(ctx.needs_input_grad[3])

        dx, dtopk, dw13, dw2 = run_sm120_mxfp8_backward(
            grad_output,
            x_saved,
            topk_ids,
            topk_weights,
            w13,
            w2,
            world_size=ctx.world_size,
            ep_group=ctx.ep_group,
            hidden=ctx.hidden_size,
            intermediate=ctx.logical_intermediate,
            gate_up_clamp=ctx.gate_up_clamp,
            hidden_dtype=ctx.hidden_dtype,
            need_dx=need_dx,
            need_dtopk=need_dtopk,
            need_dw13=need_dw13,
            need_dw2=need_dw2,
        )
        return (
            dx,
            dtopk,
            dw13,
            dw2,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


__all__ = [
    "Sm120Mxfp8MegaMoEAutogradFn",
    "run_sm120_mxfp8_backward",
]
