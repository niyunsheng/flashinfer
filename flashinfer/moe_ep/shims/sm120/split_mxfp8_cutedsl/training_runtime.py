"""SM120 MXFP8 Expert-Parallel autograd runtime with forward-saved FC1 (gate, up),
4-GEMM zero-recompute backward, and dual-hidden BF16 X / Combine dX communication."""

from __future__ import annotations

from dataclasses import dataclass
import itertools
import weakref
from typing import Any

import torch
import torch.distributed as dist
import triton
import triton.language as tl

from .training_kernels import (
    _column_pair,
    build_m128_tile_schedule,
    fused_gather_dual_quant_bf16,
    fused_gather_dy_quant_pool_bf16,
    fused_swiglu_bwd_dual_quant_tiled,
    fused_swiglu_bwd_packed_dual_quant_tiled,
    gather_x_col_quant_bf16,
    grouped_mxfp8_dw_gemm_tiled,
    grouped_mxfp8_nt_gemm_tiled,
    quantize_3d_rowwise_mxfp8,
    transpose_and_quantize_3d_mxfp8,
)
from .weights import FP8_DTYPE, SCALE_BLOCK, round_up


# ---------------------------------------------------------------------------
# Helper Triton Kernels: BF16 Gather/Pack, O(1) Peer Lookup & CSR Reduction
# ---------------------------------------------------------------------------


@triton.jit
def _gather_bf16_single_kernel(
    TokIdx_ptr,
    Src_ptr,
    Out_ptr,
    U,
    D,
    stride_srcm,
    stride_outm,
    BLOCK_COL: tl.constexpr,
):
    """Gather deduplicated BF16 ``Src[TokIdx[u]]`` into contiguous ``Out[u, D]``."""
    u = tl.program_id(0)
    pid_c = tl.program_id(1)
    if u >= U:
        return
    cols = pid_c * BLOCK_COL + tl.arange(0, BLOCK_COL)
    in_d = cols < D
    u64 = u.to(tl.int64)
    t64 = tl.load(TokIdx_ptr + u64).to(tl.int64)
    val = tl.load(Src_ptr + t64 * stride_srcm + cols, mask=in_d, other=0.0)
    tl.store(Out_ptr + u64 * stride_outm + cols, val, mask=in_d)


def _gather_bf16_rows(
    src_bf16: torch.Tensor, tok_idx_i32: torch.Tensor, num_u: int, hidden: int
) -> torch.Tensor:
    out = torch.empty((num_u, hidden), dtype=torch.bfloat16, device=src_bf16.device)
    if num_u > 0:
        block_col = 256
        _gather_bf16_single_kernel[(num_u, triton.cdiv(hidden, block_col))](
            tok_idx_i32,
            src_bf16,
            out,
            num_u,
            hidden,
            stride_srcm=src_bf16.stride(0),
            stride_outm=out.stride(0),
            BLOCK_COL=block_col,
            num_warps=4,
        )
    return out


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
    """Gather deduplicated BF16 ``x[t]`` and ``g[t]`` into ``Out[u, 2 * D]`` (recompute path)."""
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
def _build_pt_to_urecv_kernel(
    PeerOffs_ptr,
    RecvTokId_ptr,
    PtToURecv_ptr,
    MAX_TOKENS,
    BLOCK: tl.constexpr,
):
    """Populate ``PtToURecv[peer, tok_id] = u`` for ``u in [PeerOffs[peer], PeerOffs[peer+1])``."""
    peer = tl.program_id(0)
    blk = tl.program_id(1)
    s = tl.load(PeerOffs_ptr + peer)
    e = tl.load(PeerOffs_ptr + peer + 1)
    u = s + blk * BLOCK + tl.arange(0, BLOCK)
    valid = u < e
    tok = tl.load(RecvTokId_ptr + u, mask=valid, other=0).to(tl.int64)
    tl.store(
        PtToURecv_ptr + peer.to(tl.int64) * MAX_TOKENS + tok,
        u,
        mask=valid,
    )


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
    counts = torch.zeros(num_dst_rows, dtype=torch.int32, device=device)
    counts.scatter_add_(
        0, sorted_keys.long(), torch.ones_like(sorted_keys, dtype=torch.int32)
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


def _csr_reduce_sentinel_rows_bf16(
    src_pad_bf16: torch.Tensor,
    m_pad_row_key: torch.Tensor,
    num_dst_rows: int,
    cols: int,
) -> torch.Tensor:
    """Sum ``src_pad_bf16`` rows where valid keys are ``< num_dst_rows`` and padded rows have ``num_dst_rows``."""
    device = src_pad_bf16.device
    dst = torch.empty((num_dst_rows, cols), dtype=torch.bfloat16, device=device)
    if num_dst_rows == 0:
        return dst
    if m_pad_row_key.numel() == 0:
        dst.zero_()
        return dst

    sorted_keys, perm = torch.sort(m_pad_row_key)
    counts = torch.zeros(num_dst_rows + 1, dtype=torch.int32, device=device)
    counts.scatter_add_(
        0, sorted_keys.long(), torch.ones_like(sorted_keys, dtype=torch.int32)
    )
    counts = counts[:-1]
    csr_offs = torch.zeros((num_dst_rows + 1,), dtype=torch.int32, device=device)
    csr_offs[1:] = torch.cumsum(counts, dim=0)

    perm_i32 = perm.to(torch.int32)
    block_d = 256
    grid = (num_dst_rows, triton.cdiv(cols, block_d))
    _csr_reduce_rows_bf16_kernel[grid](
        src_pad_bf16,
        perm_i32,
        perm_i32,
        csr_offs,
        dst,
        num_dst_rows,
        cols,
        stride_srcm=src_pad_bf16.stride(0),
        stride_dstm=dst.stride(0),
        HAS_ROW_MAP=False,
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
    w2_col_q: torch.Tensor
    w2_col_sf: torch.Tensor
    w13_col_q: torch.Tensor
    w13_col_sf: torch.Tensor
    comm_stream: torch.cuda.Stream
    w13_row_q: torch.Tensor | None = None
    w13_row_sf: torch.Tensor | None = None
    cached_key: tuple[int, int, int, int, int, int] | None = None
    cached_w13: weakref.ReferenceType | None = None
    cached_w2: weakref.ReferenceType | None = None


# Share within a compute stream, but let the last workspace release its
# transposed weights. A process-wide strong reference retains GiBs per shape.
_ScratchOwner = dict[tuple[int, ...], _BackwardSharedScratch]
_BWD_SCRATCH_POOL: weakref.WeakValueDictionary[
    tuple[int, ...], _BackwardSharedScratch
] = weakref.WeakValueDictionary()


def _get_backward_shared_scratch(
    device: torch.device,
    local_experts: int,
    hidden: int,
    intermediate: int,
    *,
    need_fc1_recompute: bool = False,
    owner: _ScratchOwner | None = None,
) -> _BackwardSharedScratch:
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    # Scratch writes and consumers must be ordered on the same compute stream.
    key = (
        dev_idx,
        local_experts,
        hidden,
        intermediate,
        torch.cuda.current_stream(device).cuda_stream,
    )
    entry = _BWD_SCRATCH_POOL.get(key)
    d_pad128 = round_up(hidden, 128)
    i_pad128 = round_up(intermediate, 128)
    gu_pad128 = round_up(2 * intermediate, 128)

    if entry is None:
        with torch.cuda.device(dev_idx):
            entry = _BackwardSharedScratch(
                w2_col_q=torch.empty(
                    (local_experts, i_pad128, d_pad128), dtype=FP8_DTYPE, device=device
                ),
                w2_col_sf=torch.empty(
                    (local_experts, i_pad128 // 128, d_pad128 // 64, 128, 2),
                    dtype=torch.uint8,
                    device=device,
                ),
                w13_col_q=torch.empty(
                    (local_experts, d_pad128, gu_pad128), dtype=FP8_DTYPE, device=device
                ),
                w13_col_sf=torch.empty(
                    (local_experts, d_pad128 // 128, gu_pad128 // 64, 128, 2),
                    dtype=torch.uint8,
                    device=device,
                ),
                comm_stream=torch.cuda.Stream(device=device, priority=-1),
            )
        _BWD_SCRATCH_POOL[key] = entry

    if need_fc1_recompute and entry.w13_row_q is None:
        with torch.cuda.device(dev_idx):
            entry.w13_row_q = torch.empty(
                (local_experts, gu_pad128, d_pad128), dtype=FP8_DTYPE, device=device
            )
            entry.w13_row_sf = torch.empty(
                (local_experts, gu_pad128, d_pad128 // SCALE_BLOCK),
                dtype=torch.uint8,
                device=device,
            )
        entry.cached_key = None

    if owner is not None:
        owner[key] = entry
    return entry


def _prepare_backward_weights(
    w13: torch.Tensor,
    w2: torch.Tensor,
    scratch: _BackwardSharedScratch,
    *,
    need_dx: bool,
    need_fc1_recompute: bool = False,
) -> None:
    sig = (
        w13.data_ptr(),
        w13._version,
        w2.data_ptr(),
        w2._version,
        int(need_dx),
        int(need_fc1_recompute),
    )
    # An allocator can reuse both addresses with identical version counters.
    if (
        scratch.cached_key == sig
        and scratch.cached_w13 is not None
        and scratch.cached_w13() is w13
        and scratch.cached_w2 is not None
        and scratch.cached_w2() is w2
    ):
        return

    if need_fc1_recompute:
        assert scratch.w13_row_q is not None and scratch.w13_row_sf is not None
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
    scratch.cached_w13 = weakref.ref(w13)
    scratch.cached_w2 = weakref.ref(w2)
    scratch.cached_key = sig


def _build_pool_tile_schedule_tensors(
    expert_counts_list: list[int],
    pad_block: int,
    device: torch.device,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    int,
]:
    """Construct exact M128 tile schedule for forward-saved K1 pool with zero GPU sync."""
    local_experts = len(expert_counts_list)
    tile_offs_list = [0]
    tile_exp_list: list[int] = []
    tile_pool_start_list: list[int] = []
    tile_valid_m_list: list[int] = []
    pool_base = 0
    for e, cnt in enumerate(expert_counts_list):
        n_t = (cnt + 127) // 128
        for t in range(n_t):
            tile_exp_list.append(e)
            tile_pool_start_list.append(pool_base + t * 128)
            tile_valid_m_list.append(min(128, cnt - t * 128))
        tile_offs_list.append(len(tile_exp_list))
        pool_base += ((cnt + pad_block - 1) // pad_block) * pad_block

    max_tiles = len(tile_exp_list)
    flat_host = (
        tile_offs_list
        + [max_tiles]
        + tile_exp_list
        + tile_pool_start_list
        + tile_valid_m_list
    )
    buf = torch.tensor(flat_host, dtype=torch.int32, device="cpu").to(
        device, non_blocking=True
    )
    o0 = local_experts + 1
    o1 = o0 + 1
    o2 = o1 + max_tiles
    o3 = o2 + max_tiles
    tile_offs = buf[:o0]
    num_active_tiles = buf[o0:o1]
    tile_exp = buf[o1:o2]
    tile_pool_start = buf[o2:o3]
    tile_valid_m = buf[o3:]
    return (
        tile_offs,
        num_active_tiles,
        tile_exp,
        tile_pool_start,
        tile_valid_m,
        max_tiles,
    )


# ---------------------------------------------------------------------------
# Zero-Recompute 4-GEMM Backward Orchestration (Default High-Speed Path)
# ---------------------------------------------------------------------------


@dataclass
class _DyPlan:
    """Exclusive expert limits and peer-major counts for each dY exchange."""

    ends: tuple[int, ...]
    send: list[list[int]]
    recv: list[list[int]]


def _dy_expert_ends(
    world_size: int,
    local_experts: int,
    capacity: int,
    top_k: int,
    intermediate: int,
) -> tuple[int, ...]:
    # Use common layer configuration, never a rank's current token count,
    # routing skew or weight cache state. The first transfer also covers the
    # weight transpose when consecutive layers share one scratch buffer.
    if (
        world_size == 8
        and local_experts >= 8
        and capacity >= 4096
        and intermediate >= 4096
    ):
        # Higher top-k increases the fraction of tokens needed by both
        # groups. A slightly smaller first group balances their transfers.
        cut = (3 * local_experts + 4) // 8 if top_k <= 2 else (local_experts + 1) // 3
        return cut, local_experts
    return (local_experts,)


def _dispatch_dy(
    recv: torch.Tensor, send: torch.Tensor, plan: _DyPlan, group: Any
) -> list[torch.cuda.Event]:
    """Queue all exchanges, even if a rank has no experts or sends in a wave."""
    if len(plan.ends) == 1:
        dist.all_to_all_single(
            recv,
            send,
            output_split_sizes=[x[0] for x in plan.recv],
            input_split_sizes=[x[0] for x in plan.send],
            group=group,
        )
        return [torch.cuda.current_stream().record_event()]

    def views(tensor: torch.Tensor, counts: list[list[int]]):
        # X and the return pass use contiguous peer segments. Views into
        # those same segments let dY arrive in waves without a repack.
        parts = tensor.split([sum(row) for row in counts])
        return zip(
            *(part.split(row) for part, row in zip(parts, counts, strict=True)),
            strict=True,
        )

    events = []
    for outs, ins in zip(views(recv, plan.recv), views(send, plan.send), strict=True):
        dist.all_to_all(list(outs), list(ins), group=group)
        events.append(torch.cuda.current_stream().record_event())
    return events


def _plan_training_routes(
    topk_ids: torch.Tensor,
    local_experts: int,
    world_size: int,
    ep_group: Any,
    needs_grad: tuple[bool, ...],
    recompute: bool,
    ends: tuple[int, ...],
) -> tuple[list[int], torch.Tensor, _DyPlan | None]:
    """Exchange tiny routing histograms before K1 so it can write directly to owned storage.

    The same exchange determines both deduplicated A2A split vectors. In particular
    we do not need a second counts collective or a dynamic nonzero in backward.
    """
    device = topk_ids.device
    empty = torch.empty(0, device=device, dtype=torch.int32)
    flags = sum(int(flag) << i for i, flag in enumerate(needs_grad[:4])) | (
        int(recompute) << 4
    )
    total_experts = local_experts * world_size
    ids = topk_ids.long()
    # K1 indexes expert counters directly and reserves at most one copy of
    # each token per expert. Validate before any rank enters its peer barriers.
    ordered = ids.sort(dim=1).values
    duplicate = (ordered[:, 1:] == ordered[:, :-1]) & (ordered[:, 1:] >= 0)
    bad = (ids >= total_experts).any() | (ids < -1).any() | duplicate.any()
    flags |= len(ends) << 6
    invalid_route_bit = 1 << 5
    status = bad.to(torch.int32) * invalid_route_bit + flags
    # Fixed-width control records let every rank reject an inconsistent
    # mode before entering a different sequence of data collectives.
    split_counts = torch.zeros((world_size, 2), device=device, dtype=torch.int32)
    if recompute:
        histogram = torch.zeros(total_experts, dtype=torch.int32, device=device)
    else:
        valid = (ids >= 0) & (ids < total_experts)
        idx = torch.where(valid, ids, total_experts).flatten()
        histogram = torch.zeros(total_experts + 1, dtype=torch.int32, device=device)
        histogram.scatter_add_(0, idx, torch.ones_like(idx, dtype=torch.int32))
        histogram = histogram[:-1]
        if world_size > 1:
            dst = idx.view_as(ids) // local_experts
            peers = torch.arange(world_size, device=device)[:, None, None]
            matches = peers == dst[None, :, :]
            hit = matches.any(dim=2)
            if len(ends) == 2:
                # A token is sent once per peer, even when it hits experts
                # in both groups. The later group reuses the earlier row.
                early = (matches & ((ids % local_experts) < ends[0])).any(dim=2)
                hit = torch.stack((early, hit & ~early), dim=1)
            else:
                hit = hit[:, None, :]
            split_counts[:, : len(ends)] = hit.sum(dim=2, dtype=torch.int32)
    invalid_msg = "topk_ids must contain distinct valid expert IDs per token or -1"
    if world_size == 1:
        counts = torch.cat((histogram, status.view(1))).tolist()
        if counts[-1] & invalid_route_bit:
            raise ValueError(invalid_msg)
        return counts[:-1], empty, None

    exchange = torch.cat(
        (
            histogram.view(world_size, local_experts),
            split_counts,
            status.expand(world_size, 1),
        ),
        dim=1,
    )
    incoming = torch.empty_like(exchange)
    dist.all_to_all_single(incoming, exchange, group=ep_group)
    # One small host transfer supplies the exact allocation and all split sizes.
    host = torch.cat((incoming, split_counts), dim=1).tolist()
    flag_col = local_experts + split_counts.size(1)
    if any(row[flag_col] & invalid_route_bit for row in host):
        raise ValueError(invalid_msg)
    if any(row[flag_col] != flags for row in host):
        raise ValueError(
            "SM120 MXFP8 training requires identical gradient requests across EP ranks "
            "and a uniform recompute_activations setting and dispatch plan"
        )
    if recompute:
        return [], empty, None
    counts = [sum(col) for col in zip(*host, strict=True)][:local_experts]
    plan = _DyPlan(
        ends,
        [row[flag_col + 1 : flag_col + 1 + len(ends)] for row in host],
        [row[local_experts : local_experts + len(ends)] for row in host],
    )
    size = sum(map(sum, plan.send))
    if not size:
        return counts, empty, plan
    pairs = (
        torch.nonzero_static(hit, size=size)
        if hasattr(torch, "nonzero_static")
        else torch.nonzero(hit)
    )
    return counts, pairs[:, -1].to(torch.int32).contiguous(), plan


def _slice_pair(
    q: torch.Tensor | None, sf: torch.Tensor | None, width: int, begin: int, end: int
) -> tuple[torch.Tensor, torch.Tensor] | None:
    if q is None or sf is None:
        return None
    span = slice(begin * width, end * width)
    return q[span], sf[span]


def run_sm120_mxfp8_backward_saved_fc1(
    grad_output: torch.Tensor,
    x_saved: torch.Tensor,
    topk_shape: tuple[int, int],
    u_send_tok_idx: torch.Tensor,
    plan: _DyPlan | None,
    topk_weights_dtype: torch.dtype,
    w13: torch.Tensor,
    w2: torch.Tensor,
    gate_up_packed: torch.Tensor,
    pool_topk_w: torch.Tensor,
    pool_src_meta: torch.Tensor,
    expert_counts_list: list[int],
    pad_block: int,
    *,
    world_size: int,
    ep_group: Any,
    hidden: int,
    intermediate: int,
    max_tokens_per_rank: int,
    gate_up_clamp: float | None,
    hidden_dtype: torch.dtype,
    need_dx: bool,
    need_dtopk: bool,
    need_dw13: bool,
    need_dw2: bool,
    scratch_owner: _ScratchOwner | None = None,
) -> tuple[
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    if not (need_dx or need_dtopk or need_dw13 or need_dw2):
        return None, None, None, None

    device = grad_output.device
    num_tokens, top_k = topk_shape
    local_experts = w13.shape[0]

    g_bf16 = (
        grad_output
        if grad_output.dtype == torch.bfloat16 and grad_output.is_contiguous()
        else grad_output.to(torch.bfloat16).contiguous()
    )
    x_bf16: torch.Tensor | None = None
    if need_dw13:
        x_bf16 = (
            x_saved
            if x_saved.dtype == torch.bfloat16 and x_saved.is_contiguous()
            else x_saved.to(torch.bfloat16).contiguous()
        )

    scratch = _get_backward_shared_scratch(
        device,
        local_experts,
        hidden,
        intermediate,
        owner=scratch_owner,
        need_fc1_recompute=False,
    )

    # ------------------------------------------------------------------
    # Fast Single-Rank Path (EP = 1): 4 GEMMs, zero routing recompute
    # ------------------------------------------------------------------
    if world_size == 1:
        _prepare_backward_weights(
            w13, w2, scratch, need_dx=need_dx, need_fc1_recompute=False
        )
        (
            tile_offs,
            num_active_tiles,
            tile_exp,
            tile_pool_start,
            tile_valid_m,
            max_tiles,
        ) = _build_pool_tile_schedule_tensors(expert_counts_list, pad_block, device)

        if max_tiles == 0:
            dx = (
                torch.zeros((num_tokens, hidden), dtype=hidden_dtype, device=device)
                if need_dx
                else None
            )
            dtopk = (
                torch.zeros(
                    (num_tokens, top_k), dtype=topk_weights_dtype, device=device
                )
                if need_dtopk
                else None
            )
            dw13 = torch.zeros_like(w13) if need_dw13 else None
            dw2 = torch.zeros_like(w2) if need_dw2 else None
            return dx, dtopk, dw13, dw2

        # 1. Gather & dual-quant BF16 dY only
        m_pad_row_key, g_row_q, g_row_sf, gw_col_q, gw_col_sf = (
            fused_gather_dy_quant_pool_bf16(
                g_bf16,
                pool_src_meta,
                pool_topk_w,
                None,
                tile_pool_start,
                tile_valid_m,
                num_src_rows=num_tokens,
                max_tokens_per_rank=max_tokens_per_rank,
                max_tiles=max_tiles,
                hidden=hidden,
                need_gw_col=need_dw2,
            )
        )

        # 2. GEMM 1: FC2 dAct = G_row @ W2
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

        # 3. Fused SwiGLU bwd from saved bf16x2 (gate, up) + direct dtopk + dual MXFP8
        (
            dtopk_f32,
            dgu_row_q,
            dgu_row_sf,
            act_col_q,
            act_col_sf,
            dgu_col_q,
            dgu_col_sf,
        ) = fused_swiglu_bwd_packed_dual_quant_tiled(
            gate_up_packed,
            d_tilde,
            pool_topk_w,
            pool_src_meta,
            m_pad_row_key,
            tile_pool_start,
            tile_valid_m,
            num_dtopk_rows=num_tokens,
            top_k=top_k,
            max_tiles=max_tiles,
            intermediate=intermediate,
            gate_up_clamp=gate_up_clamp,
            need_dtopk=need_dtopk,
            need_dx=need_dx,
            need_dw2=need_dw2,
            need_dw13=need_dw13,
        )
        del d_tilde

        # 4. GEMM 2: FC1 dX = DGU_row @ W13 + deterministic CSR sum
        dx = None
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
            dx_bf16 = _csr_reduce_sentinel_rows_bf16(
                dx_pad, m_pad_row_key, num_tokens, hidden
            )
            del dx_pad
            dx = dx_bf16 if hidden_dtype == torch.bfloat16 else dx_bf16.to(hidden_dtype)

        # 5. GEMM 3 (dW2) & GEMM 4 (dW13)
        dw2 = None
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
            dw2 = dw2_bf16 if w2.dtype == torch.bfloat16 else dw2_bf16.to(w2.dtype)

        dw13 = None
        if need_dw13:
            assert (
                x_bf16 is not None and dgu_col_q is not None and dgu_col_sf is not None
            )
            x_col_q, x_col_sf = gather_x_col_quant_bf16(
                x_bf16,
                m_pad_row_key,
                num_src_rows=num_tokens,
                max_tiles=max_tiles,
                hidden=hidden,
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
            dw13 = dw13_bf16 if w13.dtype == torch.bfloat16 else dw13_bf16.to(w13.dtype)

        dtopk = None
        if need_dtopk:
            assert dtopk_f32 is not None
            dtopk = (
                dtopk_f32
                if topk_weights_dtype == torch.float32
                else dtopk_f32.to(topk_weights_dtype)
            )

        return dx, dtopk, dw13, dw2

    # ------------------------------------------------------------------
    # EP backward uses four logical GEMMs. For large batches split dAct
    # and dX by expert so they can start before all remote dY rows arrive.
    # X and the return reductions stay peer-major and overlap the GEMMs.
    # ------------------------------------------------------------------
    assert plan is not None
    u_send_splits = [sum(row) for row in plan.send]
    u_recv_splits = [sum(row) for row in plan.recv]
    u_send = sum(u_send_splits)
    u_recv = sum(u_recv_splits)

    # Phase 1: Gather BF16 dY only & launch critical-path dY A2A on comm_stream
    send_dy_u = _gather_bf16_rows(g_bf16, u_send_tok_idx, u_send, hidden)
    recv_dy_u = torch.empty((u_recv, hidden), dtype=torch.bfloat16, device=device)
    recv_u_tok_id = torch.empty((u_recv,), dtype=torch.int32, device=device)

    compute_stream = torch.cuda.current_stream(device)
    comm_stream = scratch.comm_stream
    comm_stream.wait_stream(compute_stream)
    with torch.cuda.stream(comm_stream):
        send_dy_u.record_stream(comm_stream)
        recv_dy_u.record_stream(comm_stream)
        u_send_tok_idx.record_stream(comm_stream)
        recv_u_tok_id.record_stream(comm_stream)
        dist.all_to_all_single(
            recv_u_tok_id,
            u_send_tok_idx,
            output_split_sizes=u_recv_splits,
            input_split_sizes=u_send_splits,
            group=ep_group,
        )
        ready_events = _dispatch_dy(recv_dy_u, send_dy_u, plan, ep_group)

    # Prepare transposed weights and X while dY is in flight.
    _prepare_backward_weights(
        w13, w2, scratch, need_dx=need_dx, need_fc1_recompute=False
    )
    (
        tile_offs,
        num_active_tiles,
        tile_exp,
        tile_pool_start,
        tile_valid_m,
        max_tiles,
    ) = _build_pool_tile_schedule_tensors(expert_counts_list, pad_block, device)

    u_recv_peer_offs = torch.tensor(
        [0, *itertools.accumulate(u_recv_splits)], dtype=torch.int32, device="cpu"
    ).to(device, non_blocking=True)
    send_x_u: torch.Tensor | None = None
    recv_x_u: torch.Tensor | None = None
    if need_dw13:
        assert x_bf16 is not None
        send_x_u = _gather_bf16_rows(x_bf16, u_send_tok_idx, u_send, hidden)
        recv_x_u = torch.empty((u_recv, hidden), dtype=torch.bfloat16, device=device)

    # Enqueue X behind dY without stalling the first wave of computation.
    del send_dy_u
    x_recv_done_event: torch.cuda.Event | None = None
    if need_dw13:
        assert send_x_u is not None and recv_x_u is not None
        comm_stream.wait_stream(compute_stream)
        with torch.cuda.stream(comm_stream):
            send_x_u.record_stream(comm_stream)
            recv_x_u.record_stream(comm_stream)
            dist.all_to_all_single(
                recv_x_u,
                send_x_u,
                output_split_sizes=u_recv_splits,
                input_split_sizes=u_send_splits,
                group=ep_group,
            )
            x_recv_done_event = comm_stream.record_event()
        del send_x_u

    # A wave boundary is always an expert boundary. It cannot split a
    # 32-token quantization block, or change a dW reduction order.
    tile_ends = list(
        itertools.accumulate(((n + 127) // 128 for n in expert_counts_list), initial=0)
    )
    d_pad = round_up(hidden, 128)
    i_pad = round_up(intermediate, 128)
    gu_pad = round_up(2 * intermediate, 128)
    m_pad_row_key = torch.empty(max_tiles * 128, dtype=torch.int32, device=device)
    gw_col_q, gw_col_sf = _column_pair(max_tiles, d_pad, device, need_dw2)
    act_col_q, act_col_sf = _column_pair(max_tiles, i_pad, device, need_dw2)
    dgu_col_q, dgu_col_sf = _column_pair(max_tiles, gu_pad, device, need_dw13)
    dx_pad = (
        torch.empty((max_tiles * 128, d_pad), device=device, dtype=torch.bfloat16)
        if need_dx
        else None
    )
    dtopk_u = (
        torch.zeros((u_recv, top_k), dtype=torch.float32, device=device)
        if need_dtopk
        else None
    )
    dx_u_partial: torch.Tensor | None = None

    if max_tiles > 0:
        pt_to_urecv = torch.empty(
            (world_size, max_tokens_per_rank), dtype=torch.int32, device=device
        )
        # Token IDs precede the first dY wave.
        compute_stream.wait_event(ready_events[0])
        _build_pt_to_urecv_kernel[(world_size, triton.cdiv(max(u_recv_splits), 256))](
            u_recv_peer_offs,
            recv_u_tok_id,
            pt_to_urecv,
            max_tokens_per_rank,
            BLOCK=256,
            num_warps=4,
        )
        del recv_u_tok_id

        # All waves write disjoint ranges of the same final dW buffers.
        end = 0
        for i, (limit, ready) in enumerate(zip(plan.ends, ready_events, strict=True)):
            begin, end = end, tile_ends[limit]
            if begin == end:
                continue
            if i:
                compute_stream.wait_event(ready)
            tiles = end - begin
            rows = slice(begin * 128, end * 128)
            starts = tile_pool_start[begin:end]
            valid_m = tile_valid_m[begin:end]
            experts = tile_exp[begin:end]

            _, g_row_q, g_row_sf, _, _ = fused_gather_dy_quant_pool_bf16(
                recv_dy_u,
                pool_src_meta,
                pool_topk_w,
                pt_to_urecv,
                starts,
                valid_m,
                num_src_rows=u_recv,
                max_tokens_per_rank=max_tokens_per_rank,
                max_tiles=tiles,
                hidden=hidden,
                need_gw_col=need_dw2,
                out_key=m_pad_row_key[rows],
                out_gw=_slice_pair(gw_col_q, gw_col_sf, d_pad, begin, end),
            )
            d_tilde = grouped_mxfp8_nt_gemm_tiled(
                g_row_q,
                g_row_sf,
                scratch.w2_col_q,
                scratch.w2_col_sf,
                experts,
                None,
                max_tiles=tiles,
            )
            del g_row_q, g_row_sf
            _, dgu_row_q, dgu_row_sf, _, _, _, _ = (
                fused_swiglu_bwd_packed_dual_quant_tiled(
                    gate_up_packed,
                    d_tilde,
                    pool_topk_w,
                    pool_src_meta,
                    m_pad_row_key[rows],
                    starts,
                    valid_m,
                    num_dtopk_rows=u_recv,
                    top_k=top_k,
                    max_tiles=tiles,
                    intermediate=intermediate,
                    gate_up_clamp=gate_up_clamp,
                    need_dtopk=need_dtopk,
                    need_dx=need_dx,
                    need_dw2=need_dw2,
                    need_dw13=need_dw13,
                    out_dtopk=dtopk_u,
                    out_act=_slice_pair(act_col_q, act_col_sf, i_pad, begin, end),
                    out_dgu=_slice_pair(dgu_col_q, dgu_col_sf, gu_pad, begin, end),
                )
            )
            del d_tilde
            if need_dx:
                assert (
                    dgu_row_q is not None
                    and dgu_row_sf is not None
                    and dx_pad is not None
                )
                grouped_mxfp8_nt_gemm_tiled(
                    dgu_row_q,
                    dgu_row_sf,
                    scratch.w13_col_q,
                    scratch.w13_col_sf,
                    experts,
                    None,
                    max_tiles=tiles,
                    out=dx_pad[rows],
                )
                del dgu_row_q, dgu_row_sf
        del recv_dy_u, pt_to_urecv
        if dx_pad is not None:
            dx_u_partial = _csr_reduce_sentinel_rows_bf16(
                dx_pad, m_pad_row_key, u_recv, hidden
            )
            del dx_pad
    else:
        del recv_dy_u, recv_u_tok_id
        if need_dx:
            dx_u_partial = torch.zeros(
                (u_recv, hidden), dtype=torch.bfloat16, device=device
            )

    # Phase 3: Launch Combine BF16 dX (+ dtopk) A2A on comm_stream
    # OVERLAPPED with GEMM 3 (dW2) + gather_x_col_quant + GEMM 4 (dW13) on compute_stream!
    recv_dx_u_back: torch.Tensor | None = None
    recv_dtopk_u_back: torch.Tensor | None = None
    if need_dx:
        recv_dx_u_back = torch.empty(
            (u_send, hidden), dtype=torch.bfloat16, device=device
        )
    if need_dtopk:
        recv_dtopk_u_back = torch.empty(
            (u_send, top_k), dtype=torch.float32, device=device
        )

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
                assert dtopk_u is not None and recv_dtopk_u_back is not None
                dtopk_u.record_stream(comm_stream)
                recv_dtopk_u_back.record_stream(comm_stream)
                dist.all_to_all_single(
                    recv_dtopk_u_back,
                    dtopk_u,
                    output_split_sizes=u_send_splits,
                    input_split_sizes=u_recv_splits,
                    group=ep_group,
                )
        del dx_u_partial, dtopk_u

    # Finish both source-side reductions on the communication stream.
    # They depend only on the return exchange, not the weight GEMMs.
    with torch.cuda.stream(comm_stream):
        dx_out: torch.Tensor | None = None
        if need_dx:
            assert recv_dx_u_back is not None
            dx_bf16 = _csr_reduce_rows_bf16(
                recv_dx_u_back, u_send_tok_idx, num_tokens, hidden
            )
            dx_out = (
                dx_bf16 if hidden_dtype == torch.bfloat16 else dx_bf16.to(hidden_dtype)
            )
            dx_out.record_stream(compute_stream)

        dtopk_out: torch.Tensor | None = None
        if need_dtopk:
            assert recv_dtopk_u_back is not None
            dtopk_f32 = torch.zeros(
                (num_tokens, top_k), dtype=torch.float32, device=device
            )
            if u_send > 0:
                dtopk_f32.index_add_(
                    0, u_send_tok_idx.to(torch.int64), recv_dtopk_u_back
                )
            dtopk_out = (
                dtopk_f32
                if topk_weights_dtype == torch.float32
                else dtopk_f32.to(topk_weights_dtype)
            )
            dtopk_out.record_stream(compute_stream)

    # GEMM 3 can start before X arrives.
    dw2 = None
    if need_dw2:
        if max_tiles == 0:
            dw2 = torch.zeros_like(w2)
        else:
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
            dw2 = dw2_bf16 if w2.dtype == torch.bfloat16 else dw2_bf16.to(w2.dtype)

    # Only dW13 needs the original BF16 X.
    dw13 = None
    if need_dw13:
        assert x_recv_done_event is not None and recv_x_u is not None
        compute_stream.wait_event(x_recv_done_event)
        if max_tiles == 0:
            del recv_x_u
            dw13 = torch.zeros_like(w13)
        else:
            assert (
                m_pad_row_key is not None
                and dgu_col_q is not None
                and dgu_col_sf is not None
            )
            x_col_q, x_col_sf = gather_x_col_quant_bf16(
                recv_x_u,
                m_pad_row_key,
                num_src_rows=u_recv,
                max_tiles=max_tiles,
                hidden=hidden,
            )
            del recv_x_u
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
            dw13 = dw13_bf16 if w13.dtype == torch.bfloat16 else dw13_bf16.to(w13.dtype)

    if need_dx or need_dtopk:
        compute_stream.wait_stream(comm_stream)

    return dx_out, dtopk_out, dw13, dw2


# ---------------------------------------------------------------------------
# Memory-Saving FC1-Recompute Path (Optional: recompute_activations=True)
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

    assert scratch.w13_row_q is not None and scratch.w13_row_sf is not None
    gate_up = grouped_mxfp8_nt_gemm_tiled(
        x_row_q,
        x_row_sf,
        scratch.w13_row_q,
        scratch.w13_row_sf,
        tile_exp,
        num_active_tiles,
        max_tiles=max_tiles,
        gate_up_intermediate=intermediate,
        gate_up_clamp=gate_up_clamp,
    )
    del x_row_q, x_row_sf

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
    if not need_dw13 and not need_dw2:
        return None, None

    if max_tiles == 0:
        dw13_z = (
            torch.zeros(
                (local_experts, 2 * intermediate, hidden),
                dtype=w13_dtype,
                device=device,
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
    scratch_owner: _ScratchOwner | None = None,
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

    scratch = _get_backward_shared_scratch(
        device,
        local_experts,
        hidden,
        intermediate,
        owner=scratch_owner,
        need_fc1_recompute=True,
    )

    if world_size == 1:
        _prepare_backward_weights(
            w13, w2, scratch, need_dx=need_dx, need_fc1_recompute=True
        )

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

        dx = None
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

        dtopk = None
        if need_dtopk:
            dtopk_flat = torch.zeros(
                (num_tokens * top_k,), dtype=torch.float32, device=device
            )
            dtopk_flat.scatter_(0, sorted_slot, d_topk_sorted)
            dtopk = dtopk_flat.view(num_tokens, top_k).to(topk_weights.dtype)

        return dx, dtopk, dw13, dw2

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
        hit_pt = (dst_rank.unsqueeze(0) == peer_ids).any(dim=2)
        u_send_counts_gpu = hit_pt.sum(dim=1, dtype=torch.int32)
        pt_pairs = torch.nonzero(hit_pt, as_tuple=False)
        u_send_tok_idx = pt_pairs[:, 1].to(torch.int32)
        u_send_total_local = int(pt_pairs.shape[0])

        p_u_offsets = torch.zeros((world_size,), dtype=torch.int32, device=device)
        p_u_offsets[1:] = torch.cumsum(u_send_counts_gpu[:-1], dim=0)
        u_local_in_p = torch.arange(
            u_send_total_local, device=device, dtype=torch.int32
        ) - p_u_offsets.index_select(0, pt_pairs[:, 0])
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
        send_w = (
            topk_weights.reshape(-1).to(torch.float32).index_select(0, send_flat_slot)
        )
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

    send_u_bf16 = torch.empty((u_send, 2 * hidden), dtype=torch.bfloat16, device=device)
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
    recv_u_bf16 = torch.empty((u_recv, 2 * hidden), dtype=torch.bfloat16, device=device)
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

    _prepare_backward_weights(
        w13, w2, scratch, need_dx=need_dx, need_fc1_recompute=True
    )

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

    dx_out: torch.Tensor | None = None
    if need_dx:
        assert recv_dx_u_back is not None
        dx_bf16 = _csr_reduce_rows_bf16(
            recv_dx_u_back, u_send_tok_idx, num_tokens, hidden
        )
        dx_out = dx_bf16 if hidden_dtype == torch.bfloat16 else dx_bf16.to(hidden_dtype)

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
# PyTorch Autograd Function wrapping Split-MegaMoE Forward + SM120 MXFP8 Backward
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
        max_tokens_per_rank: int | None = None,
        recompute_activations: bool = False,
    ) -> torch.Tensor:
        num_tokens = hidden_states.shape[0]
        capacity = (
            int(max_tokens_per_rank)
            if max_tokens_per_rank is not None
            else int(backend_workspace.config.max_tokens_per_rank)
        )

        # Stage inputs into pooled workspace (quantizes BF16 hidden_states -> MXFP8 for forward dispatch)
        kernel.stage_inputs(tensors_obj, backend_workspace, quantize_input=True)

        ctx.recompute_activations = bool(recompute_activations)
        ctx.scratch_owner = backend_workspace._backward_scratch
        ctx.world_size = world_size
        ctx.ep_group = ep_group
        ctx.hidden_size = hidden_size
        ctx.logical_intermediate = logical_intermediate
        ctx.gate_up_clamp = gate_up_clamp
        ctx.hidden_dtype = hidden_states.dtype
        ctx.topk_weights_dtype = topk_weights.dtype
        ctx.max_tokens_per_rank = capacity

        expert_counts_list, send_idx, plan = _plan_training_routes(
            topk_ids,
            w13.shape[0],
            world_size,
            ep_group,
            ctx.needs_input_grad,
            recompute_activations,
            _dy_expert_ends(
                world_size,
                w13.shape[0],
                capacity,
                topk_ids.shape[1],
                logical_intermediate,
            ),
        )
        if not recompute_activations:
            ctx.dy_plan = plan
            (
                out_view,
                gu_view,
                tw_view,
                meta_view,
                _counts_view,
                pad_block,
            ) = kernel.compute_with_saved_fc1(
                backend_workspace,
                transformed_weights,
                expert_counts_list,
            )
            out = out_view[:num_tokens].clone()
            gu_saved = gu_view
            total_pool_rows = gu_saved.shape[0]
            ctx.topk_shape = tuple(topk_ids.shape)
            tw_saved = tw_view[:total_pool_rows].clone()
            meta_saved = meta_view[:total_pool_rows].clone()

            if w13.requires_grad:
                x_to_save = (
                    hidden_states
                    if hidden_states.is_contiguous()
                    else hidden_states.contiguous()
                )
            else:
                x_to_save = torch.empty(
                    (0,), dtype=hidden_states.dtype, device=hidden_states.device
                )

            ctx.expert_counts_list = expert_counts_list
            ctx.pad_block = int(pad_block)
            ctx.save_for_backward(
                x_to_save,
                send_idx,
                w13,
                w2,
                gu_saved,
                tw_saved,
                meta_saved,
            )
            return out

        out_view = kernel.compute(
            backend_workspace,
            transformed_weights,
            output=None,
        )
        out = out_view[:num_tokens].clone()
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
        return out

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor):
        need_dx = bool(ctx.needs_input_grad[0])
        need_dtopk = bool(ctx.needs_input_grad[1])
        need_dw13 = bool(ctx.needs_input_grad[2])
        need_dw2 = bool(ctx.needs_input_grad[3])

        if not ctx.recompute_activations:
            (
                x_saved,
                send_idx,
                w13,
                w2,
                gu_saved,
                tw_saved,
                meta_saved,
            ) = ctx.saved_tensors
            dx, dtopk, dw13, dw2 = run_sm120_mxfp8_backward_saved_fc1(
                grad_output,
                x_saved,
                ctx.topk_shape,
                send_idx,
                ctx.dy_plan,
                ctx.topk_weights_dtype,
                w13,
                w2,
                gu_saved,
                tw_saved,
                meta_saved,
                ctx.expert_counts_list,
                ctx.pad_block,
                scratch_owner=ctx.scratch_owner,
                world_size=ctx.world_size,
                ep_group=ctx.ep_group,
                hidden=ctx.hidden_size,
                intermediate=ctx.logical_intermediate,
                max_tokens_per_rank=ctx.max_tokens_per_rank,
                gate_up_clamp=ctx.gate_up_clamp,
                hidden_dtype=ctx.hidden_dtype,
                need_dx=need_dx,
                need_dtopk=need_dtopk,
                need_dw13=need_dw13,
                need_dw2=need_dw2,
            )
        else:
            x_saved, topk_ids, topk_weights, w13, w2 = ctx.saved_tensors
            dx, dtopk, dw13, dw2 = run_sm120_mxfp8_backward(
                grad_output,
                x_saved,
                topk_ids,
                topk_weights,
                w13,
                w2,
                scratch_owner=ctx.scratch_owner,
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
            None,
            None,
        )


__all__ = [
    "Sm120Mxfp8MegaMoEAutogradFn",
    "run_sm120_mxfp8_backward",
    "run_sm120_mxfp8_backward_saved_fc1",
]
