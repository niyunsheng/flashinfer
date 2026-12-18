"""Host-side and fused Triton layout transforms for MXFP8 (E4M3) expert weights."""

from __future__ import annotations

from typing import Tuple

import torch
import triton
import triton.language as tl


FP8_DTYPE = torch.float8_e4m3fn
SCALE_DTYPE = torch.float8_e8m0fnu
SCALE_BLOCK = 32
SCALE_ROW_PADDING = 128
KERNEL_INTERMEDIATE_ALIGNMENT = 128
GATE_UP_INTERLEAVE = 8

TransformedWeights = Tuple[
    Tuple[torch.Tensor, torch.Tensor],
    Tuple[torch.Tensor, torch.Tensor],
]


def ceil_div(value: int, divisor: int) -> int:
    return (value + divisor - 1) // divisor


def round_up(value: int, divisor: int) -> int:
    return ceil_div(value, divisor) * divisor


def kernel_intermediate_size(intermediate: int) -> int:
    """Physical post-SwiGLU width required by K2's K128 MXFP8 tile."""
    return round_up(intermediate, KERNEL_INTERMEDIATE_ALIGNMENT)


def as_fp8(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.dtype == FP8_DTYPE:
        return tensor
    if tensor.dtype == torch.uint8:
        return tensor.view(FP8_DTYPE)
    raise ValueError(
        f"packed MXFP8 data must be uint8 or {FP8_DTYPE}, got {tensor.dtype}"
    )


def as_e8m0(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.dtype == SCALE_DTYPE:
        return tensor
    if tensor.dtype == torch.uint8:
        return tensor.view(SCALE_DTYPE)
    raise ValueError(
        f"MX block scales must be uint8 or {SCALE_DTYPE}, got {tensor.dtype}"
    )


def interleave_gate_up_8(tensor: torch.Tensor, full_width: int) -> torch.Tensor:
    """Convert canonical gate||up rows to the kernel's 8-row alternation."""

    if tensor.ndim != 3 or tensor.shape[1] != full_width:
        raise ValueError(
            f"expected (experts, {full_width}, columns), got {tuple(tensor.shape)}"
        )
    half = full_width // 2
    if half % GATE_UP_INTERLEAVE:
        raise ValueError(
            f"post-SwiGLU width {half} must be divisible by {GATE_UP_INTERLEAVE}"
        )
    experts, _rows, columns = tensor.shape
    pairs = half // GATE_UP_INTERLEAVE
    gate = (
        tensor[:, :half].contiguous().view(experts, pairs, GATE_UP_INTERLEAVE, columns)
    )
    up = tensor[:, half:].contiguous().view(experts, pairs, GATE_UP_INTERLEAVE, columns)
    output = tensor.new_empty((experts, pairs, 2, GATE_UP_INTERLEAVE, columns))
    output[:, :, 0].copy_(gate)
    output[:, :, 1].copy_(up)
    return output.reshape(experts, full_width, columns).contiguous()


def to_blocked(scale: torch.Tensor) -> torch.Tensor:
    """Apply the kernel's 32x4x4 E8M0 scale swizzle."""

    if scale.ndim != 2:
        raise ValueError(f"scale must be 2-D, got {scale.ndim}-D")
    rows, columns = scale.shape
    padded_rows = round_up(rows, SCALE_ROW_PADDING)
    padded_columns = round_up(columns, 4)
    if (rows, columns) != (padded_rows, padded_columns):
        padded = torch.zeros(
            (padded_rows, padded_columns), dtype=scale.dtype, device=scale.device
        )
        padded[:rows, :columns] = scale
    else:
        padded = scale
    blocks = padded.view(
        padded_rows // SCALE_ROW_PADDING, SCALE_ROW_PADDING, padded_columns // 4, 4
    ).permute(0, 2, 1, 3)
    return blocks.reshape(-1, 4, 32, 4).transpose(1, 2).reshape(-1).contiguous()


def stack_byte_tensors(tensors: list[torch.Tensor]) -> torch.Tensor:
    if not tensors:
        raise ValueError("at least one tensor is required")
    return torch.stack([tensor.view(torch.uint8) for tensor in tensors]).view(
        tensors[0].dtype
    )


def _quantize_mxfp8_blocks(tensor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize ``(..., K)`` floating-point tensor along K into E4M3 + E8M0 (block=32)."""

    if tensor.shape[-1] % SCALE_BLOCK != 0:
        raise ValueError(
            f"trailing K dimension ({tensor.shape[-1]}) must be divisible by {SCALE_BLOCK}"
        )
    orig_shape = tensor.shape
    num_blocks = orig_shape[-1] // SCALE_BLOCK
    x = tensor.to(torch.float32).reshape(*orig_shape[:-1], num_blocks, SCALE_BLOCK)
    amax = x.abs().amax(dim=-1).clamp_min(1.0e-4)
    scale = amax / 448.0
    scale_bits = scale.view(torch.int32)
    exp = ((scale_bits >> 23) & 0xFF) + ((scale_bits & 0x7FFFFF) != 0).to(torch.int32)
    exp = exp.clamp(1, 254)
    rounded_scale = (exp << 23).view(torch.float32)
    q = (x / rounded_scale.unsqueeze(-1)).reshape(orig_shape).to(FP8_DTYPE).contiguous()
    sf = exp.to(torch.uint8).view(SCALE_DTYPE).contiguous()
    return q, sf


@triton.jit
def _fused_quantize_fwd_weight_kernel(
    W_ptr,
    Q_ptr,
    SF_ptr,
    stride_we: tl.constexpr,
    stride_wr: tl.constexpr,
    stride_wc: tl.constexpr,
    SRC_ROWS: tl.constexpr,
    SRC_COLS: tl.constexpr,
    OUT_ROWS: tl.constexpr,
    OUT_COLS: tl.constexpr,
    SF_STRIDE_E: tl.constexpr,
    NUM_C_BLK4: tl.constexpr,
    INTERLEAVE_GATE_UP: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCKS_K: tl.constexpr,
):
    """Fused BF16/FP16/FP32 -> MXFP8 E4M3 + optional 8-row gate/up interleave + 32x4x4 E8M0 swizzle."""
    pid_r = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_e = tl.program_id(2)

    dst_rows = pid_r * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    row_in_bounds = dst_rows < OUT_ROWS

    if INTERLEAVE_GATE_UP:
        half_src: tl.constexpr = SRC_ROWS // 2
        pair_idx = dst_rows // 16
        in_pair = dst_rows % 16
        logical_half_row = pair_idx * 8 + (in_pair % 8)
        row_valid = row_in_bounds & (logical_half_row < half_src)
        src_rows = tl.where(
            in_pair < 8, logical_half_row, half_src + logical_half_row
        )
    else:
        row_valid = row_in_bounds & (dst_rows < SRC_ROWS)
        src_rows = dst_rows

    c_blk_base = pid_c * BLOCKS_K
    c_blks = c_blk_base + tl.arange(0, BLOCKS_K)
    sf_cols: tl.constexpr = OUT_COLS // 32
    c_blk_in_bounds = c_blks < sf_cols

    col_offs = c_blk_base * 32 + tl.arange(0, BLOCKS_K * 32)
    col_valid = col_offs < SRC_COLS

    load_mask = row_valid[:, None] & col_valid[None, :]
    w_ptrs = (
        W_ptr
        + pid_e.to(tl.int64) * stride_we
        + src_rows[:, None].to(tl.int64) * stride_wr
        + col_offs[None, :].to(tl.int64) * stride_wc
    )
    x = tl.load(w_ptrs, mask=load_mask, other=0.0).to(tl.float32)
    x_grp = tl.reshape(x, [BLOCK_ROWS, BLOCKS_K, 32])

    amax = tl.maximum(tl.max(tl.abs(x_grp), axis=2), 1.0e-4)
    scale = amax / 448.0
    scale_bits = scale.to(tl.uint32, bitcast=True)
    exp = ((scale_bits >> 23) & 0xFF) + ((scale_bits & 0x7FFFFF) != 0).to(tl.uint32)
    exp = tl.minimum(tl.maximum(exp, 1), 254)
    rounded_scale = (exp << 23).to(tl.float32, bitcast=True)

    active_block = row_valid[:, None] & ((c_blks * 32)[None, :] < SRC_COLS)
    q_grp = tl.where(
        active_block[:, :, None],
        x_grp * (1.0 / rounded_scale)[:, :, None],
        0.0,
    )
    q_flat = tl.reshape(q_grp, [BLOCK_ROWS, BLOCKS_K * 32]).to(tl.float8e4nv)

    q_mask = row_in_bounds[:, None] & (col_offs[None, :] < OUT_COLS)
    q_ptrs = (
        Q_ptr
        + pid_e.to(tl.int64) * (OUT_ROWS * OUT_COLS)
        + dst_rows[:, None].to(tl.int64) * OUT_COLS
        + col_offs[None, :].to(tl.int64)
    )
    tl.store(q_ptrs, q_flat, mask=q_mask)

    exp_u8 = tl.where(active_block, exp, 0).to(tl.uint8)
    r_blk128 = dst_rows // 128
    r_rem128 = dst_rows % 128
    r_sub4 = r_rem128 // 32
    r_in32 = r_rem128 % 32
    c_blk4 = c_blks // 4
    c_in4 = c_blks % 4

    swiz_idx = (
        (
            (r_blk128[:, None] * NUM_C_BLK4 + c_blk4[None, :]) * 32
            + r_in32[:, None]
        )
        * 4
        + r_sub4[:, None]
    ) * 4 + c_in4[None, :]

    sf_mask = row_in_bounds[:, None] & c_blk_in_bounds[None, :]
    sf_ptrs = SF_ptr + pid_e.to(tl.int64) * SF_STRIDE_E + swiz_idx.to(tl.int64)
    tl.store(sf_ptrs, exp_u8, mask=sf_mask)


def allocate_transformed_weight_buffers(
    local_experts: int,
    *,
    hidden: int,
    kernel_intermediate: int,
    device: torch.device,
) -> TransformedWeights:
    """Allocate persistent MXFP8 forward weight & swizzled scale buffers."""
    fc1_rows = 2 * kernel_intermediate
    fc1_sf_cols = round_up(hidden // SCALE_BLOCK, 4)
    fc1_sf_bytes = round_up(fc1_rows, SCALE_ROW_PADDING) * fc1_sf_cols

    fc2_rows = hidden
    fc2_sf_cols = round_up(kernel_intermediate // SCALE_BLOCK, 4)
    fc2_sf_bytes = round_up(fc2_rows, SCALE_ROW_PADDING) * fc2_sf_cols

    fc1_weight = torch.empty(
        (local_experts, fc1_rows, hidden), dtype=FP8_DTYPE, device=device
    )
    fc1_scale = torch.zeros(
        (local_experts, fc1_sf_bytes), dtype=torch.uint8, device=device
    ).view(SCALE_DTYPE)
    fc2_weight = torch.empty(
        (local_experts, fc2_rows, kernel_intermediate), dtype=FP8_DTYPE, device=device
    )
    fc2_scale = torch.zeros(
        (local_experts, fc2_sf_bytes), dtype=torch.uint8, device=device
    ).view(SCALE_DTYPE)
    return (fc1_weight, fc1_scale), (fc2_weight, fc2_scale)


def quantize_bf16_weights_into(
    w13: torch.Tensor,
    w2: torch.Tensor,
    out: TransformedWeights,
    *,
    hidden: int,
    intermediate: int,
    kernel_intermediate: int | None = None,
) -> TransformedWeights:
    """Fused in-place BF16/FP16/FP32 -> MXFP8 forward weight quantization (preserves data_ptr)."""
    k_inter = (
        kernel_intermediate_size(intermediate)
        if kernel_intermediate is None
        else kernel_intermediate
    )
    local_experts = w13.shape[0]
    expected_w13 = (local_experts, 2 * intermediate, hidden)
    expected_w2 = (local_experts, hidden, intermediate)
    if tuple(w13.shape) != expected_w13:
        raise ValueError(f"w13 must have shape {expected_w13}, got {tuple(w13.shape)}")
    if tuple(w2.shape) != expected_w2:
        raise ValueError(f"w2 must have shape {expected_w2}, got {tuple(w2.shape)}")
    if hidden % SCALE_BLOCK != 0 or intermediate % SCALE_BLOCK != 0 or k_inter % SCALE_BLOCK != 0:
        raise ValueError("hidden and intermediate sizes must be multiples of 32")

    (fc1_weight, fc1_scale), (fc2_weight, fc2_scale) = out

    # Launch fused kernel for W13 (with 8-row gate/up interleave and optional intermediate zero-pad)
    block_rows = 16
    blocks_k = 4
    fc1_out_rows = 2 * k_inter
    fc1_num_c_blk4 = round_up(hidden // SCALE_BLOCK, 4) // 4
    grid_w13 = (
        triton.cdiv(fc1_out_rows, block_rows),
        triton.cdiv(hidden // SCALE_BLOCK, blocks_k),
        local_experts,
    )
    _fused_quantize_fwd_weight_kernel[grid_w13](
        w13,
        fc1_weight,
        fc1_scale.view(torch.uint8),
        stride_we=w13.stride(0),
        stride_wr=w13.stride(1),
        stride_wc=w13.stride(2),
        SRC_ROWS=2 * intermediate,
        SRC_COLS=hidden,
        OUT_ROWS=fc1_out_rows,
        OUT_COLS=hidden,
        SF_STRIDE_E=fc1_scale.shape[1],
        NUM_C_BLK4=fc1_num_c_blk4,
        INTERLEAVE_GATE_UP=True,
        BLOCK_ROWS=block_rows,
        BLOCKS_K=blocks_k,
        num_warps=4,
    )

    # Launch fused kernel for W2 (no interleave, optional trailing column zero-pad)
    fc2_num_c_blk4 = round_up(k_inter // SCALE_BLOCK, 4) // 4
    grid_w2 = (
        triton.cdiv(hidden, block_rows),
        triton.cdiv(k_inter // SCALE_BLOCK, blocks_k),
        local_experts,
    )
    _fused_quantize_fwd_weight_kernel[grid_w2](
        w2,
        fc2_weight,
        fc2_scale.view(torch.uint8),
        stride_we=w2.stride(0),
        stride_wr=w2.stride(1),
        stride_wc=w2.stride(2),
        SRC_ROWS=hidden,
        SRC_COLS=intermediate,
        OUT_ROWS=hidden,
        OUT_COLS=k_inter,
        SF_STRIDE_E=fc2_scale.shape[1],
        NUM_C_BLK4=fc2_num_c_blk4,
        INTERLEAVE_GATE_UP=False,
        BLOCK_ROWS=block_rows,
        BLOCKS_K=blocks_k,
        num_warps=4,
    )
    return out


def transform_prequantized_weights(
    w13: torch.Tensor,
    w2: torch.Tensor,
    w13_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    *,
    hidden: int,
    intermediate: int,
    kernel_intermediate: int | None = None,
) -> TransformedWeights:
    """Canonical MXFP8 W13/W2 and plain E8M0 scales to kernel-ready layout."""

    k_inter = (
        intermediate if kernel_intermediate is None else int(kernel_intermediate)
    )
    local_experts = w13.shape[0]
    expected_w13 = (local_experts, 2 * intermediate, hidden)
    expected_w2 = (local_experts, hidden, intermediate)
    expected_w13_scale = (local_experts, 2 * intermediate, hidden // SCALE_BLOCK)
    expected_w2_scale = (local_experts, hidden, intermediate // SCALE_BLOCK)
    for name, tensor, expected in (
        ("w13", w13, expected_w13),
        ("w2", w2, expected_w2),
        ("w13_scale", w13_scale, expected_w13_scale),
        ("w2_scale", w2_scale, expected_w2_scale),
    ):
        if tuple(tensor.shape) != expected:
            raise ValueError(
                f"{name} must have shape {expected}, got {tuple(tensor.shape)}"
            )

    w13_fp8 = as_fp8(w13)
    w2_fp8 = as_fp8(w2)
    w13_sf = as_e8m0(w13_scale)
    w2_sf = as_e8m0(w2_scale)

    if k_inter > intermediate:
        pad = k_inter - intermediate
        pad_sf = pad // SCALE_BLOCK
        w13_u8 = w13_fp8.view(torch.uint8)
        gate_u8 = torch.nn.functional.pad(w13_u8[:, :intermediate], (0, 0, 0, pad))
        up_u8 = torch.nn.functional.pad(w13_u8[:, intermediate:], (0, 0, 0, pad))
        w13_fp8 = torch.cat([gate_u8, up_u8], dim=1).view(FP8_DTYPE)

        w13_sf_u8 = w13_sf.view(torch.uint8)
        gate_sf = torch.nn.functional.pad(w13_sf_u8[:, :intermediate], (0, 0, 0, pad))
        up_sf = torch.nn.functional.pad(w13_sf_u8[:, intermediate:], (0, 0, 0, pad))
        w13_sf = torch.cat([gate_sf, up_sf], dim=1).view(SCALE_DTYPE)

        w2_fp8 = torch.nn.functional.pad(w2_fp8.view(torch.uint8), (0, pad)).view(FP8_DTYPE)
        w2_sf = torch.nn.functional.pad(w2_sf.view(torch.uint8), (0, pad_sf)).view(SCALE_DTYPE)

    fc1_weight = interleave_gate_up_8(w13_fp8, 2 * k_inter)
    fc2_weight = w2_fp8.contiguous()
    fc1_scale = interleave_gate_up_8(w13_sf, 2 * k_inter)
    fc2_scale = w2_sf.contiguous()
    fc1_swizzled = stack_byte_tensors(
        [to_blocked(fc1_scale[expert]) for expert in range(local_experts)]
    )
    fc2_swizzled = stack_byte_tensors(
        [to_blocked(fc2_scale[expert]) for expert in range(local_experts)]
    )
    return (fc1_weight, fc1_swizzled), (fc2_weight, fc2_swizzled)


def quantize_bf16_weights(
    w13: torch.Tensor,
    w2: torch.Tensor,
    *,
    hidden: int,
    intermediate: int,
    kernel_intermediate: int | None = None,
) -> TransformedWeights:
    """Quantize canonical BF16/FP16/FP32 W13/W2 into kernel-ready MXFP8 layout."""

    k_inter = intermediate if kernel_intermediate is None else int(kernel_intermediate)
    if w13.is_cuda and w2.is_cuda:
        out = allocate_transformed_weight_buffers(
            w13.shape[0],
            hidden=hidden,
            kernel_intermediate=k_inter,
            device=w13.device,
        )
        return quantize_bf16_weights_into(
            w13,
            w2,
            out,
            hidden=hidden,
            intermediate=intermediate,
            kernel_intermediate=k_inter,
        )

    local_experts = w13.shape[0]
    expected_w13 = (local_experts, 2 * intermediate, hidden)
    expected_w2 = (local_experts, hidden, intermediate)
    if tuple(w13.shape) != expected_w13:
        raise ValueError(f"w13 must have shape {expected_w13}, got {tuple(w13.shape)}")
    if tuple(w2.shape) != expected_w2:
        raise ValueError(f"w2 must have shape {expected_w2}, got {tuple(w2.shape)}")
    w13_q, w13_sf = _quantize_mxfp8_blocks(w13)
    w2_q, w2_sf = _quantize_mxfp8_blocks(w2)
    return transform_prequantized_weights(
        w13_q,
        w2_q,
        w13_sf,
        w2_sf,
        hidden=hidden,
        intermediate=intermediate,
        kernel_intermediate=k_inter,
    )


def dequantize_transformed_weights_to_bf16(
    transformed: TransformedWeights,
    *,
    hidden: int,
    intermediate: int,
    kernel_intermediate: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reconstruct canonical BF16 ``(w13, w2)`` from swizzled MXFP8 weights (for frozen-weight dX)."""
    k_inter = (
        kernel_intermediate_size(intermediate)
        if kernel_intermediate is None
        else int(kernel_intermediate)
    )
    (fc1_w, fc1_sf_swiz), (fc2_w, fc2_sf_swiz) = transformed
    experts = fc1_w.shape[0]

    def _unswizzle_and_dequant(
        q: torch.Tensor, sf_swiz: torch.Tensor, rows: int, cols: int
    ) -> torch.Tensor:
        sf_cols = cols // SCALE_BLOCK
        pad_r = round_up(rows, SCALE_ROW_PADDING)
        pad_c = round_up(sf_cols, 4)
        u8 = (
            sf_swiz.view(torch.uint8)
            .view(experts, pad_r // SCALE_ROW_PADDING, pad_c // 4, 32, 4, 4)
            .transpose(3, 4)
            .reshape(experts, pad_r // SCALE_ROW_PADDING, pad_c // 4, SCALE_ROW_PADDING, 4)
            .permute(0, 1, 3, 2, 4)
            .reshape(experts, pad_r, pad_c)[:, :rows, :sf_cols]
        )
        scales = (u8.to(torch.int32) << 23).view(torch.float32)
        deq = (
            q.to(torch.float32).view(experts, rows, sf_cols, SCALE_BLOCK)
            * scales.unsqueeze(-1)
        )
        return deq.reshape(experts, rows, cols).to(torch.bfloat16)

    fc1_deq = _unswizzle_and_dequant(fc1_w, fc1_sf_swiz, 2 * k_inter, hidden)
    pairs = k_inter // GATE_UP_INTERLEAVE
    fc1_pairs = fc1_deq.view(experts, pairs, 2, GATE_UP_INTERLEAVE, hidden)
    gate = fc1_pairs[:, :, 0].reshape(experts, k_inter, hidden)[:, :intermediate]
    up = fc1_pairs[:, :, 1].reshape(experts, k_inter, hidden)[:, :intermediate]
    w13_bf16 = torch.cat([gate, up], dim=1).contiguous()

    fc2_deq = _unswizzle_and_dequant(fc2_w, fc2_sf_swiz, hidden, k_inter)
    w2_bf16 = fc2_deq[:, :, :intermediate].contiguous()
    return w13_bf16, w2_bf16


__all__ = [
    "FP8_DTYPE",
    "KERNEL_INTERMEDIATE_ALIGNMENT",
    "SCALE_BLOCK",
    "SCALE_DTYPE",
    "TransformedWeights",
    "allocate_transformed_weight_buffers",
    "ceil_div",
    "dequantize_transformed_weights_to_bf16",
    "interleave_gate_up_8",
    "kernel_intermediate_size",
    "quantize_bf16_weights",
    "quantize_bf16_weights_into",
    "round_up",
    "to_blocked",
    "transform_prequantized_weights",
]
