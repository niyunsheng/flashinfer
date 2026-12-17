"""SM120 MXFP8 x MXFP8 Split-MegaMoE Training (Forward + Backward + Optimizer) tests.

Single-rank:
    pytest tests/moe_ep/test_sm120_mxfp8_training.py -v
Multi-rank (EP=4 or EP=8):
    torchrun --nproc_per_node=8 -m pytest tests/moe_ep/test_sm120_mxfp8_training.py -v
"""

from __future__ import annotations

import os

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F


def _require_sm120_w8a8_green_context() -> None:
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    if torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("requires SM120 GPU")
    from flashinfer.jit.cpp_ext import get_cuda_version

    if get_cuda_version().major < 13:
        pytest.skip("SM120 W8A8 Green Context tests require CUDA toolkit 13+")


def _cosine_similarity(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.detach().float().reshape(-1)
    bf = b.detach().float().reshape(-1)
    denom = (af.norm() * bf.norm()).clamp_min(1e-12)
    return float(torch.dot(af, bf) / denom)


def _reference_moe_fwd_bwd_local(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    all_w13: torch.Tensor,
    all_w2: torch.Tensor,
    grad_out: torch.Tensor,
    *,
    intermediate: int,
    gate_up_clamp: float | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact FP32 autograd reference over global expert weights."""
    x_ref = hidden_states.detach().float().requires_grad_(True)
    tw_ref = topk_weights.detach().float().requires_grad_(True)
    w13_ref = all_w13.detach().float().requires_grad_(True)
    w2_ref = all_w2.detach().float().requires_grad_(True)

    num_tokens, top_k = topk_ids.shape
    num_experts = w13_ref.shape[0]
    out_rows = []
    for t in range(num_tokens):
        acc = torch.zeros((x_ref.shape[1],), dtype=torch.float32, device=x_ref.device)
        for s in range(top_k):
            e = int(topk_ids[t, s].item())
            if e < 0 or e >= num_experts:
                continue
            gu = torch.mv(w13_ref[e], x_ref[t])
            gate = gu[:intermediate]
            up = gu[intermediate:]
            if gate_up_clamp is not None:
                gate = gate.clamp(max=gate_up_clamp)
                up = up.clamp(min=-gate_up_clamp, max=gate_up_clamp)
            act = F.silu(gate) * up
            y = torch.mv(w2_ref[e], act) * tw_ref[t, s]
            acc = acc + y
        out_rows.append(acc)

    out_ref = (
        torch.stack(out_rows, dim=0)
        if num_tokens > 0
        else torch.zeros_like(x_ref)
    )
    loss = (out_ref * grad_out.detach().float()).sum()
    loss.backward()
    assert (
        x_ref.grad is not None
        and tw_ref.grad is not None
        and w13_ref.grad is not None
        and w2_ref.grad is not None
    )
    return (
        out_ref.detach(),
        x_ref.grad.detach(),
        tw_ref.grad.detach(),
        w13_ref.grad.detach(),
        w2_ref.grad.detach(),
    )


@pytest.mark.arch_sm120
@pytest.mark.parametrize("intermediate", (256, 320))
def test_fused_weight_quantizer_matches_reference(intermediate: int) -> None:
    _require_sm120_w8a8_green_context()
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        pytest.skip("single-rank unit test")

    from flashinfer.moe_ep.shims.sm120.split_mxfp8_cutedsl.weights import (
        _quantize_mxfp8_blocks,
        dequantize_transformed_weights_to_bf16,
        kernel_intermediate_size,
        quantize_bf16_weights,
        transform_prequantized_weights,
    )

    g = torch.Generator(device="cuda").manual_seed(1234)
    experts, hidden = 4, 256
    k_inter = kernel_intermediate_size(intermediate)
    w13 = torch.randn(
        experts, 2 * intermediate, hidden, dtype=torch.bfloat16, device="cuda", generator=g
    ) * 0.5
    w2 = torch.randn(
        experts, hidden, intermediate, dtype=torch.bfloat16, device="cuda", generator=g
    ) * 0.5

    (fc1_q, fc1_sf), (fc2_q, fc2_sf) = quantize_bf16_weights(
        w13, w2, hidden=hidden, intermediate=intermediate, kernel_intermediate=k_inter
    )

    w13_rq, w13_rsf = _quantize_mxfp8_blocks(w13)
    w2_rq, w2_rsf = _quantize_mxfp8_blocks(w2)
    (ref_fc1_q, ref_fc1_sf), (ref_fc2_q, ref_fc2_sf) = transform_prequantized_weights(
        w13_rq,
        w2_rq,
        w13_rsf,
        w2_rsf,
        hidden=hidden,
        intermediate=intermediate,
        kernel_intermediate=k_inter,
    )

    torch.testing.assert_close(fc1_q.view(torch.uint8), ref_fc1_q.view(torch.uint8))
    torch.testing.assert_close(fc1_sf.view(torch.uint8), ref_fc1_sf.view(torch.uint8))
    torch.testing.assert_close(fc2_q.view(torch.uint8), ref_fc2_q.view(torch.uint8))
    torch.testing.assert_close(fc2_sf.view(torch.uint8), ref_fc2_sf.view(torch.uint8))

    w13_deq, w2_deq = dequantize_transformed_weights_to_bf16(
        ((fc1_q, fc1_sf), (fc2_q, fc2_sf)),
        hidden=hidden,
        intermediate=intermediate,
        kernel_intermediate=k_inter,
    )
    assert _cosine_similarity(w13_deq, w13) > 0.999
    assert _cosine_similarity(w2_deq, w2) > 0.999


@pytest.mark.arch_sm120
@pytest.mark.parametrize("intermediate", (512, 320))
@pytest.mark.parametrize("gate_up_clamp", (None, 4.5))
def test_sm120_mxfp8_single_rank_fwd_bwd_accuracy(
    intermediate: int, gate_up_clamp: float | None
) -> None:
    _require_sm120_w8a8_green_context()
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        pytest.skip("single-rank test")

    from flashinfer.moe_ep import (
        BootstrapConfig,
        FleetParams,
        MegaConfig,
        MoEEpLayer,
        MoEEpTensors,
        MoEWeightPack,
        Sm120_Mxfp8_Mxfp8_Bf16_Cutedsl_MegaMoeConfig,
    )

    g = torch.Generator(device="cuda").manual_seed(42)
    tokens, capacity, hidden, experts, topk = 197, 256, 512, 8, 4

    x = (
        torch.randn(tokens, hidden, dtype=torch.bfloat16, device="cuda", generator=g)
        * 0.8
    ).requires_grad_(True)
    scores = torch.randn(tokens, experts, dtype=torch.float32, device="cuda", generator=g)
    topk_w_raw, topk_ids = torch.topk(scores, topk, dim=-1)
    topk_ids = topk_ids.to(torch.int32)
    # Inject masked routes (-1) and zero routing weights to test edge cases
    topk_ids[0, -1] = -1
    topk_ids[13, 1:] = -1
    topk_w = torch.softmax(topk_w_raw, dim=-1)
    topk_w = topk_w.clone()
    topk_w[5, 0] = 0.0
    topk_w = topk_w.detach().requires_grad_(True)

    w13 = nn.Parameter(
        torch.randn(
            experts,
            2 * intermediate,
            hidden,
            dtype=torch.bfloat16,
            device="cuda",
            generator=g,
        )
        * 0.12
    )
    w2 = nn.Parameter(
        torch.randn(
            experts,
            hidden,
            intermediate,
            dtype=torch.bfloat16,
            device="cuda",
            generator=g,
        )
        * 0.12
    )
    grad_out = torch.randn(
        tokens, hidden, dtype=torch.bfloat16, device="cuda", generator=g
    ) * 0.5

    layer = MoEEpLayer(
        bootstrap=BootstrapConfig(world_size=1, rank=0),
        fleet_params=FleetParams(
            num_experts=experts,
            max_tokens_per_rank=capacity,
            token_hidden_size=hidden,
        ),
        weights=MoEWeightPack(w13=w13, w2=w2),
        backend=MegaConfig(
            megakernel=Sm120_Mxfp8_Mxfp8_Bf16_Cutedsl_MegaMoeConfig(
                intermediate_size=intermediate,
                top_k=topk,
                gate_up_clamp=gate_up_clamp,
                trainable=True,
            )
        ),
    )
    try:
        out = layer(
            MoEEpTensors(
                hidden_states=x,
                topk_ids=topk_ids,
                topk_weights=topk_w,
            )
        )
        out.backward(grad_out)
        torch.cuda.synchronize()

        assert x.grad is not None and torch.isfinite(x.grad).all()
        assert topk_w.grad is not None and torch.isfinite(topk_w.grad).all()
        assert w13.grad is not None and torch.isfinite(w13.grad).all()
        assert w2.grad is not None and torch.isfinite(w2.grad).all()

        ref_out, ref_dx, ref_dtw, ref_dw13, ref_dw2 = _reference_moe_fwd_bwd_local(
            x,
            topk_ids,
            topk_w,
            w13,
            w2,
            grad_out,
            intermediate=intermediate,
            gate_up_clamp=gate_up_clamp,
        )

        min_dw_cos = 0.9965 if gate_up_clamp is None else 0.994
        assert _cosine_similarity(out, ref_out) > 0.996
        assert _cosine_similarity(x.grad, ref_dx) > 0.995
        assert _cosine_similarity(topk_w.grad, ref_dtw) > 0.996
        assert _cosine_similarity(w13.grad, ref_dw13) > min_dw_cos
        assert _cosine_similarity(w2.grad, ref_dw2) > 0.9965
        # Masked slots must receive exact zero routing gradient
        assert float(topk_w.grad[0, -1].item()) == 0.0
        assert torch.all(topk_w.grad[13, 1:] == 0.0)

        # Tiny upstream gradient (1e-6) must preserve UE8M0 dynamic range without scale floor clipping
        if gate_up_clamp is None and intermediate == 512:
            x.grad = None
            topk_w.grad = None
            w13.grad = None
            w2.grad = None
            grad_tiny = (grad_out.float() * 1e-6).to(torch.bfloat16)
            out_tiny = layer(
                MoEEpTensors(
                    hidden_states=x,
                    topk_ids=topk_ids,
                    topk_weights=topk_w,
                )
            )
            out_tiny.backward(grad_tiny)
            _, ref_dx_t, _, ref_dw13_t, ref_dw2_t = _reference_moe_fwd_bwd_local(
                x,
                topk_ids,
                topk_w,
                w13,
                w2,
                grad_tiny,
                intermediate=intermediate,
                gate_up_clamp=gate_up_clamp,
            )
            assert _cosine_similarity(x.grad, ref_dx_t) > 0.995
            assert _cosine_similarity(w13.grad, ref_dw13_t) > 0.996
            assert _cosine_similarity(w2.grad, ref_dw2_t) > 0.996
    finally:
        layer.destroy()


@pytest.mark.arch_sm120
def test_sm120_mxfp8_sparse_empty_experts_and_multilayer_optimizer() -> None:
    _require_sm120_w8a8_green_context()
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        pytest.skip("single-rank test")

    from flashinfer.moe_ep import (
        BootstrapConfig,
        FleetParams,
        MegaConfig,
        MoEEpLayer,
        MoEEpTensors,
        MoEWeightPack,
        Sm120_Mxfp8_Mxfp8_Bf16_Cutedsl_MegaMoeConfig,
    )

    g = torch.Generator(device="cuda").manual_seed(99)
    tokens, capacity, hidden, intermediate, experts, topk = 6, 128, 256, 320, 16, 2

    layers = []
    params = []
    for idx in range(3):
        w13 = nn.Parameter(
            torch.randn(
                experts,
                2 * intermediate,
                hidden,
                dtype=torch.bfloat16,
                device="cuda",
                generator=g,
            )
            * 0.06
        )
        w2 = nn.Parameter(
            torch.randn(
                experts,
                hidden,
                intermediate,
                dtype=torch.bfloat16,
                device="cuda",
                generator=g,
            )
            * 0.06
        )
        layer = MoEEpLayer(
            bootstrap=BootstrapConfig(world_size=1, rank=0),
            fleet_params=FleetParams(
                num_experts=experts,
                max_tokens_per_rank=capacity,
                token_hidden_size=hidden,
            ),
            weights=MoEWeightPack(w13=w13, w2=w2),
            backend=MegaConfig(
                megakernel=Sm120_Mxfp8_Mxfp8_Bf16_Cutedsl_MegaMoeConfig(
                    intermediate_size=intermediate,
                    top_k=topk,
                    trainable=True,
                )
            ),
        )
        layers.append(layer)
        params.extend(layer.parameters())

    try:
        # Only route to experts {0, 3, 7}; remaining 13 experts receive 0 tokens!
        topk_ids = torch.tensor(
            [[0, 3], [3, 7], [0, 7], [3, 0], [7, 3], [0, -1]],
            dtype=torch.int32,
            device="cuda",
        )
        topk_w_base = torch.full(
            (tokens, topk), 0.5, dtype=torch.float32, device="cuda"
        )
        x_base = torch.randn(
            tokens, hidden, dtype=torch.bfloat16, device="cuda", generator=g
        ) * 0.5
        target = torch.zeros_like(x_base)

        opt = torch.optim.AdamW(params, lr=2e-3)
        orig_ptrs = [
            (
                lyr.get_transformed_weights()[0][0].data_ptr(),
                lyr.get_transformed_weights()[1][0].data_ptr(),
            )
            for lyr in layers
        ]

        losses = []
        for _step in range(5):
            opt.zero_grad(set_to_none=True)
            h = x_base.detach().requires_grad_(True)
            for lyr in layers:
                tw = topk_w_base.detach().requires_grad_(True)
                h = h + lyr(
                    MoEEpTensors(hidden_states=h, topk_ids=topk_ids, topk_weights=tw)
                )
            loss = ((h.float() - target.float()) ** 2).mean()
            loss.backward()
            losses.append(float(loss.item()))

            # Unused experts (e.g. expert 1, 2, 15) must have exact zero dW
            for lyr in layers:
                assert lyr.w13.grad is not None and lyr.w2.grad is not None
                assert float(lyr.w13.grad[1].abs().max().item()) == 0.0
                assert float(lyr.w2.grad[15].abs().max().item()) == 0.0

            opt.step()

        # Verify pointer stability across optimizer steps & monotonic loss reduction
        new_ptrs = [
            (
                lyr.get_transformed_weights()[0][0].data_ptr(),
                lyr.get_transformed_weights()[1][0].data_ptr(),
            )
            for lyr in layers
        ]
        assert new_ptrs == orig_ptrs
        assert losses[-1] < losses[0] * 0.7, f"losses did not decrease: {losses}"
    finally:
        for lyr in reversed(layers):
            lyr.destroy()


@pytest.mark.gpu_resources(count=8, launcher="torchrun", ranks=8)
@pytest.mark.arch_sm120
@pytest.mark.parametrize("intermediate", (512, 320))
def test_sm120_mxfp8_multirank_ep_fwd_bwd_and_step(intermediate: int) -> None:
    _require_sm120_w8a8_green_context()
    import torch.distributed as dist

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size < 2:
        pytest.skip("requires torchrun WORLD_SIZE >= 2")
    rank = int(os.environ["RANK"])
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))

    from flashinfer.moe_ep import (
        BootstrapConfig,
        FleetParams,
        MegaConfig,
        MoEEpLayer,
        MoEEpTensors,
        MoEWeightPack,
        Sm120_Mxfp8_Mxfp8_Bf16_Cutedsl_MegaMoeConfig,
    )

    hidden = 512
    local_experts = 4
    experts = world_size * local_experts
    topk = 4
    capacity = 256
    # Asymmetric live token count per rank
    tokens = 96 + 13 * rank

    g_w = torch.Generator(device="cuda").manual_seed(500 + rank)
    g_x = torch.Generator(device="cuda").manual_seed(800 + rank)

    x = (
        torch.randn(tokens, hidden, dtype=torch.bfloat16, device="cuda", generator=g_x)
        * 0.5
    ).requires_grad_(True)
    scores = torch.randn(
        tokens, experts, dtype=torch.float32, device="cuda", generator=g_x
    )
    tw_raw, topk_ids = torch.topk(scores, topk, dim=-1)
    topk_ids = topk_ids.to(torch.int32)
    topk_ids[0, -1] = -1
    topk_w = torch.softmax(tw_raw, dim=-1).detach().requires_grad_(True)
    grad_out = (
        torch.randn(tokens, hidden, dtype=torch.bfloat16, device="cuda", generator=g_x)
        * 0.5
    )

    w13 = nn.Parameter(
        torch.randn(
            local_experts,
            2 * intermediate,
            hidden,
            dtype=torch.bfloat16,
            device="cuda",
            generator=g_w,
        )
        * 0.15
    )
    w2 = nn.Parameter(
        torch.randn(
            local_experts,
            hidden,
            intermediate,
            dtype=torch.bfloat16,
            device="cuda",
            generator=g_w,
        )
        * 0.15
    )

    layer = MoEEpLayer(
        bootstrap=BootstrapConfig(world_size=world_size, rank=rank),
        fleet_params=FleetParams(
            num_experts=experts,
            max_tokens_per_rank=capacity,
            token_hidden_size=hidden,
        ),
        weights=MoEWeightPack(w13=w13, w2=w2),
        backend=MegaConfig(
            megakernel=Sm120_Mxfp8_Mxfp8_Bf16_Cutedsl_MegaMoeConfig(
                intermediate_size=intermediate,
                top_k=topk,
                gate_up_clamp=6.0,
                trainable=True,
            )
        ),
    )
    try:
        out = layer(
            MoEEpTensors(
                hidden_states=x,
                topk_ids=topk_ids,
                topk_weights=topk_w,
            )
        )
        out.backward(grad_out)
        torch.cuda.synchronize()
        dist.barrier()

        # Build distributed FP32 oracle across all EP ranks
        all_w13_list = [torch.empty_like(w13.detach()) for _ in range(world_size)]
        all_w2_list = [torch.empty_like(w2.detach()) for _ in range(world_size)]
        dist.all_gather(all_w13_list, w13.detach())
        dist.all_gather(all_w2_list, w2.detach())
        global_w13 = torch.cat(all_w13_list, dim=0)
        global_w2 = torch.cat(all_w2_list, dim=0)

        ref_out, ref_dx, ref_dtw, local_dw13, local_dw2 = _reference_moe_fwd_bwd_local(
            x,
            topk_ids,
            topk_w,
            global_w13,
            global_w2,
            grad_out,
            intermediate=intermediate,
            gate_up_clamp=6.0,
        )
        dist.all_reduce(local_dw13, op=dist.ReduceOp.SUM)
        dist.all_reduce(local_dw2, op=dist.ReduceOp.SUM)
        ref_dw13 = local_dw13[rank * local_experts : (rank + 1) * local_experts]
        ref_dw2 = local_dw2[rank * local_experts : (rank + 1) * local_experts]

        assert x.grad is not None and topk_w.grad is not None
        assert w13.grad is not None and w2.grad is not None
        assert _cosine_similarity(out, ref_out) > 0.996, f"rank {rank} fwd cos low"
        assert _cosine_similarity(x.grad, ref_dx) > 0.995, f"rank {rank} dx cos low"
        assert _cosine_similarity(topk_w.grad, ref_dtw) > 0.996, f"rank {rank} dtw cos low"
        assert _cosine_similarity(w13.grad, ref_dw13) > 0.995, f"rank {rank} dw13 cos low"
        assert _cosine_similarity(w2.grad, ref_dw2) > 0.9965, f"rank {rank} dw2 cos low"
    finally:
        layer.destroy()


@pytest.mark.arch_sm120
def test_sm120_mxfp8_frozen_prequantized_input_and_router_grad() -> None:
    _require_sm120_w8a8_green_context()
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        pytest.skip("single-rank test")

    from flashinfer.moe_ep import (
        BootstrapConfig,
        FleetParams,
        MegaConfig,
        MoEEpLayer,
        MoEEpTensors,
        MoEWeightPack,
        Sm120_Mxfp8_Mxfp8_Bf16_Cutedsl_MegaMoeConfig,
    )
    from flashinfer.moe_ep.shims.sm120.split_mxfp8_cutedsl.weights import (
        _quantize_mxfp8_blocks,
    )

    g = torch.Generator(device="cuda").manual_seed(777)
    tokens, capacity, hidden, intermediate, experts, topk = 64, 128, 256, 320, 4, 2

    w13_bf16 = (
        torch.randn(
            experts, 2 * intermediate, hidden, dtype=torch.bfloat16, device="cuda", generator=g
        )
        * 0.15
    )
    w2_bf16 = (
        torch.randn(
            experts, hidden, intermediate, dtype=torch.bfloat16, device="cuda", generator=g
        )
        * 0.15
    )
    w13_q, w13_sf = _quantize_mxfp8_blocks(w13_bf16)
    w2_q, w2_sf = _quantize_mxfp8_blocks(w2_bf16)

    x = (
        torch.randn(tokens, hidden, dtype=torch.bfloat16, device="cuda", generator=g)
        * 0.5
    ).requires_grad_(True)
    scores = torch.randn(tokens, experts, dtype=torch.float32, device="cuda", generator=g)
    tw_raw, topk_ids = torch.topk(scores, topk, dim=-1)
    topk_ids = topk_ids.to(torch.int32)
    topk_w = torch.softmax(tw_raw, dim=-1).detach().requires_grad_(True)
    grad_out = torch.randn(tokens, hidden, dtype=torch.bfloat16, device="cuda", generator=g)

    layer = MoEEpLayer(
        bootstrap=BootstrapConfig(world_size=1, rank=0),
        fleet_params=FleetParams(
            num_experts=experts,
            max_tokens_per_rank=capacity,
            token_hidden_size=hidden,
        ),
        weights=MoEWeightPack(w13_q, w2_q, w13_sf, w2_sf),
        backend=MegaConfig(
            megakernel=Sm120_Mxfp8_Mxfp8_Bf16_Cutedsl_MegaMoeConfig(
                intermediate_size=intermediate,
                top_k=topk,
            )
        ),
    )
    try:
        assert layer._master_weights is None
        out = layer(MoEEpTensors(hidden_states=x, topk_ids=topk_ids, topk_weights=topk_w))
        out.backward(grad_out)
        ref_out, ref_dx, ref_dtw, _, _ = _reference_moe_fwd_bwd_local(
            x,
            topk_ids,
            topk_w,
            w13_bf16,
            w2_bf16,
            grad_out,
            intermediate=intermediate,
            gate_up_clamp=None,
        )
        assert x.grad is not None and _cosine_similarity(x.grad, ref_dx) > 0.992
        assert topk_w.grad is not None and _cosine_similarity(topk_w.grad, ref_dtw) > 0.995
    finally:
        layer.destroy()


@pytest.mark.arch_sm120
def test_sm120_mxfp8_saved_fc1_vs_recompute_and_eval_coexistence() -> None:
    """Verify forward-saved FC1 (recompute_activations=False) matches recompute and coexists with no_grad."""
    _require_sm120_w8a8_green_context()
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        pytest.skip("single-rank test")

    from flashinfer.moe_ep import (
        BootstrapConfig,
        FleetParams,
        MegaConfig,
        MoEEpLayer,
        MoEEpTensors,
        MoEWeightPack,
        Sm120_Mxfp8_Mxfp8_Bf16_Cutedsl_MegaMoeConfig,
    )

    g = torch.Generator(device="cuda").manual_seed(2026)
    tokens, capacity, hidden, intermediate, experts, topk = 149, 256, 512, 384, 8, 4

    w13_base = (
        torch.randn(
            experts, 2 * intermediate, hidden, dtype=torch.bfloat16, device="cuda", generator=g
        )
        * 0.1
    )
    w2_base = (
        torch.randn(
            experts, hidden, intermediate, dtype=torch.bfloat16, device="cuda", generator=g
        )
        * 0.1
    )
    x_base = torch.randn(tokens, hidden, dtype=torch.bfloat16, device="cuda", generator=g) * 0.6
    scores = torch.randn(tokens, experts, dtype=torch.float32, device="cuda", generator=g)
    tw_raw, topk_ids = torch.topk(scores, topk, dim=-1)
    topk_ids = topk_ids.to(torch.int32)
    tw_base = torch.softmax(tw_raw, dim=-1)
    grad_out = torch.randn(tokens, hidden, dtype=torch.bfloat16, device="cuda", generator=g)

    results = {}
    for recompute in (False, True):
        x = x_base.clone().detach().requires_grad_(True)
        tw = tw_base.clone().detach().requires_grad_(True)
        w13 = nn.Parameter(w13_base.clone())
        w2 = nn.Parameter(w2_base.clone())
        layer = MoEEpLayer(
            bootstrap=BootstrapConfig(world_size=1, rank=0),
            fleet_params=FleetParams(
                num_experts=experts,
                max_tokens_per_rank=capacity,
                token_hidden_size=hidden,
            ),
            weights=MoEWeightPack(w13=w13, w2=w2),
            backend=MegaConfig(
                megakernel=Sm120_Mxfp8_Mxfp8_Bf16_Cutedsl_MegaMoeConfig(
                    intermediate_size=intermediate,
                    top_k=topk,
                    gate_up_clamp=5.0,
                    trainable=True,
                    recompute_activations=recompute,
                )
            ),
        )
        try:
            # Verify no_grad inference and grad-enabled training coexist on the same layer
            with torch.no_grad():
                out_eval = layer(
                    MoEEpTensors(hidden_states=x, topk_ids=topk_ids, topk_weights=tw)
                ).clone()
            out_train = layer(
                MoEEpTensors(hidden_states=x, topk_ids=topk_ids, topk_weights=tw)
            )
            torch.testing.assert_close(out_train, out_eval, atol=0.0, rtol=0.0)
            out_train.backward(grad_out)
            results[recompute] = (
                out_train.detach(),
                x.grad.detach(),
                tw.grad.detach(),
                w13.grad.detach(),
                w2.grad.detach(),
            )
        finally:
            layer.destroy()

    out0, dx0, dtw0, dw13_0, dw2_0 = results[False]
    out1, dx1, dtw1, dw13_1, dw2_1 = results[True]
    torch.testing.assert_close(out0, out1, atol=0.0, rtol=0.0)
    assert _cosine_similarity(dx0, dx1) > 0.999
    assert _cosine_similarity(dtw0, dtw1) > 0.999
    assert _cosine_similarity(dw13_0, dw13_1) > 0.999
    assert _cosine_similarity(dw2_0, dw2_1) > 0.999
