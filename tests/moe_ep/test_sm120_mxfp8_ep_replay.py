"""Exercise the shared SM120 MXFP8 EP barriers across saved-FC1 and no-grad graphs."""

import os

import pytest
import torch
import torch.distributed as dist

from .test_moe_ep_sm120_mxfp8_cutedsl_mega_multirank import (
    _make_layer,
    _make_problem,
    _require_sm120_w8a8_green_context,
)


@pytest.mark.gpu_resources(count=8, launcher="torchrun", ranks=8)
@pytest.mark.arch_sm120
def test_sm120_mxfp8_ep_train_and_no_grad_replay_under_skew() -> None:
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world != 8:
        pytest.skip("requires eight ranks")
    _require_sm120_w8a8_green_context()
    rank = int(os.environ["RANK"])
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    if torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("requires SM120")

    shape = dict(tokens=128, capacity=256, experts=32, hidden=512, intermediate=512)
    problem = _make_problem(rank, world, **shape)
    problem["weights"].w13.requires_grad_(True)
    problem["weights"].w2.requires_grad_(True)
    train = problem["inputs"]
    train.hidden_states.requires_grad_(True)
    # Change both the activations and the routes between consecutive launches.
    evaluation = _make_problem(rank, world, seed_offset=47, **shape)["inputs"]
    layer = _make_layer(rank, world, problem)
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.no_grad():
            ref_train = layer(train)
            ref_eval = layer(evaluation)
            torch.cuda.synchronize()
            dist.barrier()
            with torch.cuda.graph(graph):
                captured = layer(evaluation)

        # Observe the dispatch generation even when the timing race happens
        # not to change any output. Both plans must advance this same word.
        workspace = layer._workspace
        execution = workspace._executions[(workspace._compile_bucket, 0)]
        offset = execution.bundle.k1._shared_offsets["nvlink_barrier_counter"]
        generation = execution.shared_workspace[offset : offset + 4].view(torch.int32)
        generations = [generation.clone()]
        outputs = []
        for step in range(3):
            if rank == step:
                torch.cuda._sleep(20_000_000)
            out = layer(train)
            generations.append(generation.clone())
            if rank == step + world // 2:
                torch.cuda._sleep(20_000_000)
            with torch.no_grad():
                graph.replay()
                outputs.append((out.detach(), captured.clone()))
                generations.append(generation.clone())

        # Backward consumes the training state after a no-grad replay.
        out.sum().backward()
        torch.cuda.synchronize()
        dist.barrier()
        assert torch.all(torch.diff(torch.cat(generations)) > 0)
        assert train.hidden_states.grad is not None
        assert torch.isfinite(train.hidden_states.grad).all()
        for got_train, got_eval in outputs:
            torch.testing.assert_close(got_train, ref_train, atol=0, rtol=0)
            torch.testing.assert_close(got_eval, ref_eval, atol=0, rtol=0)

        # A single malformed sender must fail coherently on every peer.
        original = train.topk_ids.clone()
        for invalid in (shape["experts"], int(original[0, 1])):
            if rank == 0:
                train.topk_ids[0, 0] = invalid
            with pytest.raises(ValueError, match="distinct valid expert IDs"):
                layer(train)
            train.topk_ids.copy_(original)

        # Freezing only rank 0's W13 would skip its X exchange while peers
        # still need X. Every rank must reject the mismatch before that A2A.
        if rank == 0:
            problem["weights"].w13.requires_grad_(False)
        with pytest.raises(
            ValueError, match="identical gradient requests across EP ranks"
        ):
            layer(train).sum().backward()
        dist.barrier()
    finally:
        torch.cuda.synchronize()
        graph.reset()
        layer.destroy()


@pytest.mark.gpu_resources(count=8, launcher="torchrun", ranks=8)
@pytest.mark.arch_sm120
def test_sm120_mxfp8_ep_alternating_span_and_paced_buckets():
    """The paced AUX counter must not count calls made in a different bucket."""
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world != 8:
        pytest.skip("requires eight ranks")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    _require_sm120_w8a8_green_context()
    rank = int(os.environ["RANK"])
    shape = dict(capacity=512, experts=64, hidden=2048, intermediate=1024)
    large = _make_problem(rank, world, tokens=512, **shape)
    small = _make_problem(rank, world, tokens=64, seed_offset=13, **shape)
    layer = _make_layer(rank, world, large)
    try:
        outputs = []
        for problem in (small, large, small, large):
            t = problem["inputs"]
            layer.stage_inputs(t, compile_tokens_per_rank=t.num_tokens)
            outputs.append(layer.compute_staged(output=None)[: t.num_tokens].clone())
        torch.cuda.synchronize()
        dist.barrier()
        for first, replay in zip(outputs[:2], outputs[2:], strict=True):
            torch.testing.assert_close(first, replay, atol=0, rtol=0)
    finally:
        layer.destroy()
