"""Benchmark one SM120 MXFP8 EP layer per microbatch.

    torchrun --standalone --nproc-per-node=8 benchmarks/bench_sm120_mxfp8_training.py
    torchrun --standalone --nproc-per-node=8 benchmarks/bench_sm120_mxfp8_training.py \
        --preset medium --mode saved --layers 2 --refresh-weights

Each JSON line reports CUDA-event times including EP communication, with a
barrier before each timed phase. For each iteration take the slowest rank,
then take the median across iterations. Total uses each rank's forward plus
backward before reducing. Router computation, gradient clearing, barriers,
optimizer updates and warmup are excluded. Inputs and routing are fixed.
By default the same weights are reused. --refresh-weights invalidates the
quantization caches before every call without changing the numerical values.
--layers 2 alternates two independently initialized layers, one per iteration.

Peak MiB is the maximum PyTorch allocation during measurement, including
persistent caches. External allocations such as NCCL windows may be absent.
Use a separate launch per preset and mode to isolate retained memory.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics

import torch
import torch.distributed as dist
from torch import nn

# Hidden width, intermediate width, total experts, top-k.
PRESETS = {
    "medium": (2048, 4096, 64, 4),
    "small": (1024, 2048, 32, 2),
    "pad-width": (1024, 2112, 32, 2),
}


def _parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--preset", choices=["all", *PRESETS], default="all")
    parser.add_argument(
        "--mode", choices=["saved", "recompute", "both"], default="both"
    )
    parser.add_argument("--tokens", type=int, default=2048, help="Tokens per EP rank")
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--iters", type=int, default=25)
    parser.add_argument("--layers", type=int, choices=[1, 2], default=1)
    parser.add_argument("--refresh-weights", action="store_true")
    args = parser.parse_args()
    if args.tokens < 1 or args.warmup < args.layers or args.iters < args.layers:
        parser.error(
            "Require positive tokens and at least one warmup and timed call per layer"
        )
    return args


def _sync():
    torch.cuda.synchronize()
    dist.barrier()
    torch.cuda.synchronize()


def _measure(args, preset, mode):
    from flashinfer.moe_ep import (
        BootstrapConfig,
        FleetParams,
        MegaConfig,
        MoEEpLayer,
        MoEEpTensors,
        MoEWeightPack,
        Sm120_Mxfp8_Mxfp8_Bf16_Cutedsl_MegaMoeConfig,
    )

    rank, world = dist.get_rank(), dist.get_world_size()
    hidden, intermediate, experts, topk = PRESETS[preset]
    if experts % world:
        raise ValueError(
            f"{experts} experts must divide evenly across {world} EP ranks"
        )
    local = experts // world
    gw = torch.Generator(device="cuda").manual_seed(100 + rank)
    gx = torch.Generator(device="cuda").manual_seed(200 + rank)

    def weight(rows, cols):
        return nn.Parameter(
            torch.randn(
                local, rows, cols, device="cuda", dtype=torch.bfloat16, generator=gw
            )
            * 0.02
        )

    def activation():
        return (
            torch.randn(
                args.tokens, hidden, device="cuda", dtype=torch.bfloat16, generator=gx
            )
            * 0.5
        )

    x = activation().requires_grad_()
    affinity = torch.randn(
        args.tokens, experts, device="cuda", dtype=torch.float32, generator=gx
    ).sigmoid()
    selected, ids = affinity.topk(topk, dim=-1, sorted=False)
    scores = (
        selected / selected.sum(-1, keepdim=True).clamp_min(1e-12)
    ).requires_grad_()
    inputs = MoEEpTensors(hidden_states=x, topk_ids=ids.int(), topk_weights=scores)
    dy = activation()
    del affinity, selected, ids

    layers = []
    try:
        for _ in range(args.layers):
            layer = MoEEpLayer(
                bootstrap=BootstrapConfig(
                    world_size=world, rank=rank, auto_bootstrap=False
                ),
                fleet_params=FleetParams(
                    num_experts=experts,
                    max_tokens_per_rank=args.tokens,
                    token_hidden_size=hidden,
                ),
                weights=MoEWeightPack(
                    weight(2 * intermediate, hidden), weight(hidden, intermediate)
                ),
                backend=MegaConfig(
                    megakernel=Sm120_Mxfp8_Mxfp8_Bf16_Cutedsl_MegaMoeConfig(
                        intermediate_size=intermediate,
                        top_k=topk,
                        trainable=True,
                        recompute_activations=mode == "recompute",
                    )
                ),
            )
            layers.append(layer)

        f0, f1, b0, b1 = (torch.cuda.Event(enable_timing=True) for _ in range(4))
        samples = []
        for step in range(args.warmup + args.iters):
            layer = layers[step % args.layers]
            x.grad = scores.grad = None
            layer.zero_grad(set_to_none=True)
            if args.refresh_weights:
                layer.mark_weights_dirty()
            _sync()
            if step == args.warmup:
                torch.cuda.reset_peak_memory_stats()

            f0.record()
            out = layer(inputs)
            f1.record()
            f1.synchronize()
            _sync()
            b0.record()
            out.backward(dy)
            b1.record()
            b1.synchronize()
            del out
            if step >= args.warmup:
                f, b = f0.elapsed_time(f1), b0.elapsed_time(b1)
                samples.append((f, b, f + b))

        peak = torch.tensor(
            [torch.cuda.max_memory_allocated()], device="cuda", dtype=torch.int64
        )
        peaks = torch.empty(world, device="cuda", dtype=torch.int64)
        dist.all_gather_into_tensor(peaks, peak)
        times = torch.tensor(samples, device="cuda", dtype=torch.float64)
        dist.all_reduce(times, op=dist.ReduceOp.MAX)
        medians = [statistics.median(column) for column in times.T.tolist()]
        peak_mib = [round(v / 2**20, 1) for v in peaks.tolist()]
        return {
            **vars(args),
            "preset": preset,
            "mode": mode,
            "ep": world,
            "gpu": torch.cuda.get_device_name(),
            "torch": torch.__version__,
            "hidden": hidden,
            "intermediate": intermediate,
            "experts": experts,
            "top_k": topk,
            "fwd_ms": medians[0],
            "bwd_ms": medians[1],
            "total_ms": medians[2],
            "peak_allocated_mib_by_rank": peak_mib,
            "max_peak_allocated_mib": max(peak_mib),
        }
    finally:
        torch.cuda.synchronize()
        for layer in reversed(layers):
            layer.destroy()


def main():
    args = _parse_args()
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group(backend="nccl", device_id=device)
    try:
        presets = PRESETS if args.preset == "all" else [args.preset]
        modes = ["saved", "recompute"] if args.mode == "both" else [args.mode]
        for preset in presets:
            for mode in modes:
                result = _measure(args, preset, mode)
                if dist.get_rank() == 0:
                    print(json.dumps(result), flush=True)
                torch.cuda.empty_cache()
                _sync()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
