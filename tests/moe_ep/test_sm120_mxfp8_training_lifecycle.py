"""CPU regression tests for SM120 master weights and autograd dispatch."""

from unittest import mock

import pytest
import torch
from torch import nn

from flashinfer.moe_ep.backends.mega.kernel.sm120.mxfp8_mxfp8_bf16_cutedsl import (
    Sm120_Mxfp8_Mxfp8_Bf16_Cutedsl_MegaMoeConfig,
    Sm120Mxfp8CutedslMegaKernelBackend,
)
from flashinfer.moe_ep.config import BootstrapConfig, FleetParams
from flashinfer.moe_ep.core.kernel.base import MegaKernelBackend
from flashinfer.moe_ep.core.validation.common import MoEEpConfigError
from flashinfer.moe_ep.modes.config import MegaConfig
from flashinfer.moe_ep.modes.mega_layer import MoEEpMegaLayer
from flashinfer.moe_ep.tensors import MoEEpTensors
from flashinfer.moe_ep.weights import MoEWeightPack


class _HostBackend(Sm120Mxfp8CutedslMegaKernelBackend):
    """Exercise the real dispatch decisions without importing the CUDA shim."""

    def __init__(self, config):
        MegaKernelBackend.__init__(self, config)
        self._kernel_config = config
        self.paths = []

    def preprocess_weights(self, weights, fleet_params):
        return weights.w13.detach().clone(), weights.w2.detach().clone()

    def refresh_transformed_weights_inplace(
        self, weights, transformed_weights, fleet_params
    ):
        transformed_weights[0].copy_(weights.w13.detach())
        transformed_weights[1].copy_(weights.w2.detach())
        return transformed_weights

    def forward_autograd(
        self, t, workspace, transformed_weights, master_weights, fleet_params
    ):
        self.paths.append("train")
        return master_weights.w13.sum() + master_weights.w2.sum()

    def compute(self, workspace, transformed_weights, *, output):
        self.paths.append("view" if output is None else "copy")
        return workspace


@pytest.fixture
def make_layer(monkeypatch, dist_not_initialized):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    layers = []

    def create(*, requires_grad=True, trainable=False, transformed_weights=None):
        config = Sm120_Mxfp8_Mxfp8_Bf16_Cutedsl_MegaMoeConfig(
            intermediate_size=32, top_k=1, trainable=trainable
        )
        backend = _HostBackend(config)
        backend.set_compile_tokens_per_rank = mock.Mock()
        backend.stage_inputs = mock.Mock()
        backend.destroy = mock.Mock()
        weights = MoEWeightPack(
            nn.Parameter(torch.ones(1, 64, 32), requires_grad=requires_grad),
            nn.Parameter(torch.ones(1, 32, 32), requires_grad=requires_grad),
        )
        with mock.patch(
            "flashinfer.moe_ep.modes.mega_layer.create_mega_kernel",
            return_value=backend,
        ):
            layer = MoEEpMegaLayer(
                BootstrapConfig(world_size=1, rank=0, auto_bootstrap=False),
                FleetParams(num_experts=1, max_tokens_per_rank=1, token_hidden_size=32),
                weights,
                MegaConfig(megakernel=config, transformed_weights=transformed_weights),
            )
        layer._workspace = torch.empty(1, 32, dtype=torch.bfloat16)
        layers.append(layer)
        return layer

    yield create
    for layer in layers:
        layer.destroy()


def _inputs():
    return MoEEpTensors(
        hidden_states=torch.ones(1, 32, dtype=torch.bfloat16),
        topk_ids=torch.zeros(1, 1, dtype=torch.int64),
        topk_weights=torch.ones(1, 1),
    )


def test_replaced_parameters_drive_quantization_and_autograd(make_layer):
    layer = make_layer()
    old = tuple(layer.parameters())
    prepared = layer.get_transformed_weights()
    state = {k: torch.full_like(v, 5) for k, v in layer.state_dict().items()}
    layer.load_state_dict(state, assign=True)
    layer(_inputs()).backward()
    for name, cached in zip(("w13", "w2"), prepared, strict=True):
        torch.testing.assert_close(cached, state[name])
        assert getattr(layer, name).grad is not None
    assert all(p.grad is None for p in old)


def test_external_writes_invalidate_forward_and_backward_versions(make_layer):
    layer = make_layer()
    prepared = layer.get_transformed_weights()
    versions = [p._version for p in layer.parameters()]
    for p in layer.parameters():
        p.data.zero_()  # Simulate a raw pointer write without an automatic version bump.
    layer.mark_weights_dirty()
    assert all(
        p._version > v for p, v in zip(layer.parameters(), versions, strict=True)
    )
    assert layer.get_transformed_weights() is prepared
    assert all(torch.count_nonzero(t) == 0 for t in prepared)


def test_frozen_parameters_can_be_unfrozen_but_inference_tensors_are_released(
    make_layer,
):
    layer = make_layer(requires_grad=False)
    assert set(layer.state_dict()) == {"w13", "w2"}
    layer.requires_grad_(True)
    layer(_inputs()).backward()
    assert all(p.grad is not None for p in layer.parameters())
    assert make_layer(requires_grad=False, trainable=True)._master_weights is not None
    with torch.inference_mode():
        assert make_layer(requires_grad=False)._master_weights is None
        assert make_layer()._master_weights is None
        with pytest.raises(MoEEpConfigError, match="inference_mode"):
            make_layer(trainable=True)


def test_warmup_matches_training_and_inference_paths(make_layer):
    layer = make_layer()
    layer.warmup(_inputs())
    assert layer._kernel.paths == ["train"]
    with torch.no_grad():
        layer.warmup(_inputs())
    assert layer._kernel.paths == ["train", "view"]


def test_explicit_training_rejects_kernel_ready_weights(make_layer):
    with pytest.raises(MoEEpConfigError, match="transformed_weights"):
        make_layer(trainable=True, transformed_weights=object())


def test_ep_training_includes_rank_without_local_gradients(make_layer):
    layer = make_layer(requires_grad=False, trainable=True)
    layer._kernel._ep_world_size = 2
    layer.warmup(_inputs())
    with torch.no_grad():
        layer.warmup(_inputs())
    assert layer._kernel.paths == ["train", "view"]


def test_weight_refresh_only_after_version_change(make_layer):
    layer = make_layer()
    kernel = layer._kernel
    with mock.patch.object(
        kernel,
        "refresh_transformed_weights_inplace",
        wraps=kernel.refresh_transformed_weights_inplace,
    ) as refresh:
        layer(_inputs()).backward()
        layer(_inputs()).backward()
        refresh.assert_not_called()
        with torch.no_grad():
            layer.w2.add_(1)
        layer(_inputs()).backward()
        layer(_inputs()).backward()
        refresh.assert_called_once()
        torch.testing.assert_close(layer.get_transformed_weights()[1], layer.w2)


def test_topk_must_fit_a_dispatch_warp():
    config = Sm120_Mxfp8_Mxfp8_Bf16_Cutedsl_MegaMoeConfig(
        intermediate_size=512, top_k=33
    )
    with pytest.raises(ValueError, match="top_k <= 32"):
        Sm120Mxfp8CutedslMegaKernelBackend(config)
