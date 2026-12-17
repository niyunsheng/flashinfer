"""FlashInfer MegaKernelBackend for SM120 MXFP8 x MXFP8 Split-MegaMoE."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch

from ......config import BootstrapConfig, FleetParams
from ......core.kernel.base import MegaKernelBackend
from ......core.kernel.registry import register_mega_kernel
from ......core.runtime import sm120_mxfp8_cutedsl_runtime_requirements
from ......core.validation.common import (
    MoEEpConfigError,
    validate_mega_arch_sm120,
    validate_mega_fleet_params,
)
from ......weights import MoEWeightPack, PrequantizedMoEWeights
from .config import Sm120_Mxfp8_Mxfp8_Bf16_Cutedsl_MegaMoeConfig
from .staging import validate_forward_inputs
from .weights import (
    preprocess_mega_weights,
    validate_transformed_mega_weights,
)

if TYPE_CHECKING:
    from ......tensors import EplbRouting, MoEEpTensors
    from flashinfer.moe_ep.shims.sm120.split_mxfp8_cutedsl import TransformedWeights


def _effective_clamp(
    config: Sm120_Mxfp8_Mxfp8_Bf16_Cutedsl_MegaMoeConfig,
) -> float | None:
    if config.gate_up_clamp is not None and config.activation_clamp is not None:
        if config.gate_up_clamp != config.activation_clamp:
            raise ValueError("gate_up_clamp and activation_clamp disagree")
    return (
        config.gate_up_clamp
        if config.gate_up_clamp is not None
        else config.activation_clamp
    )


@register_mega_kernel("sm120_mxfp8_mxfp8_bf16_cutedsl")
class Sm120Mxfp8CutedslMegaKernelBackend(MegaKernelBackend):
    supports_output_view = True

    def __init__(self, config: Sm120_Mxfp8_Mxfp8_Bf16_Cutedsl_MegaMoeConfig) -> None:
        super().__init__(config)
        self._kernel_config = config
        if config.intermediate_size <= 0 or config.top_k <= 0:
            raise ValueError("intermediate_size and top_k must be positive")
        if config.top_k > 32:
            raise ValueError("SM120 MXFP8 dispatch requires top_k <= 32")
        if config.kind != "mxfp8_e4m3":
            raise ValueError(
                f"sm120_mxfp8_mxfp8_bf16_cutedsl supports only kind='mxfp8_e4m3', got {config.kind!r}"
            )
        if not config.fast_math:
            raise NotImplementedError("fast_math=False is not supported")
        if config.enable_in_kernel_fc2_reduce:
            raise NotImplementedError(
                "enable_in_kernel_fc2_reduce is not supported by the SM120 W8A8 split kernel"
            )
        if config.knobs is not None and not isinstance(config.knobs, dict):
            raise ValueError(
                f"sm120_mxfp8_mxfp8_bf16_cutedsl knobs must be None or dict; got {config.knobs!r}"
            )
        from flashinfer.moe_ep.shims.sm120.split_mxfp8_cutedsl import (
            kernel_intermediate_size,
        )

        self._kernel_intermediate = kernel_intermediate_size(config.intermediate_size)

    @classmethod
    def kernel_name(cls) -> str:
        return "sm120_mxfp8_mxfp8_bf16_cutedsl"

    def runtime_requirements(self, bootstrap: BootstrapConfig) -> frozenset[str]:
        return sm120_mxfp8_cutedsl_runtime_requirements(bootstrap)

    def validate_init(
        self, bootstrap: BootstrapConfig, fleet_params: FleetParams
    ) -> None:
        validate_mega_arch_sm120()
        validate_mega_fleet_params(
            fleet_params,
            bootstrap.world_size,
            intermediate_size=self._kernel_config.intermediate_size,
            top_k=self._kernel_config.top_k,
            alignment=32,
        )

    def retains_master_weights(self, weights: MoEWeightPack) -> bool:
        if isinstance(weights, PrequantizedMoEWeights):
            if self._kernel_config.trainable:
                raise MoEEpConfigError(
                    "Sm120_Mxfp8_Mxfp8_Bf16_Cutedsl_MegaMoeConfig(trainable=True) "
                    "requires unquantized BF16/FP16/FP32 weights, got PrequantizedMoEWeights"
                )
            return False
        masters = (weights.w13, weights.w2)
        # An nn.Parameter created in inference_mode can report requires_grad
        # even though it has no version counter and cannot be saved for backward.
        retain = self._kernel_config.trainable or any(
            (isinstance(w, torch.nn.Parameter) or w.requires_grad)
            and not w.is_inference()
            for w in masters
        )
        if retain and any(w.is_inference() for w in masters):
            raise MoEEpConfigError(
                "SM120 MXFP8 training requires master weights created outside "
                "torch.inference_mode()"
            )
        return retain

    def preprocess_weights(
        self, weights: MoEWeightPack, fleet_params: FleetParams
    ) -> "TransformedWeights":
        return preprocess_mega_weights(
            weights,
            hidden_size=fleet_params.token_hidden_size,
            intermediate_size=self._kernel_config.intermediate_size,
            kernel_intermediate_size=self._kernel_intermediate,
            kind=self._kernel_config.kind,
        )

    def refresh_transformed_weights_inplace(
        self,
        weights: MoEWeightPack,
        transformed_weights: "TransformedWeights",
        fleet_params: FleetParams,
    ) -> "TransformedWeights":
        from flashinfer.moe_ep.shims.sm120.split_mxfp8_cutedsl import (
            quantize_bf16_weights_into,
        )

        return quantize_bf16_weights_into(
            weights.w13,
            weights.w2,
            transformed_weights,
            hidden=fleet_params.token_hidden_size,
            intermediate=self._kernel_config.intermediate_size,
            kernel_intermediate=self._kernel_intermediate,
        )

    def validate_transformed_weights(
        self,
        transformed_weights: "TransformedWeights",
        bootstrap: BootstrapConfig,
        fleet_params: FleetParams,
    ) -> None:
        if self._kernel_config.trainable:
            raise MoEEpConfigError(
                "SM120 MXFP8 trainable=True requires unquantized master weights. "
                "Omit MegaConfig.transformed_weights and enable preprocess_weights."
            )
        validate_transformed_mega_weights(
            transformed_weights,
            hidden_size=fleet_params.token_hidden_size,
            intermediate_size=self._kernel_config.intermediate_size,
            local_experts=fleet_params.num_experts // bootstrap.world_size,
        )

    def _allocate_workspace(self, fleet_params: FleetParams) -> Any:
        from flashinfer.moe_ep.shims.sm120.split_mxfp8_cutedsl import (
            MegaMoESm120W8A8Config,
            allocate_workspace,
        )

        config = self._kernel_config
        return allocate_workspace(
            MegaMoESm120W8A8Config(
                rank=self.ep_rank,
                world_size=self.ep_world_size,
                max_tokens_per_rank=fleet_params.max_tokens_per_rank,
                num_topk=config.top_k,
                num_total_experts=fleet_params.num_experts,
                hidden=fleet_params.token_hidden_size,
                intermediate=self._kernel_intermediate,
                gate_up_clamp=_effective_clamp(config),
                data_parallel_size=config.data_parallel_size,
                tensor_parallel_size=config.tensor_parallel_size,
                knobs=config.knobs,
            ),
            control_group=self._ep_comm_group,
        )

    def validate_forward(
        self,
        tensors: "MoEEpTensors",
        fleet_params: FleetParams,
        *,
        quantize_input: bool,
    ) -> None:
        if tensors.topk_ids.ndim != 2 or tensors.topk_weights.ndim != 2:
            raise MoEEpConfigError(
                "topk_ids and topk_weights must be 2D [tokens, top_k]"
            )
        validate_forward_inputs(
            tensors.hidden_states,
            tensors.topk_ids,
            tensors.topk_weights,
            fleet_params,
            top_k=self._kernel_config.top_k,
            quantize_input=quantize_input,
            scales=tensors.scales,
            kind=self._kernel_config.kind,
        )

    def set_compile_tokens_per_rank(
        self,
        workspace: Any,
        compile_tokens_per_rank: int | None,
    ) -> None:
        from flashinfer.moe_ep.shims.sm120.split_mxfp8_cutedsl import (
            set_compile_tokens_per_rank,
        )

        set_compile_tokens_per_rank(workspace, compile_tokens_per_rank)

    def stage_inputs(
        self,
        tensors: "MoEEpTensors",
        workspace: Any,
        *,
        quantize_input: bool,
    ) -> None:
        from flashinfer.moe_ep.shims.sm120.split_mxfp8_cutedsl import stage_inputs

        compile_bucket = workspace._compile_bucket
        stage_inputs(
            tensors.hidden_states,
            tensors.topk_weights,
            tensors.topk_ids,
            workspace.x[:compile_bucket],
            workspace.x_scale[:compile_bucket],
            workspace.topk_ids[:compile_bucket],
            workspace.topk_weights[:compile_bucket],
            quantize_input=quantize_input,
            scales=tensors.scales,
        )
        workspace._staged_tokens = tensors.hidden_states.shape[0]

    def workspace_output(self, workspace: Any) -> torch.Tensor:
        return workspace.output

    def compute(
        self,
        workspace: Any,
        transformed_weights: "TransformedWeights",
        *,
        output: torch.Tensor | None,
    ) -> torch.Tensor:
        from flashinfer.moe_ep.shims.sm120.split_mxfp8_cutedsl import (
            run_split_mega_moe,
        )

        direct_output = output if output is workspace.output else None
        full_output = run_split_mega_moe(
            workspace,
            transformed_weights,
            output=direct_output,
        )
        live = full_output[: workspace._staged_tokens]
        if output is not None and direct_output is None:
            output.copy_(live)
            return output
        return live

    def compute_with_saved_fc1(
        self,
        workspace: Any,
        transformed_weights: "TransformedWeights",
        expert_counts: list[int],
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        int,
    ]:
        from flashinfer.moe_ep.shims.sm120.split_mxfp8_cutedsl import (
            run_split_mega_moe_with_saved_fc1,
        )

        (
            full_output,
            gate_up_packed_view,
            pool_topk_w_view,
            pool_src_meta_view,
            expert_counts_view,
            pad_block,
        ) = run_split_mega_moe_with_saved_fc1(
            workspace,
            transformed_weights,
            expert_counts=expert_counts,
            output=None,
        )
        return (
            full_output[: workspace._staged_tokens],
            gate_up_packed_view,
            pool_topk_w_view,
            pool_src_meta_view,
            expert_counts_view,
            pad_block,
        )

    def should_run_autograd(
        self,
        t: "MoEEpTensors",
        master_weights: MoEWeightPack | None,
        *,
        quantize_input: bool,
        return_workspace_view: bool,
        direct_output: bool,
        eplb_routing: "EplbRouting | None",
    ) -> bool:
        if not torch.is_grad_enabled():
            return False
        any_grad = (
            t.hidden_states.requires_grad
            or t.topk_weights.requires_grad
            or (
                master_weights is not None
                and (
                    master_weights.w13.requires_grad or master_weights.w2.requires_grad
                )
            )
        )
        # Explicit EP training must include ranks with no local gradients in
        # the collective gradient-mask check before launching the forward.
        if not any_grad and not (
            self._kernel_config.trainable and self.ep_world_size > 1
        ):
            return False
        if torch.cuda.is_current_stream_capturing():
            raise MoEEpConfigError(
                "SM120 MXFP8 autograd forward cannot run inside raw CUDA stream capture"
            )
        if (
            not quantize_input
            or return_workspace_view
            or direct_output
            or eplb_routing is not None
            or t.output is not None
        ):
            raise MoEEpConfigError(
                "SM120 MXFP8 autograd forward requires quantize_input=True, "
                "return_workspace_view=False, direct_output=False, eplb_routing=None, "
                "and MoEEpTensors.output=None"
            )
        return True

    def forward_autograd(
        self,
        t: "MoEEpTensors",
        workspace: Any,
        transformed_weights: "TransformedWeights",
        master_weights: MoEWeightPack | None,
        fleet_params: FleetParams,
    ) -> torch.Tensor:
        from flashinfer.moe_ep.shims.sm120.split_mxfp8_cutedsl import (
            Sm120Mxfp8MegaMoEAutogradFn,
            dequantize_transformed_weights_to_bf16,
        )

        if master_weights is not None:
            w13 = master_weights.w13
            w2 = master_weights.w2
        else:
            w13, w2 = dequantize_transformed_weights_to_bf16(
                transformed_weights,
                hidden=fleet_params.token_hidden_size,
                intermediate=self._kernel_config.intermediate_size,
                kernel_intermediate=self._kernel_intermediate,
            )

        return Sm120Mxfp8MegaMoEAutogradFn.apply(
            t.hidden_states,
            t.topk_weights,
            w13,
            w2,
            t.topk_ids,
            self,
            workspace,
            transformed_weights,
            t,
            self.ep_world_size,
            self._ep_comm_group,
            fleet_params.token_hidden_size,
            self._kernel_config.intermediate_size,
            _effective_clamp(self._kernel_config),
            fleet_params.max_tokens_per_rank,
            bool(self._kernel_config.recompute_activations),
        )

    def _workspace_pool_key(self, fleet_params: FleetParams) -> Any:
        from ......core.kernel.workspace_pool import knobs_pool_key

        config = self._kernel_config
        return (
            "sm120_mxfp8_mxfp8_bf16_cutedsl",
            torch.cuda.current_device(),
            self.ep_rank,
            self.ep_world_size,
            id(self._ep_comm_group),
            fleet_params.num_experts,
            fleet_params.max_tokens_per_rank,
            config.top_k,
            fleet_params.token_hidden_size,
            self._kernel_intermediate,
            _effective_clamp(config),
            config.data_parallel_size,
            config.tensor_parallel_size,
            knobs_pool_key(config.knobs),
        )


__all__ = ["Sm120Mxfp8CutedslMegaKernelBackend"]
