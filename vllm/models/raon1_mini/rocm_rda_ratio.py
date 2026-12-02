# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in native RDA ratio; caller retains all post-convolution BF16 seams."""

import torch

_ANNOUNCED = False


@torch.library.custom_op("vllm::raon_rda_value_ratio", mutates_args=())
def _native_ratio(beta: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
    global _ANNOUNCED
    if not torch.version.hip or not beta.is_cuda:
        raise RuntimeError("Native RDA ratio requires ROCm")
    if (
        beta.shape != delta.shape
        or beta.device != delta.device
        or beta.ndim not in (2, 3)
        or (beta.ndim == 3 and beta.shape[0] != 1)
        or beta.stride(-1) != 1
        or delta.stride(-1) != 1
        or beta.dtype not in (torch.bfloat16, torch.float32)
        or delta.dtype not in (torch.bfloat16, torch.float32)
    ):
        raise ValueError("Native RDA ratio requires matching BF16/FP32 [1,T,H]")
    from .rocm_hip_rda import load

    result = torch.empty(beta.shape, device=beta.device, dtype=torch.float32)
    if result.numel():
        load("ratio").forward_ratio(beta, delta, result)
        if not _ANNOUNCED and not torch.cuda.is_current_stream_capturing():
            print(
                "RAON_ROCM_RDA_RATIO LAUNCHED backend=hip stable_logsigmoid=1 "
                "output=fp32 post_conv_value_seam=unchanged",
                flush=True,
            )
            _ANNOUNCED = True
    return result


@_native_ratio.register_fake
def _fake_ratio(beta: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
    return torch.empty(beta.shape, device=beta.device, dtype=torch.float32)


def forward(beta: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
    return _native_ratio(beta, delta)
