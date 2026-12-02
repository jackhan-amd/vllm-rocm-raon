/* SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright contributors to the vLLM project
 * Stable RDA post-convolution value ratio, without erase/write cancellation.
 */
#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>
#include <c10/core/DeviceGuard.h>
#include <c10/hip/HIPStream.h>
#include <torch/extension.h>

namespace {
using bf16_t = __hip_bfloat16;
__device__ __forceinline__ float value(float x) { return x; }
__device__ __forceinline__ float value(bf16_t x) { return __bfloat162float(x); }

__device__ __forceinline__ float stable_logsigmoid(float x) {
  return fminf(x, 0.f) - log1pf(expf(-fabsf(x)));
}

template <typename Beta, typename Delta>
__global__ void rda_value_ratio_kernel(const Beta* beta, const Delta* delta,
                                       float* output, int64_t count,
                                       int64_t heads, int64_t beta_stride,
                                       int64_t delta_stride) {
  const int64_t index = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= count) return;
  const int64_t row = index / heads, head = index % heads;
  const float b = value(beta[row * beta_stride + head]);
  const float sum = b + value(delta[row * delta_stride + head]);
  output[index] = expf(stable_logsigmoid(sum) - stable_logsigmoid(b));
}
}  // namespace

void forward_ratio(torch::Tensor beta, torch::Tensor delta,
                   torch::Tensor output) {
  TORCH_CHECK(beta.is_cuda() && delta.device() == beta.device() &&
                  output.device() == beta.device(),
              "One HIP device required");
  TORCH_CHECK((beta.dim() == 2 || (beta.dim() == 3 && beta.size(0) == 1)) &&
                  beta.sizes() == delta.sizes() &&
                  beta.sizes() == output.sizes(),
              "RDA ratio requires matching [T,H] or [1,T,H] inputs");
  TORCH_CHECK(beta.stride(-1) == 1 && delta.stride(-1) == 1 &&
                  beta.stride(-2) >= 0 && delta.stride(-2) >= 0 &&
                  output.is_contiguous() && output.scalar_type() == at::kFloat,
              "Invalid RDA ratio layout/output dtype");
  for (auto t : {beta, delta})
    TORCH_CHECK(
        t.scalar_type() == at::kFloat || t.scalar_type() == at::kBFloat16,
        "RDA ratio inputs must be FP32 or BF16");
  if (beta.numel() == 0) return;
  const int64_t count = beta.numel(), heads = beta.size(-1);
  c10::DeviceGuard guard(beta.device());
  auto stream = c10::cuda::getCurrentCUDAStream(beta.get_device()).stream();
  const int64_t blocks = (count + 255) / 256;
  TORCH_CHECK(blocks <= 2147483647, "RDA ratio input too large");
#define RUN(B, D)                                                             \
  rda_value_ratio_kernel<B, D><<<blocks, 256, 0, stream>>>(                   \
      reinterpret_cast<const B*>(beta.data_ptr()),                            \
      reinterpret_cast<const D*>(delta.data_ptr()), output.data_ptr<float>(), \
      count, heads, beta.stride(-2), delta.stride(-2))
  if (beta.scalar_type() == at::kFloat) {
    if (delta.scalar_type() == at::kFloat) {
      RUN(float, float);
    } else {
      RUN(float, bf16_t);
    }
  } else {
    if (delta.scalar_type() == at::kFloat) {
      RUN(bf16_t, float);
    } else {
      RUN(bf16_t, bf16_t);
    }
  }
#undef RUN
  TORCH_CHECK(hipGetLastError() == hipSuccess,
              "Native RDA ratio launch failed");
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("forward_ratio", &forward_ratio);
}
