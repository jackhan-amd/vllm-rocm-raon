/* SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright contributors to the vLLM project
 * Standalone SiTU: 16-byte BF16 vectors, 256 threads. Native HIP, no PTX.
 */
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <cmath>
#include <cstdint>
#include <torch/extension.h>
#include <c10/core/DeviceGuard.h>
#include <c10/hip/HIPStream.h>

namespace {
using u32x4 = uint32_t __attribute__((ext_vector_type(4)));
using u16x8 = uint16_t __attribute__((ext_vector_type(8)));
using bf16 = __hip_bfloat16;

__global__ __launch_bounds__(256) void raon_situ_bf16_vec8(const bf16* input,
                                                           bf16* output, int d,
                                                           float beta,
                                                           float linear_beta,
                                                           int64_t total_vecs) {
  int64_t global_vec = int64_t(blockIdx.x) * 256 + threadIdx.x;
  if (global_vec >= total_vecs) return;
  int64_t row = global_vec / (d / 8);
  int vec = global_vec % (d / 8);
  const u32x4* gate = reinterpret_cast<const u32x4*>(input + row * 2 * d);
  const u32x4* up = reinterpret_cast<const u32x4*>(input + row * 2 * d + d);
  u32x4* out = reinterpret_cast<u32x4*>(output + row * d);
  float inv_beta = 1.f / beta;
  float inv_linear_beta = linear_beta > 0.f ? 1.f / linear_beta : 0.f;
  {
    u16x8 gates = __builtin_bit_cast(u16x8, gate[vec]);
    u16x8 values = __builtin_bit_cast(u16x8, up[vec]);
    u16x8 result;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const uint16_t gate_bits = gates[i];
      const uint16_t up_bits = values[i];
      float g = __bfloat162float(__builtin_bit_cast(bf16, gate_bits));
      float u = __bfloat162float(__builtin_bit_cast(bf16, up_bits));
      // Match the stock ROCm _C.situ_and_mul expression; do not import PTX
      // tanh.
      float activated =
          (0.5f * beta) * tanhf(g * inv_beta) * (1.f + tanhf(g * 0.5f));
      float clipped =
          linear_beta > 0.f ? linear_beta * tanhf(u * inv_linear_beta) : u;
      result[i] =
          __builtin_bit_cast(uint16_t, __float2bfloat16(activated * clipped));
    }
    out[vec] = __builtin_bit_cast(u32x4, result);
  }
}
}  // namespace

void forward(torch::Tensor input, torch::Tensor out, double beta,
             double linear_beta) {
  TORCH_CHECK(input.is_cuda() && out.device() == input.device() &&
                  input.is_contiguous() && out.is_contiguous(),
              "Contiguous tensors on one HIP device required");
  TORCH_CHECK(input.dim() >= 2 && input.scalar_type() == at::kBFloat16 &&
                  out.scalar_type() == at::kBFloat16,
              "BF16 token rows required");
  int d = input.size(-1) / 2;
  TORCH_CHECK(input.size(-1) == 2 * d && d > 0 && d % 8 == 0 &&
                  out.numel() * 2 == input.numel(),
              "SiTU dimension must be divisible by eight");
  TORCH_CHECK(std::isfinite(beta) && beta > 0 && std::isfinite(linear_beta),
              "Finite SiTU parameters and positive beta required");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(input.data_ptr()) % 16 == 0 &&
                  reinterpret_cast<uintptr_t>(out.data_ptr()) % 16 == 0,
              "16-byte aligned SiTU buffers required");
  int64_t rows = input.numel() / (2 * d);
  TORCH_CHECK(rows <= 65535,
              "Experimental vector SiTU supports at most 65535 rows");
  if (!rows) return;
  c10::DeviceGuard guard(input.device());
  auto stream = c10::cuda::getCurrentCUDAStream(input.get_device()).stream();
  int64_t total_vecs = rows * (d / 8);
  raon_situ_bf16_vec8<<<(total_vecs + 255) / 256, 256, 0, stream>>>(
      reinterpret_cast<bf16*>(input.data_ptr()),
      reinterpret_cast<bf16*>(out.data_ptr()), d, beta, linear_beta, total_vecs);
  TORCH_CHECK(hipGetLastError() == hipSuccess,
              "Native vector SiTU launch failed");
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("forward", &forward); }
