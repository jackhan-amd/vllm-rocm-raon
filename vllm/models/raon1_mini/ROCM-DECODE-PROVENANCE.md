# ROCm RDA decode provenance

## AITER-derived Triton kernel

`rocm_aiter_rda_kernel.py` derives `_valid_spec_prefix` and
`fused_conv_recurrent_norm_kernel` from AITER's
`aiter/ops/triton/_triton_kernels/gated_delta_net/decode/fused_conv_recurrent_norm.py`.
The original file SHA256 is
`fe15c27f37fb515a17592baeaca36504f92191f6638a934265be77a780c33b07`.

The derivative applies the independent RDA write gate after convolution/SiLU
and preserves BF16 convolution boundaries. Erase strength beta is unchanged:
replacing beta would also alter the erase term, and scaling V before the
nonlinear convolution/SiLU would alter the model equations.

## FlyDSL kernel

`rocm_flydsl_rda.py` derives its recurrence schedule and vector-copy helpers
from AITER's `aiter/ops/flydsl/kernels/gdn_decode_verify.py`, SHA256
`f93500381e5b9edaf297dd337c3dedbbc7551868c826d72f00153115a37d27e6`.
It uses the unchanged module's `_load_vec` and `_store_vec` helpers.

The derivative adds vector decay along K, FP32 V-major recurrent caches,
post-convolution BF16 write-gate scaling, accepted-count rollback, per-token
state slots and NULL/padding suppression. Convolution update and sigmoid-gated
RMSNorm run as separate FlyDSL kernels. The AITER package and FlyDSL compiler
are unchanged. The source files retain the upstream MIT license.

## MIT license

Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
