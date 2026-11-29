# Raon preview optimization session — 2026-11-29

이번 세션에서는 캐시 정책 8개 공통 프로필의 240조건을 모두 측정했다. 기존 preview 대비 최상위 완주 후보의 기하평균은 SD on +5.27%, off +2.04%다. 변경 없는 대조군도 SD on +2.15% 이동했으므로 이 전체를 커널의 순수 이득으로 해석하면 안 된다. B300 대비 90% 기준은 30조건 중 19조건을 만족하며, 전체 목표는 아직 달성하지 못했다. 고정 baseline과 기본 옵션은 바꾸지 않았다.

DFlash2 가중치가 오래돼서 생긴 문제는 아니었다. 공식 AL은 C1의 요청별 평균이고, 실제 처리량을 설명하는 round 가중 AL과 다르다. MT-Bench의 느린 원인을 AL 하나로 확정할 수 없으며, target 8토큰 검증 비용과 RDA의 FP32 상태 쓰기 비용이 다음 분석 대상이다. 이번 후보로 MMLU-Pro를 새로 평가하지는 않았다.

Single common experimental profile: native MXFP8 MoE stage1 b_nt=2. The historical profile ID is moe_nt: it requested b_nt=2 for both stages, but source audit proves stage2 discards this parameter. Do not attribute a stage2 optimization.

Pinned RC1 baseline remains unchanged. Each valid performance condition was measured once after separate warmup. Probabilistic generation changes output lengths and AL; no confidence interval or full-model accuracy evaluation for this candidate. Unchanged reused-server control also moved relative to the earlier reference.

Output tok/s, one MI355X per independent TP1/DP1 replica. Public B300 source: <https://huggingface.co/KRAFTON/Raon-1-mini-preview#speculative-decoding>

|Benchmark|SD|B300 C1|MI355X C1|B300 C8|MI355X C8|B300 C32|MI355X C32|
|---|---|---:|---:|---:|---:|---:|---:|
|GSM8K|off|296.3|274.6 (92.7%)|1,110.4|1,407.9 (126.8%)|1,528.9|2,521.3 (164.9%)|
|GSM8K|on|646.3|618.1 (95.6%)|1,836.3|2,387.5 (130.0%)|2,619.3|4,130.5 (157.7%)|
|MATH-500|off|308.0|272.8 (88.6%)|1,496.1|1,428.6 (95.5%)|3,082.5|3,081.8 (100.0%)|
|MATH-500|on|666.6|611.6 (91.7%)|2,511.3|2,583.3 (102.9%)|5,166.9|5,508.4 (106.6%)|
|HumanEval|off|305.4|272.1 (89.1%)|1,470.8|1,464.7 (99.6%)|2,793.1|3,063.2 (109.7%)|
|HumanEval|on|607.9|459.1 (75.5%)|2,269.6|1,947.6 (85.8%)|4,596.4|4,174.9 (90.8%)|
|MBPP|off|307.0|272.9 (88.9%)|1,450.6|1,365.3 (94.1%)|2,956.2|2,876.5 (97.3%)|
|MBPP|on|604.1|534.5 (88.5%)|2,197.2|2,124.6 (96.7%)|5,017.9|4,525.7 (90.2%)|
|MT-Bench|off|304.9|272.5 (89.4%)|1,477.1|1,252.3 (84.8%)|2,521.3|2,437.7 (96.7%)|
|MT-Bench|on|570.2|393.2 (69.0%)|2,038.2|1,585.6 (77.8%)|3,935.4|2,940.6 (74.7%)|

This profile meets the user-defined 90% B300 threshold in 19/30 conditions. This is not acceptance of the whole requested grid.

## Profile coverage and aggregate changes versus previous preview reference

|Profile|Valid /30|SD on valid|SD on geomean change|SD off valid|SD off geomean change|
|---|---:|---:|---:|---:|---:|
|rda_load|30|15|+1.07%|15|-1.91%|
|rda_store|30|15|-0.36%|15|+0.11%|
|rda_cached|30|15|-1.25%|15|-1.40%|
|moe_nt|30|15|+5.27%|15|+2.04%|
|load_moe_nt|30|15|+3.60%|15|+1.59%|
|store_moe_nt|30|15|+0.15%|15|+1.04%|
|cached_moe_nt|30|15|+0.72%|15|-0.09%|
|cached_moe_nt_stage1|30|15|-0.17%|15|+0.11%|
|stage1_nt|19|15|+3.88%|4|+0.03%|
|stage2_nt|19|15|+0.93%|4|+0.74%|
|stage_control|19|15|+2.15%|4|-0.12%|
|nt_m16_n128_w3|15|15|+2.14%|0|—|
|nt_m16_n128_w1|15|15|+0.06%|0|—|
|nt_m16_n64_w2|15|15|+0.63%|0|—|
|nt_m32_n64_kw2|15|15|+4.07%|0|—|
|nt_m32_s2_256|15|15|+3.06%|0|—|

Missing cells are unmeasured, not failures silently dropped. The five nt_ geometry combinations are SD-on-only trials. Profile names mentioning stage2 NT describe requested settings; that parameter is ignored in the installed native MXFP8 stage2 builder.

## Findings / 진단

- DFlash2 is active. Pinned draft 164b3dda, official-card revision 6450d154, and current main 07c04104 have identical weight and config SHA256. Target preview weights/config/tokenizer also match current main. Revision age does not explain the AL difference.
- Official AL is request-mean AL at C1. It is not the round-weighted AL required in a throughput identity. Retained MT C1: request-mean ~3.018 versus round-weighted ~2.590. Published 3.24 cannot be substituted as its round-weighted value.
- C1 diagnostic early-window median GPU times: MT SD-on round 6.334ms, target FULL graph 4.240ms, draft propose 1.148ms (includes draft graph 1.035ms), sampling 0.488ms. MT SD-off round 3.632ms, target 2.986ms. Human and GSM SD-on rounds were 6.546ms and 6.489ms; no MT-specific huge draft latency observed. Nested stage medians must not be added as independent categories.
- Whole C32 diagnostic scheduler-batch means: MT 14.89, Human 20.06, GSM 9.42. MT spent 42.2% of decode step-period time at batch <=8; Human 16.9%, GSM 63.5%. These are logical batches and CPU periods including GPU waits, not GPU occupancy or removable CPU idle. Different generated lengths prevent attributing baseline-vs-NT period differences purely to cache policy.
- Native hardware counter ROIs completed for read, write and MFMA metrics. Separate eight-step application samples, dispatch serialization: not serving TPS or a calibrated roofline. Installed XML formulas convert bytes /1024 (KiB). RDA state write traffic is about 0.354GiB/C1 target round and 11.12GiB/C32 target round across 18 RDA layers. FP32 state is preserved. Merely changing state load/store hints did not yield a useful common gain.
- Remaining candidates: reduce RDA speculative state checkpoint traffic while preserving every accepted-prefix/cache index; native stage2 weight-cache modifier wiring (currently ignored); target verification MoE data reuse. These are future algorithm/kernel changes, not implemented or accepted by this session. Top-k FlyDSL BF16 small-row/tie behavior did not justify deployment.

## Evidence / 근거

- cache-comparison-final.json: complete candidate per-point values, AL, output lengths, prefix counters, raw paths and SHA256.
- stage-cache-comparison-final.json / nt-comparison-final.json: complete or explicitly partial profiles.
- whole-batch-analysis.json / event-stage-analysis.json / mini-counter-analysis.json: diagnostic scopes and raw references.
- hf-revision-audit.json and sdk-source-evidence/: revision hashes and installed source definitions.
- integrated-nt-validation.json if present: opt-in vLLM wiring Torch gold, native bitwise comparison, changed-route graph replay. No candidate MMLU-Pro evaluation was run.

The earlier frozen release baseline MMLU-Pro is 10021/12032 = 83.2862%. Do not relabel it as this preview candidate accuracy.
