# Disagg matrix, run 2026-12-06

- Ran from 2026-12-06 01:37 to 11:39 IST (10 h 2 min).
- Accuracy: 16 of 27 cells passed, 10 failed, 1 failed as expected, 0 not run.
- Benchmarks: 15 of 27 cells passed, 1 failed, 11 skipped because the accuracy cell didn't pass, 0 not run.
- Code: `9ab4d9b on csrikris-crusoe`, staged to `/shared_nfs/csrikris/experiment-logs/2026-12-06` on Crusoe.
- vLLM image: `vllm/vllm-openai-rocm@sha256:c40921967f66545036055bf682274aad0928fc5fc95dc1fb1c56a18da1b4fb2a` (vLLM `0.35.0rc1.dev290+gf8d351340`).
- Router image: `vllm/vllm-router@sha256:a658297ef1aac9f9d1be2b90015f0ac6a2de02f8fe1973a7ab7f3f66607976ea`.
- At most 3 nodes at a time across all of csrikris's Spur jobs; Kimi-K3 2P2D EP needs 4, so its cells start only while those jobs hold none; no new cell after 23:00 IST.
- Expected failures: glm_2p1d-ep.
- Nodes kept out of this run: crsuse2-m2m-v3-093 (set in MX_EXCLUDE).
- Benchmark settings: `vllm bench serve` on random prompts of 8192/1024 input/output tokens at concurrency 8 16 32 64, with 2 prompts per unit of concurrency (at least 32); MoRIIO lets a prefill wait 600 s for decode KV blocks. They start after the accuracy cells, and only for cells whose accuracy passed.
- Job logs: `logs/` next to this file (without the gsm8k samples), and everything in `/shared_nfs/csrikris/logs` on Crusoe.

## Accuracy: gsm8k exact_match

| Model | 1P1D TP8 | 2P1D TP8 | 1P1D TP4 | 2P1D TP4 | 1P1D EP | 2P1D EP | 1P2D EP | 2P2D EP |
|---|---|---|---|---|---|---|---|---|
| DeepSeek-V4-Pro | PASS 0.9492 | PASS 0.9469 |  |  | PASS 0.9439 | FAIL (bringup) (2 tries) | FAIL (bringup) (2 tries) |  |
| MiniMax-M3-MXFP8 | PASS 0.9014 | PASS 0.9128 (2 tries) |  |  | PASS 0.9121 | FAIL (bringup) (2 tries) | FAIL (bringup) (2 tries) |  |
| Kimi-K2.6-MXFP4 | PASS 0.9310 | PASS 0.9348 |  |  | PASS 0.9318 | FAIL (bringup) (2 tries) | FAIL (bringup) (2 tries) |  |
| GLM-5.2-FP8 | PASS 0.9348 | PASS 0.9447 |  |  | PASS 0.9386 | XFAIL (bringup) | FAIL (bringup) (2 tries) |  |
| Kimi-K3 | PASS 0.9553 |  |  |  |  |  |  | FAIL (bringup) (2 tries) |
| MiniMax-M3.1-Flash-Quark-MXFP4 |  |  | PASS 0.9606 | PASS 0.9522 | PASS 0.9575 | FAIL (bringup) (2 tries) | FAIL (bringup) (2 tries) |  |

## Benchmarks

| Model | 1P1D TP8 | 2P1D TP8 | 1P1D TP4 | 2P1D TP4 | 1P1D EP | 2P1D EP | 1P2D EP | 2P2D EP |
|---|---|---|---|---|---|---|---|---|
| DeepSeek-V4-Pro | PASS 4/4 | PASS 4/4 |  |  | PASS 4/4 | skipped | skipped |  |
| MiniMax-M3-MXFP8 | PASS 4/4 | PASS 4/4 |  |  | PASS 4/4 | skipped | skipped |  |
| Kimi-K2.6-MXFP4 | PASS 4/4 | PASS 4/4 |  |  | PASS 4/4 | skipped | skipped |  |
| GLM-5.2-FP8 | PASS 4/4 | PASS 4/4 |  |  | FAIL 0/4 (bench) | skipped | skipped |  |
| Kimi-K3 | PASS 4/4 |  |  |  |  |  |  | skipped |
| MiniMax-M3.1-Flash-Quark-MXFP4 |  |  | PASS 4/4 | PASS 4/4 | PASS 4/4 | skipped | skipped |  |

Output tokens/s per GPU at each concurrency (N failed: that many requests failed; -: didn't run):

| Cell | GPUs | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|
| DeepSeek-V4-Pro 1P1D TP8 | - | - | - | - | - |
| DeepSeek-V4-Pro 2P1D TP8 | - | - | - | - | - |
| DeepSeek-V4-Pro 1P1D EP | - | - | - | - | - |
| MiniMax-M3-MXFP8 1P1D TP8 | - | - | - | - | - |
| MiniMax-M3-MXFP8 2P1D TP8 | - | - | - | - | - |
| MiniMax-M3-MXFP8 1P1D EP | - | - | - | - | - |
| Kimi-K2.6-MXFP4 1P1D TP8 | - | - | - | - | - |
| Kimi-K2.6-MXFP4 2P1D TP8 | - | - | - | - | - |
| Kimi-K2.6-MXFP4 1P1D EP | - | - | - | - | - |
| GLM-5.2-FP8 1P1D TP8 | - | - | - | - | - |
| GLM-5.2-FP8 2P1D TP8 | - | - | - | - | - |
| GLM-5.2-FP8 1P1D EP | - | - | - | - | - |
| Kimi-K3 1P1D TP8 | - | - | - | - | - |
| MiniMax-M3.1-Flash-Quark-MXFP4 1P1D TP4 | - | - | - | - | - |
| MiniMax-M3.1-Flash-Quark-MXFP4 2P1D TP4 | - | - | - | - | - |
| MiniMax-M3.1-Flash-Quark-MXFP4 1P1D EP | - | - | - | - | - |

### DeepSeek-V4-Pro 1P1D TP8: job 387552 on 16 GPUs

| Concurrency | Requests | Output tok/s | Output tok/s/GPU | Total tok/s | TTFT ms, median / P99 | TPOT ms, median / P99 | ITL ms, median / P99 | E2EL s, median / P99 | Duration s |
|---|---|---|---|---|---|---|---|---|---|
| 8 | - | - | - | - | - | - | - | - | - |
| 16 | - | - | - | - | - | - | - | - | - |
| 32 | - | - | - | - | - | - | - | - | - |
| 64 | - | - | - | - | - | - | - | - | - |

### DeepSeek-V4-Pro 2P1D TP8: job 387468 on 24 GPUs

| Concurrency | Requests | Output tok/s | Output tok/s/GPU | Total tok/s | TTFT ms, median / P99 | TPOT ms, median / P99 | ITL ms, median / P99 | E2EL s, median / P99 | Duration s |
|---|---|---|---|---|---|---|---|---|---|
| 8 | - | - | - | - | - | - | - | - | - |
| 16 | - | - | - | - | - | - | - | - | - |
| 32 | - | - | - | - | - | - | - | - | - |
| 64 | - | - | - | - | - | - | - | - | - |

### DeepSeek-V4-Pro 1P1D EP: job 387400 on 16 GPUs

| Concurrency | Requests | Output tok/s | Output tok/s/GPU | Total tok/s | TTFT ms, median / P99 | TPOT ms, median / P99 | ITL ms, median / P99 | E2EL s, median / P99 | Duration s |
|---|---|---|---|---|---|---|---|---|---|
| 8 | - | - | - | - | - | - | - | - | - |
| 16 | - | - | - | - | - | - | - | - | - |
| 32 | - | - | - | - | - | - | - | - | - |
| 64 | - | - | - | - | - | - | - | - | - |

### MiniMax-M3-MXFP8 1P1D TP8: job 387323 on 16 GPUs

| Concurrency | Requests | Output tok/s | Output tok/s/GPU | Total tok/s | TTFT ms, median / P99 | TPOT ms, median / P99 | ITL ms, median / P99 | E2EL s, median / P99 | Duration s |
|---|---|---|---|---|---|---|---|---|---|
| 8 | - | - | - | - | - | - | - | - | - |
| 16 | - | - | - | - | - | - | - | - | - |
| 32 | - | - | - | - | - | - | - | - | - |
| 64 | - | - | - | - | - | - | - | - | - |

### MiniMax-M3-MXFP8 2P1D TP8: job 387379 on 24 GPUs

| Concurrency | Requests | Output tok/s | Output tok/s/GPU | Total tok/s | TTFT ms, median / P99 | TPOT ms, median / P99 | ITL ms, median / P99 | E2EL s, median / P99 | Duration s |
|---|---|---|---|---|---|---|---|---|---|
| 8 | - | - | - | - | - | - | - | - | - |
| 16 | - | - | - | - | - | - | - | - | - |
| 32 | - | - | - | - | - | - | - | - | - |
| 64 | - | - | - | - | - | - | - | - | - |

### MiniMax-M3-MXFP8 1P1D EP: job 387289 on 16 GPUs

| Concurrency | Requests | Output tok/s | Output tok/s/GPU | Total tok/s | TTFT ms, median / P99 | TPOT ms, median / P99 | ITL ms, median / P99 | E2EL s, median / P99 | Duration s |
|---|---|---|---|---|---|---|---|---|---|
| 8 | - | - | - | - | - | - | - | - | - |
| 16 | - | - | - | - | - | - | - | - | - |
| 32 | - | - | - | - | - | - | - | - | - |
| 64 | - | - | - | - | - | - | - | - | - |

### Kimi-K2.6-MXFP4 1P1D TP8: job 387537 on 16 GPUs

| Concurrency | Requests | Output tok/s | Output tok/s/GPU | Total tok/s | TTFT ms, median / P99 | TPOT ms, median / P99 | ITL ms, median / P99 | E2EL s, median / P99 | Duration s |
|---|---|---|---|---|---|---|---|---|---|
| 8 | - | - | - | - | - | - | - | - | - |
| 16 | - | - | - | - | - | - | - | - | - |
| 32 | - | - | - | - | - | - | - | - | - |
| 64 | - | - | - | - | - | - | - | - | - |

### Kimi-K2.6-MXFP4 2P1D TP8: job 387487 on 24 GPUs

| Concurrency | Requests | Output tok/s | Output tok/s/GPU | Total tok/s | TTFT ms, median / P99 | TPOT ms, median / P99 | ITL ms, median / P99 | E2EL s, median / P99 | Duration s |
|---|---|---|---|---|---|---|---|---|---|
| 8 | - | - | - | - | - | - | - | - | - |
| 16 | - | - | - | - | - | - | - | - | - |
| 32 | - | - | - | - | - | - | - | - | - |
| 64 | - | - | - | - | - | - | - | - | - |

### Kimi-K2.6-MXFP4 1P1D EP: job 387261 on 16 GPUs

| Concurrency | Requests | Output tok/s | Output tok/s/GPU | Total tok/s | TTFT ms, median / P99 | TPOT ms, median / P99 | ITL ms, median / P99 | E2EL s, median / P99 | Duration s |
|---|---|---|---|---|---|---|---|---|---|
| 8 | - | - | - | - | - | - | - | - | - |
| 16 | - | - | - | - | - | - | - | - | - |
| 32 | - | - | - | - | - | - | - | - | - |
| 64 | - | - | - | - | - | - | - | - | - |

### GLM-5.2-FP8 1P1D TP8: job 387341 on 16 GPUs

| Concurrency | Requests | Output tok/s | Output tok/s/GPU | Total tok/s | TTFT ms, median / P99 | TPOT ms, median / P99 | ITL ms, median / P99 | E2EL s, median / P99 | Duration s |
|---|---|---|---|---|---|---|---|---|---|
| 8 | - | - | - | - | - | - | - | - | - |
| 16 | - | - | - | - | - | - | - | - | - |
| 32 | - | - | - | - | - | - | - | - | - |
| 64 | - | - | - | - | - | - | - | - | - |

### GLM-5.2-FP8 2P1D TP8: job 387352 on 24 GPUs

| Concurrency | Requests | Output tok/s | Output tok/s/GPU | Total tok/s | TTFT ms, median / P99 | TPOT ms, median / P99 | ITL ms, median / P99 | E2EL s, median / P99 | Duration s |
|---|---|---|---|---|---|---|---|---|---|
| 8 | - | - | - | - | - | - | - | - | - |
| 16 | - | - | - | - | - | - | - | - | - |
| 32 | - | - | - | - | - | - | - | - | - |
| 64 | - | - | - | - | - | - | - | - | - |

### GLM-5.2-FP8 1P1D EP: job 387561 on 16 GPUs

| Concurrency | Requests | Output tok/s | Output tok/s/GPU | Total tok/s | TTFT ms, median / P99 | TPOT ms, median / P99 | ITL ms, median / P99 | E2EL s, median / P99 | Duration s |
|---|---|---|---|---|---|---|---|---|---|
| 8 | - | - | - | - | - | - | - | - | - |
| 16 | - | - | - | - | - | - | - | - | - |
| 32 | - | - | - | - | - | - | - | - | - |
| 64 | - | - | - | - | - | - | - | - | - |

### Kimi-K3 1P1D TP8: job 387454 on 16 GPUs

| Concurrency | Requests | Output tok/s | Output tok/s/GPU | Total tok/s | TTFT ms, median / P99 | TPOT ms, median / P99 | ITL ms, median / P99 | E2EL s, median / P99 | Duration s |
|---|---|---|---|---|---|---|---|---|---|
| 8 | - | - | - | - | - | - | - | - | - |
| 16 | - | - | - | - | - | - | - | - | - |
| 32 | - | - | - | - | - | - | - | - | - |
| 64 | - | - | - | - | - | - | - | - | - |

### MiniMax-M3.1-Flash-Quark-MXFP4 1P1D TP4: job 387496 on 8 GPUs

| Concurrency | Requests | Output tok/s | Output tok/s/GPU | Total tok/s | TTFT ms, median / P99 | TPOT ms, median / P99 | ITL ms, median / P99 | E2EL s, median / P99 | Duration s |
|---|---|---|---|---|---|---|---|---|---|
| 8 | - | - | - | - | - | - | - | - | - |
| 16 | - | - | - | - | - | - | - | - | - |
| 32 | - | - | - | - | - | - | - | - | - |
| 64 | - | - | - | - | - | - | - | - | - |

### MiniMax-M3.1-Flash-Quark-MXFP4 2P1D TP4: job 387533 on 12 GPUs

| Concurrency | Requests | Output tok/s | Output tok/s/GPU | Total tok/s | TTFT ms, median / P99 | TPOT ms, median / P99 | ITL ms, median / P99 | E2EL s, median / P99 | Duration s |
|---|---|---|---|---|---|---|---|---|---|
| 8 | - | - | - | - | - | - | - | - | - |
| 16 | - | - | - | - | - | - | - | - | - |
| 32 | - | - | - | - | - | - | - | - | - |
| 64 | - | - | - | - | - | - | - | - | - |

### MiniMax-M3.1-Flash-Quark-MXFP4 1P1D EP: job 387446 on 16 GPUs

| Concurrency | Requests | Output tok/s | Output tok/s/GPU | Total tok/s | TTFT ms, median / P99 | TPOT ms, median / P99 | ITL ms, median / P99 | E2EL s, median / P99 | Duration s |
|---|---|---|---|---|---|---|---|---|---|
| 8 | - | - | - | - | - | - | - | - | - |
| 16 | - | - | - | - | - | - | - | - | - |
| 32 | - | - | - | - | - | - | - | - | - |
| 64 | - | - | - | - | - | - | - | - | - |

## Attempts

| Cell | Try | Job | Result | Score | Class | Nodes | Minutes | Note |
|---|---|---|---|---|---|---|---|---|
| MiniMax-M3-MXFP8 2P1D EP | 1 | 386842 | FAIL | - | bringup | 081,082,083 | 6 | 0] [vllm_disagg] local server (pid 513) exited while waiting; ModuleNotFoundError: No module named 'mooncake._ep' |
| MiniMax-M3-MXFP8 2P1D EP | 2 | 386853 | FAIL | - | bringup | 081,082,083 | 4 | 0] [vllm_disagg] local server (pid 513) exited while waiting; ModuleNotFoundError: No module named 'mooncake._ep' |
| MiniMax-M3-MXFP8 1P1D EP | 1 | 386856 | PASS | 0.912055 | pass | 081,083 | 8 | - |
| MiniMax-M3-MXFP8 1P2D EP | 1 | 386868 | FAIL | - | bringup | 081,082,083 | 4 | [0] [vllm_disagg] rank 2 server exited while waiting; ModuleNotFoundError: No module named 'mooncake._ep' |
| MiniMax-M3-MXFP8 1P2D EP | 2 | 386876 | FAIL | - | bringup | 081,082,083 | 4 | [0] [vllm_disagg] rank 2 server exited while waiting; ModuleNotFoundError: No module named 'mooncake._ep' |
| Kimi-K2.6-MXFP4 1P1D EP | 1 | 386881 | PASS | 0.931766 | pass | 081,083 | 8 | - |
| Kimi-K2.6-MXFP4 2P1D EP | 1 | 386894 | FAIL | - | bringup | 081,082,083 | 6 | 0] [vllm_disagg] local server (pid 513) exited while waiting; ModuleNotFoundError: No module named 'mooncake._ep' |
| Kimi-K2.6-MXFP4 2P1D EP | 2 | 386897 | FAIL | - | bringup | 081,082,083 | 4 | 0] [vllm_disagg] local server (pid 513) exited while waiting; ModuleNotFoundError: No module named 'mooncake._ep' |
| Kimi-K2.6-MXFP4 1P2D EP | 1 | 386901 | FAIL | - | bringup | 081,082,083 | 4 | [0] [vllm_disagg] rank 1 server exited while waiting; ModuleNotFoundError: No module named 'mooncake._ep' |
| Kimi-K2.6-MXFP4 1P2D EP | 2 | 386907 | FAIL | - | bringup | 081,082,083 | 4 | [0] [vllm_disagg] rank 1 server exited while waiting; ModuleNotFoundError: No module named 'mooncake._ep' |
| GLM-5.2-FP8 1P1D EP | 1 | 386932 | PASS | 0.938590 | pass | 081,083 | 10 | - |
| GLM-5.2-FP8 2P1D EP | 1 | 386940 | FAIL | - | bringup | 081,082,083 | 6 | 0] [vllm_disagg] local server (pid 513) exited while waiting; ModuleNotFoundError: No module named 'mooncake._ep' |
| GLM-5.2-FP8 1P2D EP | 1 | 386944 | FAIL | - | bringup | 081,082,083 | 4 | [0] [vllm_disagg] rank 1 server exited while waiting; ModuleNotFoundError: No module named 'mooncake._ep' |
| GLM-5.2-FP8 1P2D EP | 2 | 386950 | FAIL | - | bringup | 081,082,083 | 4 | [0] [vllm_disagg] rank 1 server exited while waiting; ModuleNotFoundError: No module named 'mooncake._ep' |
| DeepSeek-V4-Pro 1P1D EP | 1 | 386976 | PASS | 0.943897 | pass | 081,083 | 12 | - |
| DeepSeek-V4-Pro 2P1D EP | 1 | 386987 | FAIL | - | bringup | 081,082,083 | 6 | 0] [vllm_disagg] local server (pid 513) exited while waiting; ModuleNotFoundError: No module named 'mooncake._ep' |
| DeepSeek-V4-Pro 2P1D EP | 2 | 386999 | FAIL | - | bringup | 081,082,083 | 4 | 0] [vllm_disagg] local server (pid 513) exited while waiting; ModuleNotFoundError: No module named 'mooncake._ep' |
| DeepSeek-V4-Pro 1P2D EP | 1 | 387005 | FAIL | - | bringup | 081,082,083 | 4 | [0] [vllm_disagg] rank 1 server exited while waiting; ModuleNotFoundError: No module named 'mooncake._ep' |
| DeepSeek-V4-Pro 1P2D EP | 2 | 387008 | FAIL | - | bringup | 081,082,083 | 4 | [0] [vllm_disagg] rank 1 server exited while waiting; ModuleNotFoundError: No module named 'mooncake._ep' |
| MiniMax-M3.1-Flash-Quark-MXFP4 1P1D EP | 1 | 387012 | PASS | 0.957544 | pass | 081,083 | 12 | - |
| MiniMax-M3.1-Flash-Quark-MXFP4 2P1D EP | 1 | 387022 | FAIL | - | bringup | 081,082,083 | 6 | 0] [vllm_disagg] local server (pid 513) exited while waiting; ModuleNotFoundError: No module named 'mooncake._ep' |
| MiniMax-M3.1-Flash-Quark-MXFP4 2P1D EP | 2 | 387031 | FAIL | - | bringup | 081,082,083 | 6 | 0] [vllm_disagg] local server (pid 513) exited while waiting; ModuleNotFoundError: No module named 'mooncake._ep' |
| MiniMax-M3.1-Flash-Quark-MXFP4 1P2D EP | 1 | 387036 | FAIL | - | bringup | 081,082,083 | 6 | [0] [vllm_disagg] rank 2 server exited while waiting; ModuleNotFoundError: No module named 'mooncake._ep' |
| MiniMax-M3.1-Flash-Quark-MXFP4 1P2D EP | 2 | 387053 | FAIL | - | bringup | 081,082,083 | 6 | [0] [vllm_disagg] rank 2 server exited while waiting; ModuleNotFoundError: No module named 'mooncake._ep' |
| Kimi-K3 2P2D EP | 1 | 387060 | FAIL | - | bringup | 081,082,083,100 | 14 | [0] [vllm_disagg] rank 3 server exited while waiting; ModuleNotFoundError: No module named 'mooncake._ep' |
| Kimi-K3 2P2D EP | 2 | 387070 | FAIL | - | bringup | 081,082,083,100 | 6 | [0] [vllm_disagg] rank 2 server exited while waiting; ModuleNotFoundError: No module named 'mooncake._ep' |
| DeepSeek-V4-Pro 1P1D TP8 | 1 | 387078 | PASS | 0.949204 | pass | 081,083 | 10 | - |
| MiniMax-M3-MXFP8 1P1D TP8 | 1 | 387089 | PASS | 0.901440 | pass | 081,083 | 8 | - |
| Kimi-K2.6-MXFP4 1P1D TP8 | 1 | 387100 | PASS | 0.931008 | pass | 081,083 | 10 | - |
| GLM-5.2-FP8 1P1D TP8 | 1 | 387107 | PASS | 0.934799 | pass | 081,083 | 8 | - |
| Kimi-K3 1P1D TP8 | 1 | 387115 | PASS | 0.955269 | pass | 081,083 | 16 | - |
| MiniMax-M3.1-Flash-Quark-MXFP4 1P1D TP4 | 1 | 387135 | PASS | 0.960576 | pass | 081,083 | 10 | - |
| DeepSeek-V4-Pro 2P1D TP8 | 1 | 387141 | PASS | 0.946929 | pass | 081,082,083 | 8 | - |
| MiniMax-M3-MXFP8 2P1D TP8 | 1 | 387159 | FAIL | - | bringup | 081,082,083 | 91 | [0] [vllm_disagg] TIMEOUT waiting for 10.0.0.1:8100; ModuleNotFoundError: No module named 'mooncake._ep' |
| MiniMax-M3-MXFP8 2P1D TP8 | 2 | 387220 | PASS | 0.912813 | pass | 081,082,083 | 6 | - |
| Kimi-K2.6-MXFP4 2P1D TP8 | 1 | 387227 | PASS | 0.934799 | pass | 081,082,083 | 14 | - |
| GLM-5.2-FP8 2P1D TP8 | 1 | 387238 | PASS | 0.944655 | pass | 081,082,083 | 10 | - |
| MiniMax-M3.1-Flash-Quark-MXFP4 2P1D TP4 | 1 | 387249 | PASS | 0.952237 | pass | 081,082,083 | 10 | - |
| Kimi-K2.6-MXFP4 1P1D EP bench | 1 | 387261 | PASS | 4/4 | pass | 081,083 | 16 | - |
| MiniMax-M3-MXFP8 1P1D EP bench | 1 | 387289 | PASS | 4/4 | pass | 081,083 | 26 | - |
| MiniMax-M3-MXFP8 1P1D TP8 bench | 1 | 387323 | PASS | 4/4 | pass | 081,083 | 8 | - |
| GLM-5.2-FP8 1P1D TP8 bench | 1 | 387341 | PASS | 4/4 | pass | 081,083 | 12 | - |
| GLM-5.2-FP8 2P1D TP8 bench | 1 | 387352 | PASS | 4/4 | pass | 081,082,083 | 10 | - |
| MiniMax-M3-MXFP8 2P1D TP8 bench | 1 | 387379 | PASS | 4/4 | pass | 081,082,083 | 8 | - |
| DeepSeek-V4-Pro 1P1D EP bench | 1 | 387400 | PASS | 4/4 | pass | 081,083 | 46 | - |
| MiniMax-M3.1-Flash-Quark-MXFP4 1P1D EP bench | 1 | 387446 | PASS | 4/4 | pass | 081,083 | 10 | - |
| Kimi-K3 1P1D TP8 bench | 1 | 387454 | PASS | 4/4 | pass | 081,083 | 22 | - |
| DeepSeek-V4-Pro 2P1D TP8 bench | 1 | 387468 | PASS | 4/4 | pass | 081,082,083 | 12 | - |
| Kimi-K2.6-MXFP4 2P1D TP8 bench | 1 | 387487 | PASS | 4/4 | pass | 081,082,083 | 12 | - |
| MiniMax-M3.1-Flash-Quark-MXFP4 1P1D TP4 bench | 1 | 387496 | PASS | 4/4 | pass | 081,083 | 10 | - |
| MiniMax-M3.1-Flash-Quark-MXFP4 2P1D TP4 bench | 1 | 387533 | PASS | 4/4 | pass | 081,082,083 | 10 | - |
| Kimi-K2.6-MXFP4 1P1D TP8 bench | 1 | 387537 | PASS | 4/4 | pass | 081,083 | 10 | - |
| DeepSeek-V4-Pro 1P1D TP8 bench | 1 | 387552 | PASS | 4/4 | pass | 081,083 | 12 | - |
| GLM-5.2-FP8 1P1D EP bench | 1 | 387561 | FAIL | 0/4 | bench | 081,083 | 4 | FAIL: bench=0/4 levels; 8192/1024 con=8 failed, so later levels didn't run. Results in /shared_nfs/csrikris/logs/387561/bench_20261206_060737 |
