# Disagg matrix, run 2026-12-07

- Started 2026-12-07 01:37 IST; in progress, updated 14:34 IST.
- Accuracy so far: 2 passed, 7 failed, 1 failed as expected, 1 running, 16 to go.
- Benchmarks so far: 0 passed, 0 failed, 8 skipped because the accuracy cell didn't pass, 0 running, 19 to go.
- Code: `9ab4d9b on csrikris-crusoe`, staged to `/shared_nfs/csrikris/experiment-logs/2026-12-07` on Crusoe.
- vLLM image: `vllm/vllm-openai-rocm@sha256:46ec9cdee83e7dc01e7557d38f3e1923e149c93bd968446f8d3abf0c1de002c1` (vLLM `0.35.0rc1.dev342+gc0e35334b`).
- Router image: `vllm/vllm-router@sha256:a658297ef1aac9f9d1be2b90015f0ac6a2de02f8fe1973a7ab7f3f66607976ea`.
- At most 3 nodes at a time across all of csrikris's Spur jobs; Kimi-K3 2P2D EP needs 4, so its cells start only while those jobs hold none; no new cell after 23:00 IST.
- Expected failures: glm_2p1d-ep.
- Nodes kept out of this run: crsuse2-m2m-v3-093 (set in MX_EXCLUDE).
- Benchmark settings: `vllm bench serve` on random prompts of 8192/1024 input/output tokens at concurrency 8 16 32 64, with 2 prompts per unit of concurrency (at least 32); MoRIIO lets a prefill wait 600 s for decode KV blocks. They start after the accuracy cells, and only for cells whose accuracy passed.
- Job logs: `logs/` next to this file (without the gsm8k samples), and everything in `/shared_nfs/csrikris/logs` on Crusoe.

## Accuracy: gsm8k exact_match

| Model | 1P1D TP8 | 2P1D TP8 | 1P1D TP4 | 2P1D TP4 | 1P1D EP | 2P1D EP | 1P2D EP | 2P2D EP |
|---|---|---|---|---|---|---|---|---|
| DeepSeek-V4-Pro | queued | queued |  |  | PASS 0.9500 | running, job 391001 | queued |  |
| MiniMax-M3-MXFP8 | queued | queued |  |  | FAIL (accuracy) (2 tries) | FAIL (bringup) (2 tries) | FAIL (bringup) (2 tries) |  |
| Kimi-K2.6-MXFP4 | queued | queued |  |  | FAIL (accuracy) (2 tries) | FAIL (bringup) (2 tries) | FAIL (bringup) (2 tries) |  |
| GLM-5.2-FP8 | queued | queued |  |  | PASS 0.9447 (2 tries) | XFAIL (bringup) | FAIL (bringup) (2 tries) |  |
| Kimi-K3 | queued |  |  |  |  |  |  | queued |
| MiniMax-M3.1-Flash-Quark-MXFP4 |  |  | queued | queued | queued | queued | queued |  |

## Benchmarks

| Model | 1P1D TP8 | 2P1D TP8 | 1P1D TP4 | 2P1D TP4 | 1P1D EP | 2P1D EP | 1P2D EP | 2P2D EP |
|---|---|---|---|---|---|---|---|---|
| DeepSeek-V4-Pro | queued | queued |  |  | queued | queued | queued |  |
| MiniMax-M3-MXFP8 | queued | queued |  |  | skipped | skipped | skipped |  |
| Kimi-K2.6-MXFP4 | queued | queued |  |  | skipped | skipped | skipped |  |
| GLM-5.2-FP8 | queued | queued |  |  | queued | skipped | skipped |  |
| Kimi-K3 | queued |  |  |  |  |  |  | queued |
| MiniMax-M3.1-Flash-Quark-MXFP4 |  |  | queued | queued | queued | queued | queued |  |

## Attempts

| Cell | Try | Job | Result | Score | Class | Nodes | Minutes | Note |
|---|---|---|---|---|---|---|---|---|
| MiniMax-M3-MXFP8 2P1D EP | 1 | 388438 | FAIL | - | bringup | 081,082,083 | 6 | 0] [vllm_disagg] local server (pid 513) exited while waiting; ncclRemoteError: A call failed possibly due to a network error or a remote process exiting prematu |
| MiniMax-M3-MXFP8 2P1D EP | 2 | 388453 | FAIL | - | bringup | 081,082,083 | 6 | 0] [vllm_disagg] local server (pid 513) exited while waiting; ncclRemoteError: A call failed possibly due to a network error or a remote process exiting prematu |
| MiniMax-M3-MXFP8 1P1D EP | 1 | 388459 | FAIL | 0.000000 | accuracy | 081,083 | 12 | FAIL: exact_match=0.000000 |
| MiniMax-M3-MXFP8 1P1D EP | 2 | 388514 | FAIL | 0.000000 | accuracy | 081,083 | 16 | FAIL: exact_match=0.000000 |
| MiniMax-M3-MXFP8 1P2D EP | 1 | 388535 | FAIL | - | bringup | 081,082,083 | 8 | [0] [vllm_disagg] rank 2 server exited while waiting; ncclRemoteError: A call failed possibly due to a network error or a remote process exiting prematurely. |
| MiniMax-M3-MXFP8 1P2D EP | 2 | 388548 | FAIL | - | bringup | 081,082,083 | 4 | [0] [vllm_disagg] rank 2 server exited while waiting; ncclRemoteError: A call failed possibly due to a network error or a remote process exiting prematurely. |
| Kimi-K2.6-MXFP4 1P1D EP | 1 | 388557 | FAIL | 0.000000 | accuracy | 081,083 | 12 | FAIL: exact_match=0.000000 |
| Kimi-K2.6-MXFP4 1P1D EP | 2 | 388603 | FAIL | 0.000000 | accuracy | 081,083 | 8 | FAIL: exact_match=0.000000 |
| Kimi-K2.6-MXFP4 2P1D EP | 1 | 388617 | FAIL | - | bringup | 081,082,083 | 8 | 0] [vllm_disagg] local server (pid 513) exited while waiting; ncclRemoteError: A call failed possibly due to a network error or a remote process exiting prematu |
| Kimi-K2.6-MXFP4 2P1D EP | 2 | 388637 | FAIL | - | bringup | 081,082,083 | 8 | 0] [vllm_disagg] local server (pid 513) exited while waiting; ncclRemoteError: A call failed possibly due to a network error or a remote process exiting prematu |
| Kimi-K2.6-MXFP4 1P2D EP | 1 | 388644 | FAIL | - | bringup | 081,082,083 | 6 | [0] [vllm_disagg] rank 1 server exited while waiting; ncclRemoteError: A call failed possibly due to a network error or a remote process exiting prematurely. |
| Kimi-K2.6-MXFP4 1P2D EP | 2 | 388652 | FAIL | - | bringup | 081,082,083 | 4 | [0] [vllm_disagg] rank 1 server exited while waiting; ncclRemoteError: A call failed possibly due to a network error or a remote process exiting prematurely. |
| GLM-5.2-FP8 1P1D EP | 1 | 388659 | FAIL | - | error | 081,083 | 6 | G 12-06 21:49:50 [weight_utils.py:1032] OSError: [Errno 12] Cannot allocate memory |
| GLM-5.2-FP8 1P1D EP | 2 | 388675 | PASS | 0.944655 | pass | 081,082 | 12 | - |
| GLM-5.2-FP8 2P1D EP | 1 | 388710 | FAIL | - | bringup | 081,082,100 | 590 | 0] [vllm_disagg] local server (pid 513) exited while waiting; ncclRemoteError: A call failed possibly due to a network error or a remote process exiting prematu |
| GLM-5.2-FP8 1P2D EP | 1 | 390742 | FAIL | - | bringup | 081,082,100 | 10 | [0] [vllm_disagg] rank 2 server exited while waiting; ncclRemoteError: A call failed possibly due to a network error or a remote process exiting prematurely. |
| GLM-5.2-FP8 1P2D EP | 2 | 390815 | FAIL | - | bringup | 081,082,100 | 4 | [0] [vllm_disagg] rank 1 server exited while waiting; ncclRemoteError: A call failed possibly due to a network error or a remote process exiting prematurely. |
| DeepSeek-V4-Pro 1P1D EP | 1 | 390848 | PASS | 0.949962 | pass | 081,082 | 14 | - |
| DeepSeek-V4-Pro 2P1D EP | 1 | 390945 | FAIL | - | bringup | 081,082,100 | 10 | 0] [vllm_disagg] local server (pid 513) exited while waiting; ncclRemoteError: A call failed possibly due to a network error or a remote process exiting prematu |
| DeepSeek-V4-Pro 2P1D EP | 2 | 391001 | running | - | - | - | 30 | - |
