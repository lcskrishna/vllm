# ATOMesh on Crusoe, run 2026-12-07

- Started 2026-12-07 10:12 IST; updated 15:05 IST.
- Code: `a1b2c3d Run ATOMesh cells nightly on Crusoe from an outside host` on csrikris-crusoe; image `rocm/atom-dev@sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef`.

| Cell | Job | Result | gsm8k strict / flexible | Note |
|---|---|---|---|---|
| kimi-k3-mxfp4-1p1d-tp8-moriio-gsm8k | 391100 | PASS | 0.9350 / 0.9375 |  |
| kimi-k3-mxfp4-2p2d-dpa16-ep16-ll-moriio-gsm8k | 391180 | FAIL | 0.8125 / 0.8250 | exact_match,flexible-extract 0.8250 below 0.9 |

Logs on Crusoe:
- kimi-k3-mxfp4-1p1d-tp8-moriio-gsm8k: `/shared_nfs/csrikris/atomesh_logs/kimi-k3-mxfp4-kimi-k3-mxfp4-1p1d-tp8-moriio-gsm8k-accuracy-local-20261207044217/slurm_job-391100`
- kimi-k3-mxfp4-2p2d-dpa16-ep16-ll-moriio-gsm8k: `/shared_nfs/csrikris/atomesh_logs/kimi-k3-mxfp4-kimi-k3-mxfp4-2p2d-dpa16-ep16-ll-moriio-gsm8k-accuracy-local-20261207065530/slurm_job-391180`
