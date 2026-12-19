# ATOMesh on Crusoe, run 2026-12-05

- Started 2026-12-05 01:45 IST; updated 04:20 IST.
- Code: `a1b2c3d Run ATOMesh cells nightly on Crusoe from an outside host` on csrikris-crusoe; image `rocm/atom-dev@sha256:fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210`.

| Cell | Job | Result | gsm8k strict / flexible | Note |
|---|---|---|---|---|
| kimi-k3-mxfp4-1p1d-tp8-moriio-gsm8k | 389900 | PASS | 0.9250 / 0.9300 |  |
| kimi-k3-mxfp4-2p2d-dpa16-ep16-ll-moriio-gsm8k | - | NOT RUN | - / - | no room in the node budget |

Logs on Crusoe:
- kimi-k3-mxfp4-1p1d-tp8-moriio-gsm8k: `/shared_nfs/csrikris/atomesh_logs/kimi-k3-mxfp4-kimi-k3-mxfp4-1p1d-tp8-moriio-gsm8k-accuracy-local-20261204201633/slurm_job-389900`
