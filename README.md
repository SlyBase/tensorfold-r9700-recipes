# TensorFold recipes for the AMD Radeon AI PRO R9700

Measured serving recipes for [TensorFold](https://github.com/ashhart/TensorFold) on one AMD Radeon AI PRO R9700
(32 GB, gfx1201), one folder per model. Each folder pins the engine fork/branch, the checkpoint (Hugging Face
revision), the serve flags, and the measured throughput and quality gates against the BF16 base release.

## Recommended recipes (2026-12-24)

| Model | Folder | Checkpoint | Engine | BetterBench decode | QuantMark `fast_core` (Macro-KL / Top-1) | `domains-v1` (KL / Top-1) | WikiText-2 (KL / Top-1) | Power |
|---|---|---|---|---:|---:|---:|---:|---:|
| **Muse-Glimmer-1.5-30B (`4.4 bpw mul24`, recommended)** | [`muse-glimmer-1.5-30b/`](muse-glimmer-1.5-30b/) | [`slybase/Muse-Glimmer-1.5-30B-EXL3-4.4bpw-m24`](https://huggingface.co/slybase/Muse-Glimmer-1.5-30B-EXL3-4.4bpw-m24) (`6-bit attn / 4-bit MLP mul24`) | [`SlyBase/TensorFold@feat/muse-glimmer-hip`](https://github.com/SlyBase/TensorFold/tree/feat/muse-glimmer-hip) | **93.34 tok/s** (thinking off, 210 W cap) | — (no public Muse teacher pack) | — | WT2 `0.01447` / `98.56 %` fidelity | 210 W cap |
| **Qwen4-35B-A3B (`v2`, recommended)** | [`qwen4-35b-a3b/`](qwen4-35b-a3b/) | [`slybase/Qwen4-35B-A3B-EXL3-4bpw-v2`](https://huggingface.co/slybase/Qwen4-35B-A3B-EXL3-4bpw-v2) (`4.23 bpw mul24+mul1`) | [`SlyBase/TensorFold@qwen4-exl3-mul24`](https://github.com/SlyBase/TensorFold/tree/qwen4-exl3-mul24) | **291.35 tok/s** (ABBA vs. `v1`, `+0.38%`) | ON: `0.03550` / **`92.00%`**<br>OFF: `0.03511` / **`92.26%`** | **`0.01964`** / **`97.40%`** | `0.04376` / **`92.47%`** | 210 W cap |
| Qwen4-35B-A3B (`v1`, previous) | [`qwen4-35b-a3b/`](qwen4-35b-a3b/) | [`slybase/Qwen4-35B-A3B-EXL3-4bpw`](https://huggingface.co/slybase/Qwen4-35B-A3B-EXL3-4bpw) (`4.23 bpw mul24+mul1`) | [`SlyBase/TensorFold@qwen4-exl3-mul24`](https://github.com/SlyBase/TensorFold/tree/qwen4-exl3-mul24) | 290.25 tok/s (ABBA baseline) | ON: `0.03614` / `91.91%`<br>OFF: **`0.03492`** / `92.02%` | `0.02036` / `97.34%` | **`0.04269`** / `92.44%` | 210 W cap |
| Qwen4-35B-A3B (Mia v2, external baseline) | [`qwen4-35b-a3b/`](qwen4-35b-a3b/) | [`Mia-AiLab/Qwen4-35B-A3B-EXL3-v2-24GB`](https://huggingface.co/Mia-AiLab/Qwen4-35B-A3B-EXL3-v2-24GB) (`4.04 bpw mul1`) | Same engine (QuantMark / `domains-v1` / WT2) | 286.3 tok/s (2026-12-14, Wave 4 + `ngram-pin`)*<br>273.4 tok/s (2026-12-12, rc3o)* | ON: `0.03850` / `91.68%`<br>OFF: `0.03734` / `91.86%` | `0.02005` / `97.34%` | `0.04551` / `92.65%` | 210 W cap |

- **Canonical engine fork (`mul24` + RDNA4 INT8 kernels + `TF_R1_*` flags):**
  [`https://github.com/SlyBase/TensorFold/tree/qwen4-exl3-mul24`](https://github.com/SlyBase/TensorFold/tree/qwen4-exl3-mul24)
  (`@ 96ede01c94854a37548e97407b78f28f1c2efaee`) — build, serve, and BF16 vision-splice guide:
  [`docs/qwen4-exl3-mul24.md`](https://github.com/SlyBase/TensorFold/blob/qwen4-exl3-mul24/docs/qwen4-exl3-mul24.md).
  Upstream `ashhart/TensorFold` explicitly rejects `mul24` checkpoints, so this fork is required for serving `v1`/`v2`.
- **Speed (`v2` vs. `v1`):** BetterBench `v0.6.1` `corpus-real` ABBA (`warmup=2`, `passes=8`, `temp=0.7`, `unique_nonce=true`, `--prompt-cache-gib 6`, without `--vision`), `48.0 ms` TTFT p50, `0` GPU faults.
  *Historical Mia v2 throughput rows are from earlier engine/benchmark configurations (see [`qwen4-35b-a3b/README.md`](qwen4-35b-a3b/README.md#historical-baselines)).
- **Quality:** Evaluated on the same TensorFold engine against `Qwen/Qwen4-35B-A3B` (`c93e56b8`):
  QuantMark `fast_core` (70 public rows, 72,743 tokens), `domains-v1` (25,361 assistant tokens, `exact_top128`, Policy ON), and WikiText-2 (8 x 2048, Policy ON).
  Policy ON = `exl3_int8=on,hc_i8=on,head_screen=on`.


## Building from upstream + patch series

`patches/` holds the SlyBase patch series per model (git format-patch against the upstream base in
`versions.toml`). `tools/upstream-setup.sh` clones upstream TensorFold, applies the series and builds it
(one command per model):

```bash
# Muse-Glimmer-1.5-30B (EXL3 mul24 family + HIP kernels + DFlash2)
bash tools/upstream-setup.sh muse-glimmer-1.5-30b

# Qwen4-35B-A3B (EXL3 mul24 kernels)
bash tools/upstream-setup.sh qwen4-35b-a3b

# verify only that the series still applies to upstream main
bash tools/upstream-setup.sh muse-glimmer-1.5-30b /tmp/tf-muse --ref origin/main --check
```

- `versions.toml` pins the last verified upstream base and the corresponding SlyBase branch head.
- `.github/workflows/upstream-freshness.yml` runs the `--check` daily against upstream `main` and opens an
  issue when upstream moved and the series needs a rebase.

## Licence

Scripts and docs: MIT. Engine fork and patches follow TensorFold's licence (Apache-2.0). Model weights carry their own licences (`Qwen4-35B-A3B-EXL3-4bpw-v2` and `v1`: Apache-2.0).
