# Qwen4-35B-A3B on one R9700 (TensorFold, EXL3 `mul24` `v2`)

**Status: updated 2026-12-22** — recommends [`slybase/Qwen4-35B-A3B-EXL3-4bpw-v2`](https://huggingface.co/slybase/Qwen4-35B-A3B-EXL3-4bpw-v2) served with [`SlyBase/TensorFold@qwen4-exl3-mul24`](https://github.com/SlyBase/TensorFold/tree/qwen4-exl3-mul24).
Previous `v1` and `Mia-AiLab/Qwen4-35B-A3B-EXL3-v2-24GB` baselines are retained below for comparison.

## Pins

| Component | Pin |
|---|---|
| Engine (canonical) | [`SlyBase/TensorFold`](https://github.com/SlyBase/TensorFold/tree/qwen4-exl3-mul24) branch **`qwen4-exl3-mul24`** @ `96ede01c94854a37548e97407b78f28f1c2efaee` (based on `ashhart/TensorFold` @ `98efb52c7c79d0ec48a1597db464c7610a8f9372`, Apache-2.0) |
| Engine guide | [`docs/qwen4-exl3-mul24.md`](https://github.com/SlyBase/TensorFold/blob/qwen4-exl3-mul24/docs/qwen4-exl3-mul24.md) |
| **Checkpoint (`v2`, recommended)** | [`slybase/Qwen4-35B-A3B-EXL3-4bpw-v2`](https://huggingface.co/slybase/Qwen4-35B-A3B-EXL3-4bpw-v2) @ `8a864aa2b883999ac52684b6028a540a83996b84` (Apache-2.0) |
| Checkpoint (`v1`, previous) | [`slybase/Qwen4-35B-A3B-EXL3-4bpw`](https://huggingface.co/slybase/Qwen4-35B-A3B-EXL3-4bpw) @ `92169b3dccfd522212d656be52389905320ec8f3` (Apache-2.0) |
| Base model (BF16) | [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) @ `c93e56b88723044caa5fb44d752795e41f7a0cc8` |
| External baseline (Mia v2) | [`Mia-AiLab/Qwen4-35B-A3B-EXL3-v2-24GB`](https://huggingface.co/Mia-AiLab/Qwen4-35B-A3B-EXL3-v2-24GB) @ `2a11c55a1f954fd8a3cd6bbe6aa62b9c2fb96d67` |
| Drafter | [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) @ `162f0a55c9d0649a91eaf7d4514df15f6c5c95c8` (no licence declared by its publisher) |
| Toolchain | ROCm 10.2.0 (`/opt/rocm/core-10.2`), Zig 0.17.0, target `gfx1201` (Radeon AI PRO R9700, 32 GiB, 210 W cap) |

> **Why `SlyBase/TensorFold@qwen4-exl3-mul24` is required:** Upstream `ashhart/TensorFold` explicitly rejects `mul24` checkpoints (`error.UnsupportedExl3Codebook` in `exl3_load.zig`, `error.BadShape` in `ops/exl3.zig`). The canonical patch series and `TF_R1_*` runtime flags are now maintained directly in `SlyBase/TensorFold@qwen4-exl3-mul24` rather than as standalone patch files in this repository. Self-quantizing additionally needs `turboderp-org/exllamav3` (`v1.7.4` with `mul24` patches); end users serving prebuilt weights do not need Python or `exllamav3`.

## Checkpoint layout (`v2` & `v1`)

- **Size:** `21.14 GB` (`19.69 GiB`) GPU shards across 3 safetensors shards + `10.56 GB` (`9.84 GiB`) host-RAM n-gram table (K=4 `mul1`).
  This is `+0.45 GB` larger in GPU shards than Mia v2 (`20.70 GB` / `19.27 GiB`) and Mia v3 (`20.68 GB`).
- **Bits / codebooks:** routed experts L2-38 4-bit `mul24`, L0/L1/L39 6-bit `mul24`; shared experts 6-bit `mul24`; GDN / attention / indexer / `lm_head` / vision 6-bit `mul1`; MTP 4-bit `mul1`; host n-gram K=4 `mul1`.
- **Calibration (`v2`):** leakage-free Qwen4-native chat/tool-calling set (`cal_v2`, 96/384 rows, `0` 32-token content hits against all 4 holdouts).

## Download

```bash
# 1. Quantized checkpoint (v2, 31.8 GB total: 21.14 GB GPU shards + 10.56 GB host-RAM n-gram table)
hf download slybase/Qwen4-35B-A3B-EXL3-4bpw-v2 \
  --revision 8a864aa2b883999ac52684b6028a540a83996b84 \
  --local-dir /path/to/qwen4-v2

# 2. DFlash2 drafter (4-bit)
hf download RadixArk/Qwen4-35B-A3B-Dflash2 \
  --revision 162f0a55c9d0649a91eaf7d4514df15f6c5c95c8 \
  --local-dir /path/to/Qwen4-35B-A3B-Dflash2

# 3. Chat template (not included in the v2 repo)
hf download Qwen/Qwen4-35B-A3B tokenizer-compat/chat_template.jinja \
  --revision c93e56b88723044caa5fb44d752795e41f7a0cc8 \
  --local-dir /path/to/qwen4-bf16-files

# 4. Optional, only if serving with --vision: download BF16 index + the 4 shards containing model.visual.*
hf download Qwen/Qwen4-35B-A3B \
  --revision c93e56b88723044caa5fb44d752795e41f7a0cc8 \
  --include model.safetensors.index.json \
  --include model-00011-of-00033.safetensors \
  --include model-00031-of-00033.safetensors \
  --include model-00032-of-00033.safetensors \
  --include model-00033-of-00033.safetensors \
  --local-dir /path/to/qwen4-bf16-files
```

Note on `config.json`: `quantization_config.codebook` shows `"mul1"` because that is the global `exllamav3` default; routed and shared experts carry per-tensor `mul24` codebook markers, which `SlyBase/TensorFold@qwen4-exl3-mul24` detects automatically.

## Build and serve

```bash
git clone -b qwen4-exl3-mul24 https://github.com/SlyBase/TensorFold.git
cd TensorFold
ROCM_PATH=/opt/rocm/core-10.2 zig build -Dgpu=gfx1201 -Dhipcc=/opt/rocm/core-10.2/bin/hipcc -j8

LD_LIBRARY_PATH=/opt/rocm/core-10.2/lib \
TF_R1_HEADREF=1 TF_R1_F1=1 TF_R1_PREMAP=1 TF_R1_VCACHE=enc \
./zig-out/native-hip/bin/tensorfold-native serve /path/to/qwen4-v2-serving-dir \
  --name qwen4-v2 --alias qwen4 \
  --chat-template /path/to/qwen4-bf16-files/tokenizer-compat/chat_template.jinja \
  --context 262144 --parallel 4 --prompt-cache-gib 6 \
  --drafter /path/to/Qwen4-35B-A3B-Dflash2 --drafter-bits 4 \
  --policy exl3_int8=on,hc_i8=on,head_screen=on \
  --no-update-check --host 0.0.0.0 --port 8080 --vision
```

Quick smoke check after startup:

```bash
curl -sf http://127.0.0.1:8080/health && echo
curl -sf http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen4","messages":[{"role":"user","content":"Reply with OK."}],"max_tokens":16}'
```

Notes:
- `--policy` is not listed in `serve --help` but is required for the measured INT8 decode/prefill profile (`exl3_int8=on,hc_i8=on,head_screen=on`). Omit `exl3_fp8=dense` and `qsa_fp8=on` (older flags from 2026-12-12 that cost significant KL).
- `--drafter-bits 0` is refused by the HIP engine.
- **Opt-in `TF_R1_*` runtime flags** (all default to off):
  - `TF_R1_F1=1`: load-time uint8 prepack copy of GDN `linear_attn.out_proj` for prefill rows `17..511` outside windows.
  - `TF_R1_HEADREF=1`: skips the exact head screen on wide rounds and runs the full head directly.
  - `TF_R1_PREMAP=1`: keeps grown KV pages mapped and zeroed across streams on a slot to avoid remap/TLB flush overhead.
  - `TF_R1_VCACHE=1` / `enc`: `1` skips vision encoding inside a restored prompt-cache prefix; `enc` adds a host-side SHA-256 LRU cache of vision-tower encoder outputs.

### Host memory & `ngram-pin`

The `10.56 GB` (`9.84 GiB`) n-gram table is memory-mapped on every prompt token. On hosts with tight RAM or ZFS:
- `pread` read-ahead fills ZFS ARC instead of the mmap page cache.
- Loading model weights can evict a pre-start `cat` of the table.
- Use [`tools/ngram-pin.py`](tools/ngram-pin.py) (requires `LimitMEMLOCK=infinity`, and `lxc.prlimit.memlock: unlimited` on unprivileged LXC) or run [`tools/ngram-warm.py`](tools/ngram-warm.py) after startup so the table stays hot in RAM (`100%` `mincore`), avoiding major page faults on new prompts:

```ini
# /etc/systemd/system/ngram-pin.service
[Unit]
Description=Pin TensorFold n-gram table in RAM
After=local-fs.target
Before=tensorfold.service

[Service]
Type=simple
LimitMEMLOCK=infinity
OOMScoreAdjust=-200
ExecStart=/usr/bin/python3 -I /path/to/tools/ngram-pin.py /path/to/qwen4-v2/ngram_embedding.safetensors
Restart=on-failure
RestartSec=10

[Install]
WantedBy=multi-user.target
```

Or warm after the server reports ready (e.g. `ExecStartPost=-` in `tensorfold.service`):

```bash
python3 -I tools/ngram-warm.py http://127.0.0.1:8080 /path/to/qwen4-v2/ngram_embedding.safetensors
```

### Vision (`--vision`) requires BF16 vision splice

The published Hugging Face `v2` (and `v1`) checkpoint stores `model.visual.*` as 6-bit EXL3 `mul1` (`987` tensors in shard 3; `659/659` FP tensors finite in `exllamav3` v1.7.4). TensorFold's HIP `--vision` path expects unquantized BF16 vision weights and rejects quantized `f16` patch embeddings at startup (`UnexpectedTensor: expected bf16`).

In `Qwen/Qwen4-35B-A3B` (`c93e56b8`), the `333` BF16 `model.visual.*` tensors span four shards (`00011`: `7`, `00031`: `56`, `00032`: `143`, `00033`: `127`). Use the stdlib-only helper [`tools/splice-vision.py`](tools/splice-vision.py) to symlink all unchanged files from `v2` and build a spliced shard 3 + updated `model.safetensors.index.json`:

```bash
python3 tools/splice-vision.py \
  --quant-dir /path/to/qwen4-v2 \
  --bf16-dir /path/to/qwen4-bf16-files \
  --out-dir /path/to/qwen4-v2-serving-dir
```

Expected counts for `v2`: `21,822` kept tensors + `333` BF16 `model.visual.*` tensors = `22,155` tensors in shard 3 (`4,647,666,596` bytes), and `128,018` tensors total across shards 1-3 (`128,672 - 987 + 333`).

If you omit `--vision`, serve `/path/to/qwen4-v2` directly without downloading the BF16 shards or running `splice-vision.py`.

## Quality

### QuantMark `fast_core` (70 public rows, 72,743 tokens)

Evaluated against `Qwen/Qwen4-35B-A3B` (`c93e56b8`). Policy ON = `exl3_int8=on,hc_i8=on,head_screen=on`.

| Model | Source / Policy | Top-1 | Macro-KL `lumped_20` | Macro-KL `api_k20` | `agentic` KL (`api_k20`) |
|---|---|---:|---:|---:|---:|
| **`v2`** | TensorFold, Policy OFF | **`92.26%`** | `0.03511` | **`0.02776`** | **`0.02231`** |
| **`v2`** | TensorFold, Policy ON | **`92.00%`** | **`0.03550`** | **`0.02822`** | `0.02758` |
| `v1` | TensorFold, Policy OFF | `92.02%` | **`0.03492`** | `0.02781` | `0.02518` |
| `v1` | TensorFold, Policy ON | `91.91%` | `0.03614` | `0.02878` | `0.02718` |
| Mia v2 (`v2-24GB`, `20.70 GB`) | TensorFold, Policy OFF | `91.86%` | `0.03734` | `0.02969` | `0.02341` |
| Mia v2 (`v2-24GB`, `20.70 GB`) | TensorFold, Policy ON | `91.68%` | `0.03850` | `0.03062` | `0.02513` |
| Mia v3 (`v3-24GB`, `20.68 GB`)* | [`kindlingai/quantmark`](https://github.com/kindlingai/quantmark/blob/main/submissions/qwen4/mia-ailab/exl3-v3-24gb.json) | `91.98%` | - | `0.03755`* | `0.02264`* |
| Mia v1 (`24GB`, BF16 PLE `57.6 GiB`)* | [`kindlingai/quantmark`](https://github.com/kindlingai/quantmark/blob/main/submissions/qwen4/mia-ailab/exl3-24gb.json) | `92.32%` | - | `0.03340`* | `0.02231`* |

*Mia v3/v1 numbers come from `kindlingai/quantmark` (`openai_compatible_api`, same pack SHA `3e14fa35`), not our `kl_quantmark.py` runner: Top-1 is estimator-free and directly comparable; KL is shown for reference pending an official `quant.kl_eval` run.

Policy-ON delta vs. Mia v2 on the same TensorFold binary:
- `v2`: Macro-KL `-7.79%` (`0.03550` vs. `0.03850`), `api_k20` `-7.84%`, Top-1 `+0.32 pp` (`45/70` KL wins, `46/70` `api_k20` wins, `41/70` Top-1 wins / `9` ties).
- `v1`: Macro-KL `-6.15%` (`0.03614` vs. `0.03850`), Top-1 `+0.23 pp`.
- Policy robustness (OFF -> ON): `v2` `+1.12%` Macro-KL (`+1.63%` `api_k20`), vs. `v1` `+3.48%` and Mia v2 `+3.12%`.

### `domains-v1` & WikiText-2 (Same TensorFold Engine, Policy ON)

| Benchmark | `v2` | `v1` | Mia v2 (`v2-24GB`) |
|---|---:|---:|---:|
| `domains-v1` (25,361 asst. tok, `exact_top128`) | **`0.01964`** (`97.40%`) | `0.02036` (`97.34%`) | `0.02005` (`97.34%`) |
| `domains-v1` `tools_no_call` | `0.03162` | `0.03836` | **`0.02893`** |
| `domains-v1` `code_generation` | `0.01112` | `0.01127` | **`0.00891`** |
| WikiText-2 (8 x 2048) | `0.04376` (`92.47%`) | **`0.04269`** (`92.44%`) | `0.04551` (`92.65%`)* |

*Mia v2 WikiText-2 Top-1 (`92.65%`) is from the 2026-12-12 `klgate.sh` ledger run (`KL 0.04551`).

## Throughput (R9700, 210 W cap, ABBA `v2` vs. `v1`)

Measured with BetterBench `v0.6.1` (`corpus-real`, `warmup=2`, `passes=8`, `temp=0.7`, `unique_nonce=true`, `--prompt-cache-gib 6`, without `--vision`) and `abarm.sh` (TTFT + cold prefill), 0 GPU faults across all arms:

| Metric | `v1` (ABBA mean) | `v2` (ABBA mean) | Delta |
|---|---:|---:|---:|
| BetterBench decode (weighted median, tok/s) | `290.25` | **`291.35`** | **`+1.10` (`+0.38%`)** |
| BetterBench `update p99` (ms) | `23.85` | `24.60` | `+0.75 ms` |
| BetterBench `TTFT p50` (ms) | `48.0` | `48.0` | `0.0 ms` |
| `TTFTQ weighted_p50` (ms, `abarm.sh`) | `45.860` | `46.010` | `+0.33%` |
| Cold prefill `d=96` / `d=512` / `d=2048` (tok/s) | `2,284.5` / `6,169.5` / `10,341.0` | `2,292.0` / `6,174.5` / `10,363.5` | `+0.33%` / `+0.08%` / `+0.22%` |
| GPU faults / crashes | `0` | `0` | — |

Per-arm BetterBench decode: `v1` `292.3 / 288.2 tok/s`, `v2` `289.6 / 293.1 tok/s`.
Per-category mean decode (`v1 -> v2`): `chat` `281.6 -> 269.6`, `code` `332.1 -> 321.9`, `file_edit` `334.8 -> 337.3`, `json` `332.8 -> 341.9`, `math` `418.1 -> 427.3`, `prose` `228.8 -> 233.9`, `reasoning` `232.1 -> 237.7`, `summarization` `265.4 -> 271.5`.

Note: `c8` concurrency and `8K`-`64K` cold prefill have not yet been re-measured for `v2` under this ABBA protocol; see the historical Mia v2 measurements below for reference only.

## Historical baselines

These rows were measured on earlier engine revisions and benchmark profiles and are not directly apples-to-apples with the `v2` vs. `v1` ABBA table above:

| Date | Engine / Checkpoint | Profile | Weighted decode | `c8` total | Prefill 2K / 8K / 64K | WikiText-2 KL / top-1 |
|---|---|---|---:|---:|---|---|
| 2026-12-14 | Wave 4 + `ngram-pin` (`03994ce9f`), Mia v2 | BetterBench `v0.6.1` `real`, thinking ON, `max_tokens=4096` | `286.3 tok/s` (`code 323`) | — | — | `0.04268` / `92.67%` (clean policy, `kl-ledger`) |
| 2026-12-12 | rc3o + patches `0020`/`0021`, Mia v2 | BetterBench `v0.6.1` standard, thinking OFF, 20 passes (`exl3_fp8=dense,qsa_fp8=on`) | `273.4 tok/s` | `447.9 tok/s` | `8,818` / `10,385` / `9,804 tok/s` | `0.04551` / `92.65%` |

## Repository layout

This public repository intentionally contains only the current serving recipe and helper scripts (`tools/ngram-pin.py`, `tools/ngram-warm.py`, `tools/splice-vision.py`). The canonical engine patch series and `TF_R1_*` runtime flags live in [`SlyBase/TensorFold@qwen4-exl3-mul24`](https://github.com/SlyBase/TensorFold/tree/qwen4-exl3-mul24).

## Known limits

- `v2` is `+0.45 GB` larger in GPU shards than Mia v2/v3 (`21.14 GB` vs. `20.70` / `20.68 GB`) because L0/L1/L39, shared experts, GDN, and attention are quantized at 6-bit.
- `domains-v1` `tools_no_call` (`0.03162` vs. Mia v2 `0.02893`) and `code_generation` (`0.01112` vs. Mia v2 `0.00891`) remain slightly behind Mia v2.
- Serving with `--vision` requires the BF16 vision splice described above until TensorFold's HIP vision loader supports quantized vision tensors.
- `c8` concurrency and `8K`-`64K` cold prefill have not yet been re-measured on `v2` under the ABBA protocol.
