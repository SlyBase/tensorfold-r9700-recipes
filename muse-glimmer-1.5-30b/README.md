# Muse-Glimmer-1.5-30B on one R9700 (TensorFold, EXL3 `mul24`, 4.4 bpw)

**Status: 2026-12-24** — recommends [`slybase/Muse-Glimmer-1.5-30B-EXL3-4.4bpw-m24`](https://huggingface.co/slybase/Muse-Glimmer-1.5-30B-EXL3-4.4bpw-m24)
served with [`SlyBase/TensorFold@feat/muse-glimmer-hip`](https://github.com/SlyBase/TensorFold/tree/feat/muse-glimmer-hip)
and the DFlash2 drafter [`meta-models/Muse-Glimmer-1.5-30B-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant)
as a companion download.

## Pins

| Component | Pin |
|---|---|
| Engine (canonical) | [`SlyBase/TensorFold`](https://github.com/SlyBase/TensorFold/tree/feat/muse-glimmer-hip) branch **`feat/muse-glimmer-hip`** @ `6a6dcc52f92b1f159b7a8e80a64a5346f1e1bc70` (based on `ashhart/TensorFold` @ `98efb52c7c79d0ec48a1597db464c7610a8f9372`, Apache-2.0) |
| Checkpoint | [`slybase/Muse-Glimmer-1.5-30B-EXL3-4.4bpw-m24`](https://huggingface.co/slybase/Muse-Glimmer-1.5-30B-EXL3-4.4bpw-m24) @ `main` (Apache-2.0) |
| Base model (BF16) | [`meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) @ `4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa` (Apache-2.0) |
| Drafter (DFlash2 companion) | [`meta-models/Muse-Glimmer-1.5-30B-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant) @ `f8417c127ef82fd30337acd210ea2a89c9f9f65c` (Apache-2.0) |
| Toolchain | ROCm 10.2.0 (`/opt/rocm/core-10.2`), Zig `0.17.0`, target `gfx1201` (Radeon AI PRO R9700, 32 GiB, 210 W cap) |

> **Why `SlyBase/TensorFold@feat/muse-glimmer-hip` is required:** upstream TensorFold does not load the
> `mul24` EXL3 codebook that this checkpoint uses, and the Muse-Glimmer HIP kernels plus DFlash2 speculative
> decoding live on this branch. Self-quantizing additionally needs `turboderp-org/exllamav3` (`v1.7.4` with `mul24`
> patterns); end users serving prebuilt weights do not need Python or `exllamav3`.

## Checkpoint layout

- **Architecture:** `MuseGlimmerForConditionalGeneration` (`model_type: muse_glimmer`), text `hidden_size` 6656,
  52 text layers, 32 query / 2 KV heads, sliding-window 2048 with full attention every 4th layer, `vocab_size`
  202048, `tie_word_embeddings: false`.
- **Size:** `19.15` GB (`17.84` GiB) GPU weights across 3 safetensors shards.
- **Bits / codebooks:** text attention 6-bit `mul24` (260 tensors), MLP 4-bit `mul24` (156 tensors), `lm_head`
  6-bit `mul1`, `embed_tokens` BF16, vision 6-bit. Text-only serving profile.
- **Calibration:** `cal_muse_v1_4k.safetensors` (`192 x 4096` `int64` token rows; `64 x 4096` used); token IDs
  round-trip with the Muse-Glimmer-1.5 tokenizer; holdout rows 128-191 are disjoint from the 64 calibration rows.
- **`config.json` note:** `quantization_config.codebook` shows `"mul1"` because that is the global `exllamav3`
  default; text-layer tensors carry per-tensor `mul24` markers that the TensorFold branch detects automatically.

## Download

```bash
# 1. Quantized checkpoint
hf download slybase/Muse-Glimmer-1.5-30B-EXL3-4.4bpw-m24 \
  --local-dir /path/to/muse-glimmer

# 2. DFlash2 drafter (companion)
hf download meta-models/Muse-Glimmer-1.5-30B-assistant \
  --revision f8417c127ef82fd30337acd210ea2a89c9f9f65c \
  --local-dir /path/to/Muse-Glimmer-1.5-30B-assistant
```

## Build and serve

```bash
git clone -b feat/muse-glimmer-hip https://github.com/SlyBase/TensorFold.git
cd TensorFold
ROCM_PATH=/opt/rocm/core-10.2 zig build \
  -Dgpu=gfx1201 -Dhipcc=/opt/rocm/core-10.2/bin/hipcc -j8

LD_LIBRARY_PATH=/opt/rocm/core-10.2/lib \
./zig-out/native-hip/bin/tensorfold-native serve /path/to/muse-glimmer \
  --name muse-glimmer --alias muse \
  --chat-template /path/to/muse-glimmer/chat_template.jinja \
  --context 204800 --parallel 1 --prompt-cache-gib 0 \
  --drafter /path/to/Muse-Glimmer-1.5-30B-assistant --drafter-bits 4 --mtp-drafts 15 \
  --policy exl3_int8=on,head_screen=on \
  --no-update-check --host 0.0.0.0 --port 8080
```

Quick smoke check after startup:

```bash
curl -sf http://127.0.0.1:8080/health && echo
curl -sf http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"muse","messages":[{"role":"user","content":"Reply with OK."}],"max_tokens":16}'
```

Notes:

- `--policy exl3_int8=on,head_screen=on` is the measured INT8 decode/prefill profile.
- `--drafter-bits 0` is refused by the HIP engine; `--drafter-bits 4` is the measured winner (`8` measured −9.3 %).
- Thinking is enabled by default; add `--no-thinking` for the thinking-off profile.
- Reasoning is emitted as a `to=self` message and exposed as `reasoning_content` in OpenAI-compatible responses.
- Tool calling supports `tool_choice` `auto` / named / `required` (ATEM grammar). Structured output supports
  `response_format` `json_object` and `json_schema` via grammar masks.

## Quality

Evaluated with `exllamav3` `qbench` on WikiText-2 (`8 x 2048`), teacher BF16
(`meta-models/Muse-Glimmer-1.5-30B` @ `4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa`).

| Metric | Result |
|---|---:|
| KL divergence (mean, full vocab) | `0.01447` |
| Fidelity (`100 * exp(-KL)`) | `98.56 %` |
| Perplexity (BF16 -> EXL3) | `5.8385` -> `5.8981` |
| Noise floor (same binary, BF16 vs BF16) | KL `0.000135` |

Teacher-forced lumped KL (top-128) on a 64-row held-out corpus (`64 x 4,095` scored positions, template-heavy):
KL `0.0696`, Top-1 `95.01 %`.

## Throughput (1x R9700, 210 W cap)

Measured with BetterBench 26.12.2.2 (`--passes 3`, `temp=0.7`, `unique_nonce=true`) and the TensorFold prefill
sweep; `0` GPU faults.

| Metric | Thinking OFF | Thinking ON / as served |
|---|---:|---:|
| BetterBench decode (tok/s) | `93.34` | `68.83` |
| BetterBench `TTFT p50` (ms) | `134.6` | `196.9` |
| Concurrency aggregate (tok/s), `c=1` / `c=2` / `c=4` / `c=8` | `68.5` / `104.1` / `130.0` / `162.9` | — |
| Prefill 2K / 8K / 16K / 32K / 64K (tok/s) | `2004` / `2136` / `2066` / `1908` / `1659` | — |
| Supported context | `204800` tokens | — |

Context probes: 128K `1136` tok/s, 200K `887` tok/s (PASS, no OOM). Greedy parity 10/10 (draft vs plain),
D7 feature checks 6/6.

Concurrency was measured with `--parallel 4` and context 16384; single-stream measurements used `--parallel 1`
and context 204800/65536 as noted.

## Known limits

- Text-only serving profile; the vision tower is not part of the measured profile.
- 4-bit MLP quantization: quality differs slightly from the BF16 base (see Quality tables).
- DFlash2 speculative decoding requires the companion drafter; without it, serving remains functional but slower.

## Licence

Scripts and docs in this repository: MIT. Engine branch: Apache-2.0 (following TensorFold). Model weights:
Apache-2.0 (following the base model). The DFlash2 companion drafter carries its own upstream licence
(Apache-2.0).
