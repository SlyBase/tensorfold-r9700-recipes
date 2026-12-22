#!/usr/bin/env python3
"""Build a TensorFold --vision serving dir by splicing BF16 model.visual.* tensors into shard 3.

Usage:
  python3 splice-vision.py --quant-dir /path/to/qwen4-v2 --bf16-dir /path/to/qwen4-bf16-vis --out-dir /path/to/qwen4-v2-vision

Stdlib only (no torch or safetensors pip package required). Symlinks all unchanged files from --quant-dir
and writes a new model-00003-of-00003.safetensors and model.safetensors.index.json in --out-dir.
"""
import argparse
import json
import os
import struct
import sys
from pathlib import Path

SHARD3_NAME = "model-00003-of-00003.safetensors"
INDEX_NAME = "model.safetensors.index.json"
VISUAL_PREFIX = "model.visual."


def read_header(path: Path) -> tuple[dict, int]:
    with open(path, "rb") as f:
        (hlen,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(hlen).decode("utf-8"))
    return header, 8 + hlen


def splice(quant_dir: Path, bf16_dir: Path, out_dir: Path) -> None:
    q_idx_path = quant_dir / INDEX_NAME
    b_idx_path = bf16_dir / INDEX_NAME
    q_s3_path = quant_dir / SHARD3_NAME
    for p in (q_idx_path, b_idx_path, q_s3_path):
        if not p.is_file():
            sys.exit(f"missing required file: {p}")

    q_idx = json.loads(q_idx_path.read_text(encoding="utf-8"))
    b_idx = json.loads(b_idx_path.read_text(encoding="utf-8"))
    q_wm = dict(q_idx["weight_map"])
    b_wm = b_idx["weight_map"]

    bf16_vis_by_shard: dict[str, list[str]] = {}
    for name, shard in sorted(b_wm.items()):
        if name.startswith(VISUAL_PREFIX):
            bf16_vis_by_shard.setdefault(shard, []).append(name)
    if not bf16_vis_by_shard:
        sys.exit(f"no {VISUAL_PREFIX}* tensors found in {b_idx_path}")

    for shard in sorted(bf16_vis_by_shard):
        if not (bf16_dir / shard).is_file():
            sys.exit(f"missing BF16 vision shard: {bf16_dir / shard}")

    q_h, q_base = read_header(q_s3_path)
    q_meta = q_h.pop("__metadata__", None)
    keep_names = [k for k in q_h if not k.startswith(VISUAL_PREFIX)]
    dropped = len(q_h) - len(keep_names)

    entries: list[tuple[str, dict, Path, int, int, int]] = []
    new_header: dict = {"__metadata__": q_meta} if q_meta is not None else {}
    cursor = 0

    for k in keep_names:
        spec = q_h[k]
        start, end = spec["data_offsets"]
        size = end - start
        new_header[k] = {"dtype": spec["dtype"], "shape": spec["shape"], "data_offsets": [cursor, cursor + size]}
        entries.append((k, spec, q_s3_path, q_base + start, size, cursor))
        cursor += size

    added = 0
    for shard, names in sorted(bf16_vis_by_shard.items()):
        b_path = bf16_dir / shard
        b_h, b_base = read_header(b_path)
        for k in names:
            spec = b_h[k]
            if spec["dtype"] != "BF16":
                sys.exit(f"expected BF16 for {k}, got {spec['dtype']}")
            start, end = spec["data_offsets"]
            size = end - start
            new_header[k] = {"dtype": spec["dtype"], "shape": spec["shape"], "data_offsets": [cursor, cursor + size]}
            entries.append((k, spec, b_path, b_base + start, size, cursor))
            cursor += size
            added += 1

    out_dir.mkdir(parents=True, exist_ok=True)
    for item in sorted(quant_dir.iterdir()):
        if item.name in (SHARD3_NAME, INDEX_NAME):
            continue
        dest = out_dir / item.name
        if dest.exists() or dest.is_symlink():
            dest.unlink()
        os.symlink(item.resolve(), dest)

    out_s3 = out_dir / SHARD3_NAME
    tmp_s3 = out_dir / (SHARD3_NAME + ".tmp")
    hbytes = json.dumps(new_header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hbytes) % 8)) % 8
    hbytes += b" " * pad

    with open(tmp_s3, "wb") as out_f:
        out_f.write(struct.pack("<Q", len(hbytes)))
        out_f.write(hbytes)
        open_src: dict[Path, object] = {}
        try:
            for _, _, src_path, src_off, size, _ in entries:
                sf = open_src.get(src_path)
                if sf is None:
                    sf = open(src_path, "rb")
                    open_src[src_path] = sf
                sf.seek(src_off)
                rem = size
                while rem > 0:
                    chunk = sf.read(min(8 << 20, rem))
                    if not chunk:
                        sys.exit(f"unexpected EOF reading {src_path}")
                    out_f.write(chunk)
                    rem -= len(chunk)
        finally:
            for sf in open_src.values():
                sf.close()
    tmp_s3.replace(out_s3)

    new_wm = {k: v for k, v in q_wm.items() if not k.startswith(VISUAL_PREFIX)}
    for shard, names in bf16_vis_by_shard.items():
        for k in names:
            new_wm[k] = SHARD3_NAME
    out_idx = dict(q_idx)
    out_idx["weight_map"] = new_wm
    if "metadata" in out_idx and isinstance(out_idx["metadata"], dict):
        # Keep metadata consistent only if unchanged; exact total_size is updated below.
        old_s3_size = q_s3_path.stat().st_size
        new_s3_size = out_s3.stat().st_size
        if "total_size" in out_idx["metadata"]:
            out_idx["metadata"]["total_size"] = out_idx["metadata"]["total_size"] - old_s3_size + new_s3_size
    (out_dir / INDEX_NAME).write_text(json.dumps(out_idx, indent=2) + "\n", encoding="utf-8")

    print(
        f"spliced {out_s3}: kept {len(keep_names)}, dropped {dropped} EXL3 visual, "
        f"added {added} BF16 visual -> {len(keep_names) + added} tensors ({len(new_wm)} total in index)"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quant-dir", type=Path, required=True, help="Downloaded HF v2/v1 checkpoint directory")
    ap.add_argument("--bf16-dir", type=Path, required=True, help="Directory with BF16 index and vision shards")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output serving directory")
    args = ap.parse_args()
    splice(args.quant_dir.resolve(), args.bf16_dir.resolve(), args.out_dir.resolve())


if __name__ == "__main__":
    main()
