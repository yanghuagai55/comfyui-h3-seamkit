# -*- coding: utf-8 -*-
# SPDX-License-Identifier: GPL-3.0-or-later
"""Track B: Offline MiniMax-H3 Quantization Converter (`W4A8` / `W6A8` / Mixed `ConvRot-W4A4`).

Converts an existing MiniMax-H3 `.safetensors` checkpoint (BF16 or INT8-ConvRot) into a
100% ComfyUI-native mixed-precision `.safetensors` checkpoint that loads directly in standard
`UNETLoader` and runs through `MiniMaxH3ChunkedSageAttentionPatch` (`quant_fast_path="auto"`).

Presets:
  * `w4a8_all`              All 200 DiT linears -> `asym_w4a8_int8` (~10.9 GB, -8.5 GB RAM, cos~0.997)
  * `w6a8_all`              All 200 DiT linears -> `w6a8_int8`      (~15.6 GB, -3.8 GB RAM, cos~0.9997)
  * `hybrid_int8_w4a4_mid`  Keep Attention + edge blocks in INT8; middle MLP -> `convrot_w4a4` (~15.2 GB, MLP 2.0-2.5x)
  * `hybrid_w4a8_w4a4_mid`  Attention + edge blocks -> `asym_w4a8_int8`; middle MLP -> `convrot_w4a4` (~10.2 GB, -9.2 GB RAM + MLP 2.0-2.5x)

Note: Converting from a BF16 source avoids double-quantization error. Converting from an
existing INT8-ConvRot source is supported for local experimentation when BF16 is unavailable.

Example (Git Bash, using ComfyUI Python env):
    /d/comfyui/comfyenv/python.exe tools/convert_h3_quant.py \
        --input  /d/comfyui/ComfyUI/models/unet/your_h3_model.safetensors \
        --output /d/comfyui/ComfyUI/models/unet/your_h3_hybrid_w4a8_w4a4.safetensors \
        --preset hybrid_w4a8_w4a4_mid --edge-blocks 6
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import re
import sys
import time

import torch

_BLOCK_LINEAR_RE = re.compile(
    r"^(?P<prefix>(?:model\.diffusion_model\.|diffusion_model\.)?)blocks\.(?P<idx>\d+)\.(?P<sublayer>attn\.qkv_proj|attn\.out_proj|mlp\.fc1|mlp\.fc2)\.weight$"
)

PRESETS = (
    "w4a8_all",
    "w6a8_all",
    "hybrid_int8_w4a4_mid",
    "hybrid_w4a8_w4a4_mid",
)


def decide_layer_format(
    block_idx: int,
    sublayer: str,
    num_blocks: int,
    preset: str,
    edge_blocks: int = 6,
) -> str | None:
    """Return target ComfyUI quant format (`asym_w4a8_int8` / `w6a8_int8` / `convrot_w4a4`), or `None` to keep original."""
    is_mlp = sublayer in ("mlp.fc1", "mlp.fc2")
    is_edge = (block_idx < edge_blocks) or (block_idx >= max(0, num_blocks - edge_blocks))
    if preset == "w4a8_all":
        return "asym_w4a8_int8"
    if preset == "w6a8_all":
        return "w6a8_int8"
    if preset == "hybrid_int8_w4a4_mid":
        return "convrot_w4a4" if (is_mlp and not is_edge) else None
    if preset == "hybrid_w4a8_w4a4_mid":
        if is_mlp and not is_edge:
            return "convrot_w4a4"
        return "asym_w4a8_int8"
    raise ValueError(f"Unknown preset: {preset}")


def _encode_comfy_quant(conf: dict) -> torch.Tensor:
    return torch.tensor(list(json.dumps(conf).encode("utf-8")), dtype=torch.uint8)


def _dequantize_source_layer(
    reader,
    base_name: str,
    layer_meta: dict | None,
    device: torch.device,
) -> torch.Tensor:
    """Load `base_name.weight` onto `device` as BF16 `[N, K]`, dequantizing INT8-ConvRot if needed."""
    from comfy_kitchen.tensor import QuantizedTensor, TensorWiseINT8Layout

    w = reader.get_tensor(f"{base_name}.weight").to(device)
    if w.dtype in (torch.bfloat16, torch.float16, torch.float32):
        return w.to(torch.bfloat16).contiguous()

    fmt = (layer_meta or {}).get("format", "")
    if w.dtype == torch.int8 and (fmt in ("", "int8_tensorwise")):
        ws = reader.get_tensor(f"{base_name}.weight_scale").to(device)
        convrot = bool((layer_meta or {}).get("convrot", True))
        cgs = int((layer_meta or {}).get("convrot_groupsize", 256))
        params = TensorWiseINT8Layout.Params(
            scale=ws,
            orig_dtype=torch.bfloat16,
            orig_shape=tuple(w.shape),
            convrot=convrot,
            convrot_groupsize=cgs,
        )
        return QuantizedTensor(w, "TensorWiseINT8Layout", params).dequantize().to(torch.bfloat16).contiguous()

    raise ValueError(f"Unsupported source weight dtype={w.dtype} format={fmt!r} for {base_name}")


def quantize_weight_to_state_dict(
    w_bf16: torch.Tensor,
    base_name: str,
    target_format: str,
    *,
    group_size: int = 16,
    convrot_groupsize: int = 256,
    scale_search: bool = True,
) -> tuple[dict[str, torch.Tensor], dict]:
    """Quantize `[N, K]` BF16 weight on CUDA into ComfyUI state_dict entries + metadata dict."""
    import comfy_kitchen as ck

    if target_format in ("asym_w4a8_int8", "w6a8_int8"):
        bits = 4 if target_format == "asym_w4a8_int8" else 6
        use_codebook = bits == 4
        qd, s_rel, s_ch, _corr, cb = ck.quantize_w4a8_int8_weight(
            w_bf16,
            group_size=group_size,
            convrot_groupsize=convrot_groupsize,
            symmetric=True,
            scale_dtype=torch.float8_e4m3fn,
            codebook=use_codebook,
            bits=bits,
            scale_search=scale_search,
        )
        conf = {
            "format": target_format,
            "orig_dtype": "torch.bfloat16",
            "group_size": int(group_size),
            "convrot_groupsize": int(convrot_groupsize),
        }
        entries = {
            f"{base_name}.weight": qd.cpu().contiguous(),
            f"{base_name}.weight_s_rel": s_rel.cpu().contiguous(),
            f"{base_name}.weight_s_channel": s_ch.cpu().contiguous(),
            f"{base_name}.comfy_quant": _encode_comfy_quant(conf),
        }
        if cb is not None:
            entries[f"{base_name}.weight_codebook"] = cb.cpu().contiguous()
        return entries, conf

    if target_format == "convrot_w4a4":
        qw, ws = ck.quantize_convrot_w4a4_weight(
            w_bf16,
            convrot_groupsize=convrot_groupsize,
            quant_group_size=64,
        )
        conf = {
            "format": "convrot_w4a4",
            "orig_dtype": "torch.bfloat16",
            "convrot_groupsize": int(convrot_groupsize),
            "linear_dtype": "int4",
        }
        entries = {
            f"{base_name}.weight": qw.cpu().contiguous(),
            f"{base_name}.weight_scale": ws.cpu().contiguous(),
            f"{base_name}.comfy_quant": _encode_comfy_quant(conf),
        }
        return entries, conf

    raise ValueError(f"Unsupported target_format: {target_format}")


def convert_checkpoint(
    input_path: str,
    output_path: str,
    *,
    preset: str = "hybrid_w4a8_w4a4_mid",
    edge_blocks: int = 6,
    scale_search: bool = True,
    dry_run: bool = False,
) -> dict:
    from safetensors import safe_open
    from safetensors.torch import save_file

    if preset not in PRESETS:
        raise ValueError(f"preset must be one of {PRESETS}, got {preset!r}")

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()

    with safe_open(input_path, framework="pt", device="cpu") as f:
        all_keys = list(f.keys())
        src_meta = dict(f.metadata() or {})
        src_qmeta = json.loads(src_meta.get("_quantization_metadata", "{}") or "{}")
        src_layers_meta = dict(src_qmeta.get("layers", {}) or {})

        # Discover block count and target conversion map
        targets: dict[str, tuple[int, str, str]] = {}
        max_blk = -1
        for k in all_keys:
            m = _BLOCK_LINEAR_RE.match(k)
            if m:
                max_blk = max(max_blk, int(m.group("idx")))
        num_blocks = max_blk + 1
        if num_blocks <= 0:
            raise RuntimeError(f"No MiniMax-H3 blocks.*.weight tensors found in {input_path}")

        for k in all_keys:
            m = _BLOCK_LINEAR_RE.match(k)
            if not m:
                continue
            bidx = int(m.group("idx"))
            sub = m.group("sublayer")
            base_name = k[: -len(".weight")]
            tgt = decide_layer_format(bidx, sub, num_blocks, preset, edge_blocks=edge_blocks)
            if tgt is not None:
                targets[base_name] = (bidx, sub, tgt)

        # Estimate output byte size
        est_bytes = 0
        counts: dict[str, int] = {}
        consumed_keys: set[str] = set()
        for base_name, (_, _, tgt) in targets.items():
            counts[tgt] = counts.get(tgt, 0) + 1
            shape = f.get_slice(f"{base_name}.weight").get_shape()
            n_out, k_in = int(shape[0]), int(shape[1])
            if tgt == "asym_w4a8_int8":
                est_bytes += (n_out * k_in // 2) + (n_out * (k_in // 16)) + (n_out * 4) + 64
            elif tgt == "w6a8_int8":
                est_bytes += (n_out * k_in * 3 // 4) + (n_out * (k_in // 16)) + (n_out * 4)
            elif tgt == "convrot_w4a4":
                est_bytes += (n_out * k_in // 2) + (n_out * (k_in // 64) * 2)
            for suf in (".weight", ".weight_scale", ".weight_s_rel", ".weight_s_channel", ".weight_codebook", ".comfy_quant"):
                consumed_keys.add(base_name + suf)

        for k in all_keys:
            if k in consumed_keys:
                continue
            sl = f.get_slice(k)
            numel = 1
            for d in sl.get_shape():
                numel *= int(d)
            dt_str = str(sl.get_dtype())
            bpe = 4 if "32" in dt_str else (2 if "16" in dt_str else 1)
            est_bytes += numel * bpe

        summary = {
            "num_blocks": num_blocks,
            "preset": preset,
            "edge_blocks": edge_blocks,
            "converted_counts": counts,
            "kept_linear_layers": (num_blocks * 4) - len(targets),
            "estimated_gb": round(est_bytes / (1024 ** 3), 2),
        }
        print(
            f"[convert_h3_quant] {os.path.basename(input_path)} | blocks={num_blocks} preset={preset} "
            f"edge={edge_blocks} | convert={counts} kept={summary['kept_linear_layers']} "
            f"| est_size={summary['estimated_gb']:.2f} GiB",
            flush=True,
        )
        if dry_run:
            return summary

        if dev.type != "cuda":
            raise RuntimeError("CUDA GPU is required for comfy_kitchen W4A8/W4A4 quantization.")

        out_tensors: dict[str, torch.Tensor] = {}
        new_layers_meta = dict(src_layers_meta)

        # Copy non-converted tensors straight through
        for k in all_keys:
            if k not in consumed_keys:
                out_tensors[k] = f.get_tensor(k)

        # Stream-convert target layers one by one on GPU (< 2 GB peak VRAM)
        sorted_targets = sorted(targets.items(), key=lambda kv: (kv[1][0], kv[1][1]))
        total_t = len(sorted_targets)
        for idx_i, (base_name, (bidx, sub, tgt)) in enumerate(sorted_targets, 1):
            layer_meta = src_layers_meta.get(base_name)
            w_bf16 = _dequantize_source_layer(f, base_name, layer_meta, dev)
            entries, conf = quantize_weight_to_state_dict(
                w_bf16, base_name, tgt, scale_search=scale_search
            )
            out_tensors.update(entries)
            new_layers_meta[base_name] = conf
            del w_bf16
            if idx_i % 20 == 0 or idx_i == total_t:
                torch.cuda.empty_cache()
                gc.collect()
                print(
                    f"  [{idx_i:3d}/{total_t}] blocks.{bidx}.{sub} -> {tgt} ({time.time() - t0:.1f}s)",
                    flush=True,
                )

    out_meta = dict(src_meta)
    out_meta["_quantization_metadata"] = json.dumps(
        {"format_version": src_qmeta.get("format_version", "1.0"), "layers": new_layers_meta}
    )
    out_meta["seamkit.quant_preset"] = preset
    out_meta["seamkit.quant_edge_blocks"] = str(edge_blocks)

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    print(f"[convert_h3_quant] Writing {output_path} ...", flush=True)
    save_file(out_tensors, output_path, metadata=out_meta)
    actual_gb = os.path.getsize(output_path) / (1024 ** 3)
    summary["actual_gb"] = round(actual_gb, 2)
    summary["elapsed_s"] = round(time.time() - t0, 1)
    print(
        f"[convert_h3_quant] DONE in {summary['elapsed_s']:.1f}s | {actual_gb:.2f} GiB -> {output_path}",
        flush=True,
    )
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description="Convert MiniMax-H3 safetensors to ComfyUI W4A8/W6A8/hybrid-W4A4.")
    ap.add_argument("--input", required=True, help="Source H3 .safetensors path (BF16 or INT8-ConvRot)")
    ap.add_argument("--output", required=True, help="Destination .safetensors path")
    ap.add_argument("--preset", choices=PRESETS, default="hybrid_w4a8_w4a4_mid")
    ap.add_argument("--edge-blocks", type=int, default=6, help="Protected front & tail blocks kept out of W4A4 (default 6)")
    ap.add_argument("--no-scale-search", action="store_true", help="Disable W4A8 scale_search (faster convert, slightly lower accuracy)")
    ap.add_argument("--dry-run", action="store_true", help="Print conversion plan & size estimate without writing")
    args = ap.parse_args(argv)
    convert_checkpoint(
        args.input,
        args.output,
        preset=args.preset,
        edge_blocks=args.edge_blocks,
        scale_search=not args.no_scale_search,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
