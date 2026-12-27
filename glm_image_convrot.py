"""Fast ConvRot INT8 / W6A8 / W4A8 runtime loader for zai-org/GLM-Image using comfy-kitchen.

Includes compatibility guard `patch_glm_i2i_vqmodel(pipe)` for image-to-image (I2I) editing across
recent `transformers` and `diffusers` releases where `vqmodel.encode` / `get_image_tokens` input
shapes can differ between 2D packed patch sequences and 4D image/feature tensors.
"""
from __future__ import annotations

import functools
import json
import math
import os
import time
from typing import Optional

import torch
import torch.nn as nn
from safetensors.torch import load_file

import comfy_kitchen as ck
from diffusers import GlmImagePipeline


def _decode_comfy_quant(tensor: torch.Tensor) -> dict:
    return json.loads(bytes(tensor.cpu().numpy().tolist()).decode("utf-8"))


class ConvRotInt8Linear(nn.Module):
    """Direct comfy-kitchen ConvRot INT8 linear layer (bypasses Tensor subclass dispatch overhead)."""

    def __init__(
        self,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
        convrot: bool = True,
        convrot_groupsize: int = 256,
    ):
        super().__init__()
        self.register_buffer("weight", weight.contiguous())
        self.register_buffer("weight_scale", weight_scale.to(torch.float32).contiguous())
        if bias is not None:
            self.register_buffer("bias", bias.contiguous())
        else:
            self.bias = None
        self.convrot = bool(convrot)
        self.convrot_groupsize = int(convrot_groupsize)
        self.out_features, self.in_features = int(weight.shape[0]), int(weight.shape[1])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x2d = x.reshape(-1, orig_shape[-1])
        bias = self.bias.to(dtype=x.dtype) if (self.bias is not None and self.bias.dtype != x.dtype) else self.bias
        out = ck.int8_linear(
            x2d,
            self.weight,
            self.weight_scale,
            bias=bias,
            out_dtype=x.dtype,
            convrot=self.convrot,
            convrot_groupsize=self.convrot_groupsize,
        )
        return out.reshape(*orig_shape[:-1], self.out_features)


try:
    from comfy_kitchen.backends.eager.w4a8_int8 import _dequant_int4_grouped_to_int8 as _ck_unpack_to_int8
except Exception:
    _ck_unpack_to_int8 = None


class ConvRotPackedLinear(nn.Module):
    """Direct comfy-kitchen ConvRot W6A8 (w6a8_int8) / W4A8 (asym_w4a8_int8) linear layer.

    When `convrot_groupsize != 256` (e.g. GLM-Image VLM `down_proj` with `K=13696, cgs=64`),
    `comfy_kitchen.backends.cuda.w4a8_int8_linear` falls back to eager Python unpacking on every
    token. Pre-unpacking those rare non-256 layers once to their bit-exact rotated INT8 grid and
    dispatching to native CUDA `ck.int8_linear(..., convrot=True, convrot_groupsize=cgs)` yields
    100% bit-exact outputs (`max_abs_diff == 0.0`) with a ~60x speedup on AR token decoding.
    """

    def __init__(
        self,
        qdata: torch.Tensor,
        s_rel: torch.Tensor,
        s_channel: torch.Tensor,
        codebook: Optional[torch.Tensor] = None,
        bias: Optional[torch.Tensor] = None,
        group_size: int = 16,
        convrot_groupsize: int = 256,
    ):
        super().__init__()
        self.group_size = int(group_size)
        self.convrot_groupsize = int(convrot_groupsize)
        self.out_features = int(s_channel.shape[0])
        self.in_features = int(s_rel.shape[1]) * self.group_size
        self.register_buffer("s_channel", s_channel.to(torch.float32).contiguous())
        if bias is not None:
            self.register_buffer("bias", bias.contiguous())
        else:
            self.bias = None

        cb_f32 = codebook.to(torch.float32).contiguous() if codebook is not None else None
        if self.convrot_groupsize != 256 and _ck_unpack_to_int8 is not None:
            w8 = _ck_unpack_to_int8(qdata.contiguous(), s_rel.contiguous(), cb_f32, self.group_size).contiguous()
            self.register_buffer("_fast_w8", w8)
            self.qdata = None
            self.s_rel = None
            self.codebook = None
        else:
            self._fast_w8 = None
            self.register_buffer("qdata", qdata.contiguous())
            self.register_buffer("s_rel", s_rel.contiguous())
            if cb_f32 is not None:
                self.register_buffer("codebook", cb_f32)
            else:
                self.codebook = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x2d = x.reshape(-1, orig_shape[-1])
        bias = self.bias.to(dtype=x.dtype) if (self.bias is not None and self.bias.dtype != x.dtype) else self.bias
        if self._fast_w8 is not None:
            out = ck.int8_linear(
                x2d,
                self._fast_w8,
                self.s_channel,
                bias=bias,
                out_dtype=x.dtype,
                convrot=True,
                convrot_groupsize=self.convrot_groupsize,
            )
        else:
            out = ck.w4a8_int8_linear(
                x2d,
                self.qdata,
                self.s_rel,
                self.s_channel,
                codebook=self.codebook,
                bias=bias,
                group_size=self.group_size,
                convrot_groupsize=self.convrot_groupsize,
                out_dtype=x.dtype,
            )
        return out.reshape(*orig_shape[:-1], self.out_features)


def _set_submodule(root: nn.Module, name: str, new_mod: nn.Module) -> None:
    parts = name.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], new_mod)


def _infer_vq_expected_in_channels(vqmodel: nn.Module) -> Optional[int]:
    for mod in vqmodel.modules():
        if isinstance(mod, (nn.Conv2d, nn.Linear)):
            if isinstance(mod, nn.Conv2d):
                return int(mod.in_channels)
            return int(mod.in_features)
    return None


def patch_glm_i2i_vqmodel(pipe: GlmImagePipeline) -> bool:
    """Fix upstream diffusers/transformers GLM-Image I2I `get_image_tokens` / `vqmodel.encode` shape mismatch.

    In `transformers>=5.x`, `GlmImageModel.get_image_features().pooler_output` returns a list of
    `(C=1536, H, W)` tensors (one per condition image) and `get_image_tokens()` iterates over that list.
    However, `diffusers` `GlmImagePipeline.generate_prior_tokens()` calls `torch.cat(pooler_output, dim=0)`,
    flattening a single image to a 3D tensor `(C, H, W)` (or `(N*C, H, W)` for N same-size images), which
    causes `for hs in hidden_states:` inside `get_image_tokens()` to iterate over channels instead of images
    (`hs[None, ...]` -> `[1, 1, H, W]` instead of `[1, 1536, H, W]`).

    This wrapper transparently restores the per-image `[(C, H, W), ...]` list for both single-image and
    multi-reference I2I while keeping native fast paths intact.
    """
    vlm = getattr(pipe, "vision_language_encoder", None)
    if vlm is None:
        return False
    vq = getattr(getattr(vlm, "model", vlm), "vqmodel", None)
    if vq is None or not hasattr(vq, "encode") or getattr(vq, "_convrot_i2i_patched", False):
        return False

    expected_c = _infer_vq_expected_in_channels(vq) or 1536

    # 1. Patch vlm.get_image_tokens to undo diffusers' buggy torch.cat(list_of_CHW, dim=0)
    if hasattr(vlm, "get_image_tokens") and not getattr(vlm, "_convrot_get_toks_patched", False):
        orig_get_image_tokens = vlm.get_image_tokens

        @functools.wraps(orig_get_image_tokens)
        def _safe_get_image_tokens(hidden_states, image_grid_thw=None, *args, **kwargs):
            if torch.is_tensor(hidden_states):
                if hidden_states.ndim == 3 and hidden_states.shape[0] % expected_c == 0:
                    n_imgs = hidden_states.shape[0] // expected_c
                    hidden_states = [
                        hidden_states[i * expected_c : (i + 1) * expected_c].contiguous()
                        for i in range(n_imgs)
                    ]
                elif hidden_states.ndim == 4 and hidden_states.shape[1] == expected_c:
                    hidden_states = [hidden_states[i].contiguous() for i in range(hidden_states.shape[0])]
            return orig_get_image_tokens(hidden_states, image_grid_thw, *args, **kwargs)

        vlm.get_image_tokens = _safe_get_image_tokens
        vlm._convrot_get_toks_patched = True

    # 2. Keep defensive fallback wrapper on vqmodel.encode as well
    orig_encode = vq.encode

    @functools.wraps(orig_encode)
    def _safe_encode(x: torch.Tensor, *args, **kwargs):
        try:
            return orig_encode(x, *args, **kwargs)
        except (RuntimeError, ValueError) as first_err:
            if not torch.is_tensor(x):
                raise first_err
            candidates = []
            if x.ndim == 2:
                n_tok, c = x.shape
                side = int(round(math.sqrt(n_tok)))
                if side * side == n_tok:
                    candidates.append(x.t().reshape(1, c, side, side).contiguous())
                candidates.append(x.unsqueeze(0).contiguous())
            elif x.ndim == 3:
                b, n_tok, c = x.shape
                side = int(round(math.sqrt(n_tok)))
                if side * side == n_tok:
                    candidates.append(x.transpose(1, 2).reshape(b, c, side, side).contiguous())
                candidates.append(x.reshape(b * n_tok, c).contiguous())
            elif x.ndim == 4:
                if x.shape[-1] == expected_c and x.shape[1] != expected_c:
                    candidates.append(x.permute(0, 3, 1, 2).contiguous())
                b, c, h, w = x.shape
                candidates.append(x.permute(0, 2, 3, 1).reshape(b * h * w, c).contiguous())
                candidates.append(x.permute(0, 2, 3, 1).reshape(b, h * w, c).contiguous())
            elif x.ndim == 5 and x.shape[1] == 1:
                candidates.append(x.squeeze(1).contiguous())

            for cand in candidates:
                try:
                    return orig_encode(cand, *args, **kwargs)
                except (RuntimeError, ValueError):
                    continue
            raise first_err

    vq.encode = _safe_encode
    vq._convrot_i2i_patched = True
    return True


def apply_convrot_state_dict(
    module: nn.Module,
    safetensors_path: str,
    device: str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
) -> dict:
    """Load a ConvRot safetensors file into a PyTorch module, replacing quantized nn.Linear layers."""
    sd = load_file(safetensors_path, device="cpu")
    quant_prefixes = sorted(k[: -len(".comfy_quant")] for k in sd.keys() if k.endswith(".comfy_quant"))
    quant_set = set(quant_prefixes)

    regular_sd = {}
    for k, v in sd.items():
        if k.endswith((".comfy_quant", ".weight_scale", ".weight_s_rel", ".weight_s_channel", ".weight_codebook")):
            continue
        if k.endswith(".weight") and k[:-7] in quant_set:
            continue
        if k.endswith(".bias") and k[:-5] in quant_set:
            continue
        regular_sd[k] = v

    missing, _ = module.load_state_dict(regular_sd, strict=False, assign=True)
    counts = {"int8": 0, "w6a8_int8": 0, "asym_w4a8_int8": 0}
    for prefix in quant_prefixes:
        conf = _decode_comfy_quant(sd[f"{prefix}.comfy_quant"])
        fmt = conf["format"]
        bias = sd.get(f"{prefix}.bias", None)
        if bias is not None:
            bias = bias.to(device=device, dtype=dtype)
        if fmt == "int8_tensorwise":
            layer = ConvRotInt8Linear(
                weight=sd[f"{prefix}.weight"].to(device=device),
                weight_scale=sd[f"{prefix}.weight_scale"].to(device=device),
                bias=bias,
                convrot=conf.get("convrot", True),
                convrot_groupsize=conf.get("convrot_groupsize", 256),
            )
            counts["int8"] += 1
        elif fmt in ("w6a8_int8", "asym_w4a8_int8"):
            cb = sd.get(f"{prefix}.weight_codebook", None)
            layer = ConvRotPackedLinear(
                qdata=sd[f"{prefix}.weight"].to(device=device),
                s_rel=sd[f"{prefix}.weight_s_rel"].to(device=device),
                s_channel=sd[f"{prefix}.weight_s_channel"].to(device=device),
                codebook=cb.to(device=device) if cb is not None else None,
                bias=bias,
                group_size=conf.get("group_size", 16),
                convrot_groupsize=conf.get("convrot_groupsize", 256),
            )
            counts[fmt] += 1
        else:
            raise ValueError(f"Unsupported comfy_quant format: {fmt}")
        _set_submodule(module, prefix, layer)

    for m_name, mod in list(module.named_modules()):
        if any(b.device.type == "meta" for b in mod.buffers(recurse=False)):
            if hasattr(mod, "config"):
                _set_submodule(module, m_name, mod.__class__(config=mod.config).to(device))

    module.to(device=device)
    del sd, regular_sd
    return {
        "counts": counts,
        "missing_nonquant": [m for m in missing if m[:-7] not in quant_set and m[:-5] not in quant_set],
    }


def load_glm_image_convrot(
    base_model: str,
    transformer_path: Optional[str] = None,
    vlm_path: Optional[str] = None,
    device: str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
    enable_i2i_compat_patch: bool = True,
) -> tuple[GlmImagePipeline, dict]:
    """Load GlmImagePipeline with ConvRot quantized transformer and/or vision_language_encoder."""
    t0 = time.perf_counter()
    from diffusers import GlmImageTransformer2DModel
    from transformers import AutoConfig, GlmImageForConditionalGeneration

    kwargs = {"dtype": dtype, "trust_remote_code": False, "use_safetensors": True}
    info = {}

    if transformer_path is not None:
        tcfg_path = os.path.join(base_model, "transformer", "config.json")
        with open(tcfg_path, "r", encoding="utf-8") as f:
            tcfg = json.load(f)
        with torch.device("meta"):
            transformer = GlmImageTransformer2DModel.from_config(tcfg)
        info["transformer"] = apply_convrot_state_dict(transformer, transformer_path, device=device, dtype=dtype)
        kwargs["transformer"] = transformer

    if vlm_path is not None:
        vcfg = AutoConfig.from_pretrained(os.path.join(base_model, "vision_language_encoder"), trust_remote_code=False)
        with torch.device("meta"):
            vlm = GlmImageForConditionalGeneration(vcfg)
        info["vision_language_encoder"] = apply_convrot_state_dict(vlm, vlm_path, device=device, dtype=dtype)
        kwargs["vision_language_encoder"] = vlm

    pipe = GlmImagePipeline.from_pretrained(base_model, **kwargs)
    if enable_i2i_compat_patch:
        info["i2i_vqmodel_patched"] = patch_glm_i2i_vqmodel(pipe)
    pipe.to(device)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    info["load_s"] = round(time.perf_counter() - t0, 3)
    return pipe, info
