"""ComfyUI custom nodes for zai-org/GLM-Image & SUSSYEATING/GLM-Image-ConvRot (INT8, INT6, INT4 & BF16).

Uses ComfyUI's native DynamicVRAM memory management (`CoreModelPatcher` / `ModelPatcherDynamic` +
`QuantizedTensor` weight streaming + `comfy.model_management.load_models_gpu`) — no manual VRAM
offload dropdowns and no monkey-patching of `unload_all_models`!

Provides dedicated nodes for every GLM-Image modality plus full GlmImagePipeline + AR VLM settings:
  - GLMImageModelLoader: Loads ConvRot DiT + VLM (or BF16) as ComfyUI-native DynamicVRAM patchers
    with minimal ~1.68 GB support download (ByT5 + VAE + configs) and offline reuse.
  - GLMImageTextToImage: Dedicated Text-to-Image & dense typography / infographic generation.
  - GLMImageEdit: Dedicated Image-to-Image editing (with `use_original_size` toggle, default True).
  - GLMImageMultiReference: Dedicated multi-image / multi-subject consistency & style transfer.
  - GLMImagePriorGenerate: Standalone 9B AR VLM prior token generator for fast DiT sweeps.
  - GLMImageReferenceStack: Chainable up to 6 condition images per node.
  - GLMImageGenerate: Universal all-in-one T2I / I2I / Multi-Reference node.
"""
from __future__ import annotations

import contextlib
import json
import logging
import os
from typing import Any, Iterable, List, Optional, Tuple

import numpy as np
from PIL import Image
import torch

import comfy.model_management as mm
import comfy.utils
import folder_paths

from . import glm_image_convrot as gic
from .model_patcher import (
    GLMComponentPatcher,
    apply_convrot_for_comfy,
    enable_comfy_weight_streaming,
)

LOG = logging.getLogger("ComfyUI-GLM-Image")

NONE_OPTION = "none (use base BF16)"
ALLOWED_BASE_REPOS = ("zai-org/GLM-Image",)
_BLOCKED_BASE_EXTENSIONS = (".py", ".pyc", ".pyo", ".so", ".pyd", ".dll")
_ALLOWED_DIFFUSERS_LIBS = {"diffusers", "transformers", None}
DTYPE_MAP = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}

# Preserve extra_model_paths.yaml entries while registering dedicated `models/glm_image`
_GLM_MODEL_DIR = os.path.join(folder_paths.models_dir, "glm_image")
os.makedirs(_GLM_MODEL_DIR, exist_ok=True)
if "glm_image" not in folder_paths.folder_names_and_paths:
    folder_paths.add_model_folder_path("glm_image", _GLM_MODEL_DIR)


def _get_folder_roots(folder_keys: Tuple[str, ...]) -> List[str]:
    """Return normalized absolute folder paths for `folder_keys` (supports ComfyUI legacy aliases like unet/clip)."""
    roots: List[str] = []
    seen = set()
    for fk in folder_keys:
        try:
            paths = folder_paths.get_folder_paths(fk)
        except Exception:
            paths = []
        for p in paths:
            ap = os.path.abspath(str(p))
            key = os.path.normcase(ap)
            if key not in seen:
                seen.add(key)
                roots.append(ap)
    if "glm_image" in folder_keys:
        ap = os.path.abspath(_GLM_MODEL_DIR)
        key = os.path.normcase(ap)
        if key not in seen:
            roots.append(ap)
    return roots


def _assert_safe_relative_name(value: str) -> str:
    """Reject empty, non-string, NUL, drive/UNC, absolute, or `..` inputs BEFORE touching the filesystem."""
    if not isinstance(value, str):
        raise ValueError("Invalid model path.")
    s = value.strip()
    if not s or "\0" in s or ":" in s:
        raise ValueError("Invalid model path.")
    if s.startswith(("/", "\\")):
        raise ValueError("Invalid model path.")
    parts = s.replace("\\", "/").split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise ValueError("Invalid model path.")
    return s


def _is_under_roots(path: str, roots: List[str]) -> bool:
    """Lexical containment check (no filesystem access): works with symlinks, junctions, and mapped drives."""
    if not isinstance(path, str) or not path or "\0" in path:
        return False
    p_abs = os.path.normcase(os.path.abspath(path))
    for root in roots:
        r_abs = os.path.normcase(os.path.abspath(str(root)))
        try:
            if p_abs != r_abs and os.path.commonpath([r_abs, p_abs]) == r_abs:
                return True
        except ValueError:
            continue
    return False


def _check_config_dict_safe(node: Any, attn: bool = False) -> None:
    """Recursively reject `auto_map` and path-like custom `attn_implementation` entries in any JSON config."""
    if isinstance(node, dict):
        for k, v in node.items():
            ks = str(k)
            if ks == "auto_map":
                raise ValueError("auto_map is not permitted in GLM-Image config.json.")
            _check_config_dict_safe(v, attn or ("attn_implementation" in ks))
    elif isinstance(node, list):
        for v in node:
            _check_config_dict_safe(v, attn)
    elif attn and isinstance(node, str) and ("/" in node or "\\" in node):
        raise ValueError("Custom attention implementation paths are not permitted.")


def _list_glm_base_models() -> List[str]:
    """Fixed official Hugging Face allowlist plus local base folders strictly inside ComfyUI/models/glm_image/."""
    opts: List[str] = list(ALLOWED_BASE_REPOS)
    seen = set(opts)
    for root in _get_folder_roots(("glm_image",)):
        if not os.path.isdir(root):
            continue
        try:
            entries = sorted(os.listdir(root))
        except OSError:
            continue
        for entry in entries:
            if entry.startswith("."):
                continue
            cand = os.path.join(root, entry)
            if not _is_under_roots(cand, [root]):
                continue
            if os.path.isdir(cand) and os.path.isfile(os.path.join(cand, "model_index.json")):
                if entry not in seen:
                    seen.add(entry)
                    opts.append(entry)
    return opts


def _validate_glm_base_dir(base_dir: str) -> str:
    """Verify `base_dir` is strictly inside registered `glm_image` model folders and ships no custom code."""
    roots = _get_folder_roots(("glm_image",))
    if not _is_under_roots(base_dir, roots) or not os.path.isdir(base_dir):
        raise ValueError("Invalid GLM-Image base model directory.")

    abs_base = os.path.abspath(base_dir)
    idx_path = os.path.join(abs_base, "model_index.json")
    if not _is_under_roots(idx_path, [abs_base]) or not os.path.isfile(idx_path):
        raise ValueError("Invalid GLM-Image base model directory.")

    with open(idx_path, "r", encoding="utf-8") as f:
        index = json.load(f)
    if not isinstance(index, dict):
        raise ValueError("Invalid GLM-Image model_index.json.")
    if index.get("_class_name") != "GlmImagePipeline":
        raise ValueError("Unsupported GLM-Image pipeline class in model_index.json.")
    if "custom_pipeline" in index:
        raise ValueError("Custom pipelines are not permitted in GLM-Image base_model.")

    for k, v in index.items():
        if k.startswith("_"):
            continue
        if isinstance(v, list) and len(v) == 2:
            lib = v[0]
            if lib not in _ALLOWED_DIFFUSERS_LIBS:
                raise ValueError(f"Unsupported pipeline component library in model_index.json: {lib!r}")

    # Follow user-placed links with cycle protection so linked subfolders are also scanned for code/auto_map
    visited_real = set()
    for cur_root, dirs, files in os.walk(abs_base, followlinks=True):
        cur_real = os.path.normcase(os.path.realpath(cur_root))
        if cur_real in visited_real:
            dirs[:] = []
            continue
        visited_real.add(cur_real)
        if not _is_under_roots(cur_root, roots):
            raise ValueError("Invalid GLM-Image base model directory.")
        for fn in files:
            fpath = os.path.join(cur_root, fn)
            low = fn.lower()
            if low.endswith(_BLOCKED_BASE_EXTENSIONS):
                raise ValueError("Code files are not permitted inside GLM-Image base_model directory.")
            if low.endswith("config.json"):
                with open(fpath, "r", encoding="utf-8") as cf:
                    cfg = json.load(cf)
                _check_config_dict_safe(cfg)

    return abs_base


def _list_glm_safetensors(role_hint: str) -> List[str]:
    found: List[str] = []
    seen = set()
    search_folders = ["glm_image"]
    if role_hint == "transformer":
        search_folders.extend(["diffusion_models", "unet"])
    else:
        search_folders.extend(["text_encoders", "clip"])

    for folder_key in search_folders:
        if folder_key not in folder_paths.folder_names_and_paths:
            continue
        try:
            files = folder_paths.get_filename_list(folder_key)
        except Exception:
            continue
        for fn in files:
            if not fn.lower().endswith(".safetensors"):
                continue
            low = fn.lower()
            if folder_key != "glm_image" and "glm" not in low:
                continue
            label = fn if folder_key == "glm_image" else f"{folder_key}/{fn}"
            if label not in seen:
                seen.add(label)
                found.append(label)

    def _rank(name: str) -> Tuple[int, str]:
        low = name.lower()
        if role_hint == "transformer" and "transformer" in low:
            return (0, low)
        if role_hint == "vlm" and "vlm" in low:
            return (0, low)
        return (1, low)

    found.sort(key=_rank)
    return found + [NONE_OPTION]


def _resolve_model_file(selection: str) -> Optional[str]:
    if not selection or selection == NONE_OPTION:
        return None
    clean = _assert_safe_relative_name(selection)
    if not clean.lower().endswith(".safetensors"):
        raise ValueError("Invalid GLM-Image checkpoint selection.")

    search_keys = ("glm_image", "diffusion_models", "unet", "text_encoders", "clip")
    for folder_key in search_keys:
        prefix = f"{folder_key}/"
        if clean.startswith(prefix):
            rel = _assert_safe_relative_name(clean[len(prefix) :])
            p = folder_paths.get_full_path(folder_key, rel)
            roots = _get_folder_roots((folder_key,))
            if p and _is_under_roots(p, roots) and os.path.isfile(p):
                return os.path.abspath(p)
            raise FileNotFoundError("GLM-Image checkpoint not found in registered ComfyUI model folders.")

    p = folder_paths.get_full_path("glm_image", clean)
    roots = _get_folder_roots(("glm_image",))
    if p and _is_under_roots(p, roots) and os.path.isfile(p):
        return os.path.abspath(p)
    raise FileNotFoundError("GLM-Image checkpoint not found in registered ComfyUI model folders.")


def _ensure_base_support(base_model_selection: str, need_bf16_dit: bool, need_bf16_vlm: bool) -> str:
    """Resolve `base_model_selection` strictly from ALLOWED_BASE_REPOS or a local subfolder under models/glm_image/."""
    if not isinstance(base_model_selection, str):
        raise ValueError("Invalid GLM-Image base_model selection.")
    sel = base_model_selection.strip() or ALLOWED_BASE_REPOS[0]

    # 1. Fixed official Hugging Face allowlist -> download support/base files into ComfyUI/models/glm_image/
    if sel in ALLOWED_BASE_REPOS:
        from huggingface_hub import snapshot_download

        safe_name = sel.replace("/", "__").replace(":", "_")
        subdir = "base_full" if (need_bf16_dit or need_bf16_vlm) else "base_support"
        local_dir = os.path.join(_GLM_MODEL_DIR, f"{safe_name}__{subdir}")

        ignore_patterns: List[str] = ["*.py", "*.bin", "*.bin.*", "*.pt", "*.pth", "*.ckpt", "*.pkl"]
        if not need_bf16_dit:
            ignore_patterns.extend(["transformer/*.safetensors*"])
        if not need_bf16_vlm:
            ignore_patterns.extend(["vision_language_encoder/*.safetensors*"])

        if not os.path.isfile(os.path.join(local_dir, "model_index.json")):
            LOG.info(
                "Downloading GLM-Image base files from %s -> %s (ignore=%s)",
                sel,
                local_dir,
                ignore_patterns,
            )
            snapshot_download(
                repo_id=sel,
                local_dir=local_dir,
                ignore_patterns=ignore_patterns,
            )
        return _validate_glm_base_dir(local_dir)

    # 2. Otherwise must be a safe relative folder name strictly inside registered models/glm_image/
    clean = _assert_safe_relative_name(sel)
    roots = _get_folder_roots(("glm_image",))
    for root in roots:
        cand = os.path.join(root, clean)
        if _is_under_roots(cand, [root]) and os.path.isdir(cand):
            return _validate_glm_base_dir(cand)

    raise ValueError(
        f"GLM-Image base_model must be one of {list(ALLOWED_BASE_REPOS)} or a local folder under ComfyUI/models/glm_image/."
    )


def _comfy_image_to_pils(img_tensor: torch.Tensor) -> List[Image.Image]:
    if not isinstance(img_tensor, torch.Tensor):
        raise TypeError("Expected an in-memory ComfyUI IMAGE tensor.")
    arr = (img_tensor.detach().cpu().clamp(0.0, 1.0).numpy() * 255.0).round().astype(np.uint8)
    if arr.ndim == 3:
        arr = arr[None, ...]
    return [Image.fromarray(arr[i, ..., :3], mode="RGB") for i in range(arr.shape[0])]


def _pils_to_comfy_image(images: List[Image.Image]) -> torch.Tensor:
    arrs = [np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0 for im in images]
    return torch.from_numpy(np.stack(arrs, axis=0))


def _round_mult32(val: int, lo: int = 512, hi: int = 2048) -> int:
    v = max(lo, min(hi, int(val)))
    return max(lo, ((v + 16) // 32) * 32)


def _parse_float_list(raw: str) -> Optional[List[float]]:
    s = (raw or "").strip()
    if not s:
        return None
    return [float(p.strip()) for p in s.replace("\n", ",").split(",") if p.strip()]


def _parse_int_list(raw: str) -> Optional[List[int]]:
    s = (raw or "").strip()
    if not s:
        return None
    return [int(round(float(p.strip()))) for p in s.replace("\n", ",").split(",") if p.strip()]


class GLMImageList:
    """Opaque in-memory handle for GLM-Image condition image stacks (cannot be forged via JSON API prompts)."""

    __slots__ = ("images",)

    def __init__(self, images: Iterable[Image.Image]):
        if isinstance(images, (str, bytes, bytearray, os.PathLike)):
            raise TypeError("GLM_IMAGE_LIST must contain in-memory PIL images.")
        validated: List[Image.Image] = []
        for im in images:
            if not isinstance(im, Image.Image):
                raise TypeError("GLM_IMAGE_LIST must contain only in-memory PIL.Image.Image objects.")
            validated.append(im)
        self.images: Tuple[Image.Image, ...] = tuple(validated)

    def __len__(self) -> int:
        return len(self.images)


def _validate_cond_images(cond_images: Optional[Any]) -> Optional[List[Image.Image]]:
    """Ensure condition images are strictly in-memory PIL.Image objects (rejecting strings, paths, URLs, etc.)."""
    if cond_images is None:
        return None
    if isinstance(cond_images, GLMImageList):
        return list(cond_images.images) if cond_images.images else None
    if not isinstance(cond_images, (list, tuple)):
        raise TypeError("Condition images must be a sequence of in-memory PIL images.")
    out: List[Image.Image] = []
    for im in cond_images:
        if not isinstance(im, Image.Image):
            raise TypeError(
                "Condition images must be in-memory PIL.Image.Image objects (strings, paths, and URLs are not allowed)."
            )
        out.append(im)
    return out if out else None


def _collect_condition_images(
    images_tuple: Tuple[Optional[torch.Tensor], ...],
    extra_images: Optional[GLMImageList] = None,
) -> Optional[List[Image.Image]]:
    out: List[Image.Image] = []
    for t in images_tuple:
        if t is not None:
            out.extend(_comfy_image_to_pils(t))
    if extra_images is not None:
        if not isinstance(extra_images, GLMImageList):
            raise TypeError("Invalid GLM_IMAGE_LIST handle; expected output from GLMImageReferenceStack.")
        for im in extra_images.images:
            if not isinstance(im, Image.Image):
                raise TypeError("GLM_IMAGE_LIST must contain only in-memory PIL.Image.Image objects.")
            out.append(im)
    return out if out else None


def _pad_embeds_match(a: torch.Tensor, b: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    la, lb = a.shape[1], b.shape[1]
    if la == lb:
        return a, b
    max_l = max(la, lb)
    if la < max_l:
        pad = torch.zeros((a.shape[0], max_l - la, a.shape[2]), device=a.device, dtype=a.dtype)
        a = torch.cat([pad, a], dim=1)
    if lb < max_l:
        pad = torch.zeros((b.shape[0], max_l - lb, b.shape[2]), device=b.device, dtype=b.dtype)
        b = torch.cat([pad, b], dim=1)
    return a, b


_EXEC_DEV_SUBCLASSES: dict[type, type] = {}


@contextlib.contextmanager
def _force_pipeline_execution_device(pipe, device: torch.device):
    """Ensure pipe._execution_device returns `device` even while DynamicVRAM keeps other components paged on CPU."""
    orig_cls = pipe.__class__
    sub_cls = _EXEC_DEV_SUBCLASSES.get(orig_cls)
    if sub_cls is None:
        class _ForcedExecDevicePipe(orig_cls):
            @property
            def _execution_device(self):
                return self._glm_forced_device

        _ForcedExecDevicePipe.__name__ = orig_cls.__name__
        _EXEC_DEV_SUBCLASSES[orig_cls] = _ForcedExecDevicePipe
        sub_cls = _ForcedExecDevicePipe

    pipe._glm_forced_device = device
    pipe.__class__ = sub_cls
    try:
        yield
    finally:
        pipe.__class__ = orig_cls
        if hasattr(pipe, "_glm_forced_device"):
            delattr(pipe, "_glm_forced_device")


def _comfy_offload_device():
    if hasattr(mm, "unet_offload_device"):
        return mm.unet_offload_device()
    return torch.device("cpu")


class GLMPriorBundle:
    """Opaque in-memory handle for GLM-Image AR VLM prior tokens (cannot be forged via JSON API prompts)."""

    __slots__ = ("prior_token_ids", "prior_token_image_ids", "source_image_grid_thw", "width", "height")

    def __init__(
        self,
        prior_token_ids: torch.Tensor,
        prior_token_image_ids: Optional[List[torch.Tensor]],
        source_image_grid_thw: Optional[List[torch.Tensor]],
        width: int,
        height: int,
    ):
        self.prior_token_ids = prior_token_ids
        self.prior_token_image_ids = prior_token_image_ids
        self.source_image_grid_thw = source_image_grid_thw
        self.width = int(width)
        self.height = int(height)


class GLMImageHandle:
    """Holds GlmImagePipeline whose 4 submodules are managed by native ComfyUI CoreModelPatchers."""

    def __init__(
        self,
        base_dir: str,
        transformer_path: Optional[str],
        vlm_path: Optional[str],
        dtype: torch.dtype,
        i2i_compat_patch: bool,
    ):
        self.base_dir = base_dir
        self.transformer_path = transformer_path
        self.vlm_path = vlm_path
        self.dtype = dtype
        self.i2i_compat_patch = i2i_compat_patch
        self.load_device = mm.get_torch_device()
        self.offload_device = _comfy_offload_device()
        self.pipe = None
        self.vlm_patcher = None
        self.text_patcher = None
        self.dit_patcher = None
        self.vae_patcher = None
        self.load_info: dict = {}

    def get_models(self):
        """Expose all 4 component patchers to ComfyUI's PromptModelTracker (DynamicVRAM prompt refs)."""
        return [
            p
            for p in (self.vlm_patcher, self.text_patcher, self.dit_patcher, self.vae_patcher)
            if p is not None
        ]

    def ensure_built(self):
        if self.pipe is not None:
            return self.pipe

        safe_base = _validate_glm_base_dir(self.base_dir)
        from diffusers import GlmImagePipeline, GlmImageTransformer2DModel
        from transformers import AutoConfig, GlmImageForConditionalGeneration

        kwargs: dict[str, Any] = {
            "dtype": self.dtype,
            "local_files_only": True,
            "trust_remote_code": False,
            "use_safetensors": True,
        }
        info: dict[str, Any] = {}

        if self.transformer_path is not None:
            tcfg_path = os.path.join(safe_base, "transformer", "config.json")
            with open(tcfg_path, "r", encoding="utf-8") as f:
                tcfg = json.load(f)
            with torch.device("meta"):
                transformer = GlmImageTransformer2DModel.from_config(tcfg)
            info["transformer"] = apply_convrot_for_comfy(
                transformer, self.transformer_path, self.dtype, gic.apply_convrot_state_dict
            )
            kwargs["transformer"] = transformer

        if self.vlm_path is not None:
            vcfg = AutoConfig.from_pretrained(
                os.path.join(safe_base, "vision_language_encoder"),
                local_files_only=True,
                trust_remote_code=False,
            )
            with torch.device("meta"):
                vlm = GlmImageForConditionalGeneration(vcfg)
            info["vision_language_encoder"] = apply_convrot_for_comfy(
                vlm, self.vlm_path, self.dtype, gic.apply_convrot_state_dict
            )
            kwargs["vision_language_encoder"] = vlm

        pipe = GlmImagePipeline.from_pretrained(safe_base, **kwargs)
        if self.i2i_compat_patch:
            info["i2i_vqmodel_patched"] = gic.patch_glm_i2i_vqmodel(pipe)

        # Opt BF16 components (text_encoder, vae, and any unquantized BF16 transformer/vlm) into ComfyUI weight streaming
        if self.transformer_path is None:
            enable_comfy_weight_streaming(pipe.transformer)
        if self.vlm_path is None:
            enable_comfy_weight_streaming(pipe.vision_language_encoder)
        enable_comfy_weight_streaming(pipe.text_encoder)
        enable_comfy_weight_streaming(pipe.vae)

        pipe.vision_language_encoder.eval()
        pipe.text_encoder.eval()
        pipe.transformer.eval()
        pipe.vae.eval()

        # Wrap each component in ComfyUI's native CoreModelPatcher (ModelPatcherDynamic when DynamicVRAM is on!)
        self.vlm_patcher = GLMComponentPatcher.create(
            pipe.vision_language_encoder, self.load_device, self.offload_device, "glm_vlm"
        )
        self.text_patcher = GLMComponentPatcher.create(
            pipe.text_encoder, self.load_device, self.offload_device, "glm_byt5"
        )
        self.dit_patcher = GLMComponentPatcher.create(
            pipe.transformer, self.load_device, self.offload_device, "glm_dit"
        )
        self.vae_patcher = GLMComponentPatcher.create(
            pipe.vae, self.load_device, self.offload_device, "glm_vae"
        )

        self.pipe = pipe
        self.load_info = info
        return pipe

    def _load_patchers(self, patchers: list) -> None:
        """Ask ComfyUI's native DynamicVRAM / memory manager to load required patcher(s) to GPU."""
        if hasattr(mm, "load_models_gpu"):
            mm.load_models_gpu(patchers)

    @contextlib.contextmanager
    def _patch_ar_generation_kwargs(
        self,
        pipe,
        ar_do_sample: bool,
        ar_temperature: float,
        ar_top_p: float,
        ar_top_k: int,
        ar_repetition_penalty: float,
    ):
        vlm = pipe.vision_language_encoder
        orig_generate = vlm.generate

        def _wrapped_generate(*args, **kwargs):
            kwargs["do_sample"] = bool(ar_do_sample)
            if ar_do_sample:
                if ar_temperature > 0.0:
                    kwargs["temperature"] = float(ar_temperature)
                if ar_top_p > 0.0:
                    kwargs["top_p"] = float(ar_top_p)
                if ar_top_k > 0:
                    kwargs["top_k"] = int(ar_top_k)
            if abs(float(ar_repetition_penalty) - 1.0) > 1e-5:
                kwargs["repetition_penalty"] = float(ar_repetition_penalty)
            return orig_generate(*args, **kwargs)

        vlm.generate = _wrapped_generate
        try:
            yield
        finally:
            vlm.generate = orig_generate

    def generate_prior_only(
        self,
        prompt: str,
        width: int,
        height: int,
        cond_images: Optional[List[Image.Image]],
        ar_seed: int,
        ar_do_sample: bool = True,
        ar_temperature: float = 0.0,
        ar_top_p: float = 0.0,
        ar_top_k: int = 0,
        ar_repetition_penalty: float = 1.0,
    ) -> Tuple[torch.Tensor, Optional[List[torch.Tensor]], Optional[List[torch.Tensor]]]:
        cond_images = _validate_cond_images(cond_images)
        pipe = self.ensure_built()
        dev = self.load_device
        self._load_patchers([self.vlm_patcher])
        gen = torch.Generator(device=dev if dev.type == "cuda" else "cpu").manual_seed(int(ar_seed) % (2**31 - 1))

        norm_img = pipe._validate_and_normalize_images(cond_images, batch_size=1) if cond_images else None
        with torch.inference_mode(), _force_pipeline_execution_device(pipe, dev), self._patch_ar_generation_kwargs(
            pipe, ar_do_sample, ar_temperature, ar_top_p, ar_top_k, ar_repetition_penalty
        ):
            prior_ids, prior_img_ids, src_grid_thw = pipe.generate_prior_tokens(
                prompt=prompt,
                height=height,
                width=width,
                image=norm_img,
                device=dev,
                generator=gen,
            )

        p_ids_cpu = prior_ids.detach().cpu()
        p_img_cpu = [t.detach().cpu() for t in prior_img_ids] if prior_img_ids is not None else None
        g_thw_cpu = [t.detach().cpu() for t in src_grid_thw] if src_grid_thw is not None else None
        return p_ids_cpu, p_img_cpu, g_thw_cpu

    def run_pipeline(
        self,
        prompt: str,
        width: int,
        height: int,
        num_inference_steps: int,
        guidance_scale: float,
        seed: int,
        num_images_per_prompt: int,
        cond_images: Optional[List[Image.Image]],
        prior_bundle: Optional[GLMPriorBundle],
        init_latents: Optional[torch.Tensor],
        ar_do_sample: bool,
        ar_seed: int,
        ar_temperature: float,
        ar_top_p: float,
        ar_top_k: int,
        ar_repetition_penalty: float,
        crops_coords_top: int,
        crops_coords_left: int,
        max_sequence_length: int,
        base_shift: float,
        max_shift: float,
        negative_glyph_prompt: str,
        custom_sigmas: Optional[List[float]],
        custom_timesteps: Optional[List[int]],
        pbar,
    ) -> Tuple[List[Image.Image], torch.Tensor, GLMPriorBundle]:
        cond_images = _validate_cond_images(cond_images)
        pipe = self.ensure_built()
        dev = self.load_device
        eff_ar_seed = seed if ar_seed < 0 else ar_seed

        # 1. Stage 1: AR VLM Prior (ComfyUI DynamicVRAM loads/streams VLM on demand)
        if prior_bundle is not None:
            if not isinstance(prior_bundle, GLMPriorBundle):
                raise TypeError("Invalid GLM_PRIOR_TOKENS handle.")
            p_ids_cpu = prior_bundle.prior_token_ids
            p_img_cpu = prior_bundle.prior_token_image_ids
            g_thw_cpu = prior_bundle.source_image_grid_thw
        else:
            p_ids_cpu, p_img_cpu, g_thw_cpu = self.generate_prior_only(
                prompt=prompt,
                width=width,
                height=height,
                cond_images=cond_images,
                ar_seed=eff_ar_seed,
                ar_do_sample=ar_do_sample,
                ar_temperature=ar_temperature,
                ar_top_p=ar_top_p,
                ar_top_k=ar_top_k,
                ar_repetition_penalty=ar_repetition_penalty,
            )

        out_prior_bundle = GLMPriorBundle(
            prior_token_ids=p_ids_cpu,
            prior_token_image_ids=p_img_cpu,
            source_image_grid_thw=g_thw_cpu,
            width=width,
            height=height,
        )

        # 2. Stage 2: ByT5 Glyph Encoder (batch_size=1; pipe repeats for num_images_per_prompt)
        self._load_patchers([self.text_patcher])
        with torch.inference_mode(), _force_pipeline_execution_device(pipe, dev):
            neg_embeds = None
            if negative_glyph_prompt and guidance_scale > 1.0:
                neg_embeds = pipe._get_glyph_embeds(
                    [negative_glyph_prompt],
                    max_sequence_length=max_sequence_length,
                    device=dev,
                    dtype=self.dtype,
                )
            prompt_embeds, negative_prompt_embeds = pipe.encode_prompt(
                prompt=prompt,
                do_classifier_free_guidance=(guidance_scale > 1.0),
                num_images_per_prompt=1,
                negative_prompt_embeds=neg_embeds,
                max_sequence_length=max_sequence_length,
                device=dev,
                dtype=self.dtype,
            )
            if negative_prompt_embeds is not None:
                prompt_embeds, negative_prompt_embeds = _pad_embeds_match(
                    prompt_embeds, negative_prompt_embeds
                )

        # 3. Stage 3: 7B DiT (+ VAE for I2I reference KV cache), dynamically managed by ComfyUI
        need_patchers = [self.dit_patcher, self.vae_patcher] if cond_images else [self.dit_patcher]
        self._load_patchers(need_patchers)

        orig_base_shift = pipe.scheduler.config.get("base_shift", 0.25)
        orig_max_shift = pipe.scheduler.config.get("max_shift", 0.75)
        pipe.scheduler.register_to_config(base_shift=float(base_shift), max_shift=float(max_shift))

        eff_steps = (
            len(custom_sigmas)
            if custom_sigmas is not None
            else (len(custom_timesteps) if custom_timesteps is not None else int(num_inference_steps))
        )

        def _on_step(p_inst, step_idx, _t, cb_kwargs):
            if mm.processing_interrupted():
                p_inst._interrupt = True
                mm.throw_exception_if_processing_interrupted()
            pbar.update_absolute(int(step_idx) + 1, eff_steps)
            return cb_kwargs

        dit_gen = torch.Generator(device=dev if dev.type == "cuda" else "cpu").manual_seed(int(seed) % (2**31 - 1))
        prior_ids_dev = p_ids_cpu.to(dev)
        prior_img_dev = [t.to(dev) for t in p_img_cpu] if p_img_cpu is not None else None
        grid_thw_dev = [t.to(dev) for t in g_thw_cpu] if g_thw_cpu is not None else None

        call_kwargs: dict[str, Any] = {
            "prompt": None,
            "prompt_embeds": prompt_embeds,
            "negative_prompt_embeds": negative_prompt_embeds,
            "image": cond_images,
            "height": height,
            "width": width,
            "num_inference_steps": eff_steps,
            "guidance_scale": float(guidance_scale),
            "num_images_per_prompt": int(num_images_per_prompt),
            "generator": dit_gen,
            "prior_token_ids": prior_ids_dev,
            "prior_token_image_ids": prior_img_dev,
            "source_image_grid_thw": grid_thw_dev,
            "crops_coords_top_left": (int(crops_coords_top), int(crops_coords_left)),
            "max_sequence_length": int(max_sequence_length),
            "output_type": "latent",
            "callback_on_step_end": _on_step,
            "callback_on_step_end_tensor_inputs": ["latents"],
        }
        if init_latents is not None:
            call_kwargs["latents"] = init_latents.to(device=dev, dtype=self.dtype)
        if custom_sigmas is not None:
            call_kwargs["sigmas"] = custom_sigmas
        if custom_timesteps is not None:
            call_kwargs["timesteps"] = custom_timesteps

        try:
            with torch.inference_mode(), _force_pipeline_execution_device(pipe, dev):
                latents = pipe(**call_kwargs).images
                latents_cpu = latents.detach().cpu()

            # 4. Stage 4: VAE Decode (ComfyUI loads VAE and dynamically evicts DiT if VRAM is tight)
            self._load_patchers([self.vae_patcher])
            with torch.inference_mode():
                lat_dec = latents.to(device=dev, dtype=pipe.vae.dtype)
                if getattr(pipe.vae.config, "latents_mean", None) is not None and getattr(
                    pipe.vae.config, "latents_std", None
                ) is not None:
                    lat_mean = (
                        torch.tensor(pipe.vae.config.latents_mean)
                        .view(1, pipe.vae.config.latent_channels, 1, 1)
                        .to(dev, lat_dec.dtype)
                    )
                    lat_std = (
                        torch.tensor(pipe.vae.config.latents_std)
                        .view(1, pipe.vae.config.latent_channels, 1, 1)
                        .to(dev, lat_dec.dtype)
                    )
                    lat_dec = lat_dec * lat_std + lat_mean
                decoded = pipe.vae.decode(lat_dec, return_dict=False, generator=dit_gen)[0]
                pil_images = pipe.image_processor.postprocess(decoded, output_type="pil")
        finally:
            pipe.scheduler.register_to_config(base_shift=orig_base_shift, max_shift=orig_max_shift)

        return pil_images, latents_cpu, out_prior_bundle


_HANDLE_CACHE: dict[tuple, GLMImageHandle] = {}


def _common_advanced_optional_inputs() -> dict:
    return {
        "prior_tokens": ("GLM_PRIOR_TOKENS",),
        "latents": ("LATENT",),
        "ar_do_sample": ("BOOLEAN", {"default": True}),
        "ar_seed": ("INT", {"default": -1, "min": -1, "max": 0xFFFFFFFFFFFFFFFF}),
        "ar_temperature": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 2.0, "step": 0.05}),
        "ar_top_p": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05}),
        "ar_top_k": ("INT", {"default": 0, "min": 0, "max": 500, "step": 1}),
        "ar_repetition_penalty": ("FLOAT", {"default": 1.0, "min": 0.5, "max": 2.0, "step": 0.05}),
        "crops_coords_top": ("INT", {"default": 0, "min": 0, "max": 2048, "step": 1}),
        "crops_coords_left": ("INT", {"default": 0, "min": 0, "max": 2048, "step": 1}),
        "max_sequence_length": ("INT", {"default": 2048, "min": 64, "max": 4096, "step": 64}),
        "base_shift": ("FLOAT", {"default": 0.25, "min": 0.0, "max": 3.0, "step": 0.05}),
        "max_shift": ("FLOAT", {"default": 0.75, "min": 0.0, "max": 3.0, "step": 0.05}),
        "negative_glyph_prompt": ("STRING", {"multiline": True, "default": ""}),
        "custom_sigmas": ("STRING", {"default": "", "multiline": False}),
        "custom_timesteps": ("STRING", {"default": "", "multiline": False}),
    }


def _execute_generation(
    model: GLMImageHandle,
    prompt: str,
    width: int,
    height: int,
    num_inference_steps: int,
    guidance_scale: float,
    seed: int,
    num_images_per_prompt: int,
    cond_images: Optional[List[Image.Image]],
    use_original_size: bool,
    prior_tokens=None,
    latents=None,
    ar_do_sample: bool = True,
    ar_seed: int = -1,
    ar_temperature: float = 0.0,
    ar_top_p: float = 0.0,
    ar_top_k: int = 0,
    ar_repetition_penalty: float = 1.0,
    crops_coords_top: int = 0,
    crops_coords_left: int = 0,
    max_sequence_length: int = 2048,
    base_shift: float = 0.25,
    max_shift: float = 0.75,
    negative_glyph_prompt: str = "",
    custom_sigmas: str = "",
    custom_timesteps: str = "",
):
    if not isinstance(model, GLMImageHandle):
        raise TypeError("Invalid GLM_IMAGE_PIPE handle.")
    cond_images = _validate_cond_images(cond_images)
    if prior_tokens is not None:
        if not isinstance(prior_tokens, GLMPriorBundle):
            raise TypeError("Invalid GLM_PRIOR_TOKENS handle.")
        w, h = _round_mult32(prior_tokens.width), _round_mult32(prior_tokens.height)
    elif use_original_size and cond_images:
        w, h = _round_mult32(cond_images[0].width), _round_mult32(cond_images[0].height)
    else:
        w, h = _round_mult32(width), _round_mult32(height)

    sigmas = _parse_float_list(custom_sigmas)
    timesteps = _parse_int_list(custom_timesteps)
    eff_steps = len(sigmas) if sigmas else (len(timesteps) if timesteps else int(num_inference_steps))
    pbar = comfy.utils.ProgressBar(max(1, eff_steps))
    init_lat = None
    if latents is not None:
        if not isinstance(latents, dict) or not isinstance(latents.get("samples"), torch.Tensor):
            raise TypeError("Invalid LATENT input; expected a dict with a torch.Tensor 'samples' entry.")
        init_lat = latents["samples"]

    pil_images, out_latents, out_prior = model.run_pipeline(
        prompt=prompt,
        width=w,
        height=h,
        num_inference_steps=int(num_inference_steps),
        guidance_scale=float(guidance_scale),
        seed=int(seed),
        num_images_per_prompt=int(num_images_per_prompt),
        cond_images=cond_images,
        prior_bundle=prior_tokens,
        init_latents=init_lat,
        ar_do_sample=bool(ar_do_sample),
        ar_seed=int(ar_seed),
        ar_temperature=float(ar_temperature),
        ar_top_p=float(ar_top_p),
        ar_top_k=int(ar_top_k),
        ar_repetition_penalty=float(ar_repetition_penalty),
        crops_coords_top=int(crops_coords_top),
        crops_coords_left=int(crops_coords_left),
        max_sequence_length=int(max_sequence_length),
        base_shift=float(base_shift),
        max_shift=float(max_shift),
        negative_glyph_prompt=negative_glyph_prompt,
        custom_sigmas=sigmas,
        custom_timesteps=timesteps,
        pbar=pbar,
    )
    return (_pils_to_comfy_image(pil_images), {"samples": out_latents}, out_prior)


class GLMImageModelLoader:
    """Loads GLM-Image ConvRot (INT8/INT6/INT4) or BF16 using ComfyUI's native DynamicVRAM."""

    @classmethod
    def INPUT_TYPES(cls):
        base_opts = _list_glm_base_models()
        return {
            "required": {
                "transformer_model": (_list_glm_safetensors("transformer"),),
                "vlm_model": (_list_glm_safetensors("vlm"),),
                "base_model": (base_opts, {"default": base_opts[0]}),
                "dtype": (list(DTYPE_MAP.keys()), {"default": "bfloat16"}),
            },
            "optional": {
                "i2i_compat_patch": ("BOOLEAN", {"default": True}),
            },
        }

    RETURN_TYPES = ("GLM_IMAGE_PIPE",)
    RETURN_NAMES = ("model",)
    FUNCTION = "load"
    CATEGORY = "GLM-Image"

    def load(
        self,
        transformer_model: str,
        vlm_model: str,
        base_model: str,
        dtype: str,
        i2i_compat_patch: bool = True,
    ):
        t_path = _resolve_model_file(transformer_model)
        v_path = _resolve_model_file(vlm_model)
        base_dir = _ensure_base_support(
            base_model,
            need_bf16_dit=(t_path is None),
            need_bf16_vlm=(v_path is None),
        )
        key = (base_dir, t_path, v_path, dtype, bool(i2i_compat_patch))
        handle = _HANDLE_CACHE.get(key)
        if handle is None:
            _HANDLE_CACHE.clear()
            handle = GLMImageHandle(
                base_dir=base_dir,
                transformer_path=t_path,
                vlm_path=v_path,
                dtype=DTYPE_MAP[dtype],
                i2i_compat_patch=bool(i2i_compat_patch),
            )
            handle.ensure_built()
            _HANDLE_CACHE[key] = handle
        return (handle,)


class GLMImageTextToImage:
    """Dedicated Text-to-Image & Dense Typography / Infographic generation node for GLM-Image."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("GLM_IMAGE_PIPE",),
                "prompt": ("STRING", {"multiline": True, "default": ""}),
                "width": ("INT", {"default": 1024, "min": 512, "max": 2048, "step": 32}),
                "height": ("INT", {"default": 1024, "min": 512, "max": 2048, "step": 32}),
                "num_inference_steps": ("INT", {"default": 50, "min": 1, "max": 150, "step": 1}),
                "guidance_scale": ("FLOAT", {"default": 1.5, "min": 1.0, "max": 15.0, "step": 0.05}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFFFFFFFFFF}),
                "num_images_per_prompt": ("INT", {"default": 1, "min": 1, "max": 8, "step": 1}),
            },
            "optional": _common_advanced_optional_inputs(),
        }

    RETURN_TYPES = ("IMAGE", "LATENT", "GLM_PRIOR_TOKENS")
    RETURN_NAMES = ("image", "latent", "prior_tokens")
    FUNCTION = "generate"
    CATEGORY = "GLM-Image"

    def generate(self, model, prompt, width, height, num_inference_steps, guidance_scale, seed, num_images_per_prompt, **kw):
        return _execute_generation(
            model=model, prompt=prompt, width=width, height=height,
            num_inference_steps=num_inference_steps, guidance_scale=guidance_scale,
            seed=seed, num_images_per_prompt=num_images_per_prompt,
            cond_images=None, use_original_size=False, **kw,
        )


class GLMImageEdit:
    """Dedicated Image-to-Image Editing / Style Transfer / Identity Preservation node for GLM-Image."""

    @classmethod
    def INPUT_TYPES(cls):
        opt = {
            "image_2": ("IMAGE",),
            "image_3": ("IMAGE",),
            "image_4": ("IMAGE",),
            "extra_images": ("GLM_IMAGE_LIST",),
        }
        opt.update(_common_advanced_optional_inputs())
        return {
            "required": {
                "model": ("GLM_IMAGE_PIPE",),
                "image": ("IMAGE",),
                "prompt": ("STRING", {"multiline": True, "default": ""}),
                "use_original_size": ("BOOLEAN", {"default": True}),
                "width": ("INT", {"default": 1024, "min": 512, "max": 2048, "step": 32}),
                "height": ("INT", {"default": 1024, "min": 512, "max": 2048, "step": 32}),
                "num_inference_steps": ("INT", {"default": 50, "min": 1, "max": 150, "step": 1}),
                "guidance_scale": ("FLOAT", {"default": 1.5, "min": 1.0, "max": 15.0, "step": 0.05}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFFFFFFFFFF}),
                "num_images_per_prompt": ("INT", {"default": 1, "min": 1, "max": 8, "step": 1}),
            },
            "optional": opt,
        }

    RETURN_TYPES = ("IMAGE", "LATENT", "GLM_PRIOR_TOKENS")
    RETURN_NAMES = ("image", "latent", "prior_tokens")
    FUNCTION = "edit"
    CATEGORY = "GLM-Image"

    def edit(
        self, model, image, prompt, use_original_size, width, height,
        num_inference_steps, guidance_scale, seed, num_images_per_prompt,
        image_2=None, image_3=None, image_4=None, extra_images=None, **kw,
    ):
        cond_images = _collect_condition_images((image, image_2, image_3, image_4), extra_images)
        return _execute_generation(
            model=model, prompt=prompt, width=width, height=height,
            num_inference_steps=num_inference_steps, guidance_scale=guidance_scale,
            seed=seed, num_images_per_prompt=num_images_per_prompt,
            cond_images=cond_images, use_original_size=bool(use_original_size), **kw,
        )


class GLMImageMultiReference:
    """Dedicated Multi-Subject Consistency, Identity Transfer & Style Composition node (2+ reference images)."""

    @classmethod
    def INPUT_TYPES(cls):
        opt = {
            "image_3": ("IMAGE",),
            "image_4": ("IMAGE",),
            "image_5": ("IMAGE",),
            "image_6": ("IMAGE",),
            "extra_images": ("GLM_IMAGE_LIST",),
            "use_original_size": ("BOOLEAN", {"default": False}),
        }
        opt.update(_common_advanced_optional_inputs())
        return {
            "required": {
                "model": ("GLM_IMAGE_PIPE",),
                "image_1": ("IMAGE",),
                "image_2": ("IMAGE",),
                "prompt": ("STRING", {"multiline": True, "default": ""}),
                "width": ("INT", {"default": 1024, "min": 512, "max": 2048, "step": 32}),
                "height": ("INT", {"default": 1024, "min": 512, "max": 2048, "step": 32}),
                "num_inference_steps": ("INT", {"default": 50, "min": 1, "max": 150, "step": 1}),
                "guidance_scale": ("FLOAT", {"default": 1.5, "min": 1.0, "max": 15.0, "step": 0.05}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFFFFFFFFFF}),
                "num_images_per_prompt": ("INT", {"default": 1, "min": 1, "max": 8, "step": 1}),
            },
            "optional": opt,
        }

    RETURN_TYPES = ("IMAGE", "LATENT", "GLM_PRIOR_TOKENS")
    RETURN_NAMES = ("image", "latent", "prior_tokens")
    FUNCTION = "generate_multi"
    CATEGORY = "GLM-Image"

    def generate_multi(
        self, model, image_1, image_2, prompt, width, height,
        num_inference_steps, guidance_scale, seed, num_images_per_prompt,
        image_3=None, image_4=None, image_5=None, image_6=None, extra_images=None,
        use_original_size=False, **kw,
    ):
        cond_images = _collect_condition_images((image_1, image_2, image_3, image_4, image_5, image_6), extra_images)
        return _execute_generation(
            model=model, prompt=prompt, width=width, height=height,
            num_inference_steps=num_inference_steps, guidance_scale=guidance_scale,
            seed=seed, num_images_per_prompt=num_images_per_prompt,
            cond_images=cond_images, use_original_size=bool(use_original_size), **kw,
        )


class GLMImageGenerate:
    """Universal all-in-one GLM-Image generator (T2I, single-image I2I, or multi-image I2I)."""

    @classmethod
    def INPUT_TYPES(cls):
        opt = {
            "image_1": ("IMAGE",),
            "image_2": ("IMAGE",),
            "image_3": ("IMAGE",),
            "image_4": ("IMAGE",),
            "extra_images": ("GLM_IMAGE_LIST",),
            "use_original_size": ("BOOLEAN", {"default": False}),
        }
        opt.update(_common_advanced_optional_inputs())
        return {
            "required": {
                "model": ("GLM_IMAGE_PIPE",),
                "prompt": ("STRING", {"multiline": True, "default": ""}),
                "width": ("INT", {"default": 1024, "min": 512, "max": 2048, "step": 32}),
                "height": ("INT", {"default": 1024, "min": 512, "max": 2048, "step": 32}),
                "num_inference_steps": ("INT", {"default": 50, "min": 1, "max": 150, "step": 1}),
                "guidance_scale": ("FLOAT", {"default": 1.5, "min": 1.0, "max": 15.0, "step": 0.05}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFFFFFFFFFF}),
                "num_images_per_prompt": ("INT", {"default": 1, "min": 1, "max": 8, "step": 1}),
            },
            "optional": opt,
        }

    RETURN_TYPES = ("IMAGE", "LATENT", "GLM_PRIOR_TOKENS")
    RETURN_NAMES = ("image", "latent", "prior_tokens")
    FUNCTION = "generate"
    CATEGORY = "GLM-Image"

    def generate(
        self, model, prompt, width, height, num_inference_steps, guidance_scale, seed, num_images_per_prompt,
        image_1=None, image_2=None, image_3=None, image_4=None, extra_images=None,
        use_original_size=False, **kw,
    ):
        cond_images = _collect_condition_images((image_1, image_2, image_3, image_4), extra_images)
        return _execute_generation(
            model=model, prompt=prompt, width=width, height=height,
            num_inference_steps=num_inference_steps, guidance_scale=guidance_scale,
            seed=seed, num_images_per_prompt=num_images_per_prompt,
            cond_images=cond_images, use_original_size=bool(use_original_size), **kw,
        )


class GLMImageReferenceStack:
    """Collect up to 6 condition images (chainable) for multi-image editing / multi-subject consistency."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {},
            "optional": {
                "image_1": ("IMAGE",),
                "image_2": ("IMAGE",),
                "image_3": ("IMAGE",),
                "image_4": ("IMAGE",),
                "image_5": ("IMAGE",),
                "image_6": ("IMAGE",),
                "previous_stack": ("GLM_IMAGE_LIST",),
            },
        }

    RETURN_TYPES = ("GLM_IMAGE_LIST",)
    RETURN_NAMES = ("images",)
    FUNCTION = "stack"
    CATEGORY = "GLM-Image"

    def stack(
        self, image_1=None, image_2=None, image_3=None, image_4=None, image_5=None, image_6=None, previous_stack=None
    ):
        out: List[Image.Image] = []
        if previous_stack is not None:
            if not isinstance(previous_stack, GLMImageList):
                raise TypeError("Invalid GLM_IMAGE_LIST handle for previous_stack.")
            out.extend(previous_stack.images)
        for t in (image_1, image_2, image_3, image_4, image_5, image_6):
            if t is not None:
                out.extend(_comfy_image_to_pils(t))
        return (GLMImageList(out),)


class GLMImagePriorGenerate:
    """Run only the 9B AR VLM stage (T2I, I2I, or Multi-Image) to produce reusable GLM_PRIOR_TOKENS."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("GLM_IMAGE_PIPE",),
                "prompt": ("STRING", {"multiline": True, "default": ""}),
                "width": ("INT", {"default": 1024, "min": 512, "max": 2048, "step": 32}),
                "height": ("INT", {"default": 1024, "min": 512, "max": 2048, "step": 32}),
                "ar_seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFFFFFFFFFF}),
                "ar_do_sample": ("BOOLEAN", {"default": True}),
                "ar_temperature": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 2.0, "step": 0.05}),
                "ar_top_p": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05}),
                "ar_top_k": ("INT", {"default": 0, "min": 0, "max": 500, "step": 1}),
                "ar_repetition_penalty": ("FLOAT", {"default": 1.0, "min": 0.5, "max": 2.0, "step": 0.05}),
            },
            "optional": {
                "image_1": ("IMAGE",),
                "image_2": ("IMAGE",),
                "extra_images": ("GLM_IMAGE_LIST",),
                "use_original_size": ("BOOLEAN", {"default": False}),
            },
        }

    RETURN_TYPES = ("GLM_PRIOR_TOKENS", "STRING")
    RETURN_NAMES = ("prior_tokens", "info")
    FUNCTION = "generate_prior"
    CATEGORY = "GLM-Image"

    def generate_prior(
        self, model, prompt, width, height, ar_seed, ar_do_sample,
        ar_temperature, ar_top_p, ar_top_k, ar_repetition_penalty,
        image_1=None, image_2=None, extra_images=None, use_original_size=False,
    ):
        if not isinstance(model, GLMImageHandle):
            raise TypeError("Invalid GLM_IMAGE_PIPE handle.")
        cond_images = _collect_condition_images((image_1, image_2), extra_images)
        if use_original_size and cond_images:
            w, h = _round_mult32(cond_images[0].width), _round_mult32(cond_images[0].height)
        else:
            w, h = _round_mult32(width), _round_mult32(height)

        p_ids, p_img, g_thw = model.generate_prior_only(
            prompt=prompt, width=w, height=h, cond_images=cond_images,
            ar_seed=ar_seed, ar_do_sample=ar_do_sample, ar_temperature=ar_temperature,
            ar_top_p=ar_top_p, ar_top_k=ar_top_k, ar_repetition_penalty=ar_repetition_penalty,
        )
        bundle = GLMPriorBundle(
            prior_token_ids=p_ids,
            prior_token_image_ids=p_img,
            source_image_grid_thw=g_thw,
            width=w,
            height=h,
        )
        info = f"size={w}x{h} prior_tokens={tuple(p_ids.shape)} cond_images={len(cond_images) if cond_images else 0}"
        return (bundle, info)


NODE_CLASS_MAPPINGS = {
    "GLMImageModelLoader": GLMImageModelLoader,
    "GLMImageTextToImage": GLMImageTextToImage,
    "GLMImageEdit": GLMImageEdit,
    "GLMImageMultiReference": GLMImageMultiReference,
    "GLMImageGenerate": GLMImageGenerate,
    "GLMImagePriorGenerate": GLMImagePriorGenerate,
    "GLMImageReferenceStack": GLMImageReferenceStack,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "GLMImageModelLoader": "GLM-Image Model Loader (ConvRot)",
    "GLMImageTextToImage": "GLM-Image Text to Image",
    "GLMImageEdit": "GLM-Image Image Edit (I2I)",
    "GLMImageMultiReference": "GLM-Image Multi-Subject / Style Transfer",
    "GLMImageGenerate": "GLM-Image Generate (All-in-One)",
    "GLMImagePriorGenerate": "GLM-Image AR Prior Only (VLM)",
    "GLMImageReferenceStack": "GLM-Image Reference Stack",
}
