"""ComfyUI nodes that load GGUF models straight from HTTP into the state dict.

Equivalent of beellama.cpp ``--hf-stream-vram``: no full local copy is needed,
payload bytes go from the network into host buffers and are handed to ComfyUI's
normal model loader. A background tee writes the file to disk for later loads.
"""
from __future__ import annotations

import gc
import logging
import time

import torch

import comfy.model_management
import comfy.sd
import comfy.utils

from .http_gguf import RemoteGGUF, RemoteGGUFError, load_gguf_package

LOG = logging.getLogger("vram_stream")

F32 = 0
F16 = 1
BF16 = 30


def _torch_dtype(tensor_type):
    import gguf

    if tensor_type == gguf.GGMLQuantizationType.F32:
        return torch.float32
    if tensor_type == gguf.GGMLQuantizationType.F16:
        return torch.float16
    if tensor_type == gguf.GGMLQuantizationType.BF16:
        return torch.uint16  # reinterpreted as bfloat16 below
    return torch.uint8


def build_state_dict(remote, reader, handle_prefix="model.diffusion_model.",
                     is_text_model=False, progress=None):
    import gguf

    pkg = load_gguf_package()
    loader = pkg.loader
    ops = pkg.ops

    has_prefix = False
    if handle_prefix:
        names = set(t.name for t in reader.tensors)
        has_prefix = any(s.startswith(handle_prefix) for s in names)

    tensors = []
    for tensor in reader.tensors:
        name = tensor.name
        if has_prefix:
            if not name.startswith(handle_prefix):
                continue
            name = name[len(handle_prefix):]
        tensors.append((name, tensor))

    compat = None
    arch_str = loader.get_field(reader, "general.architecture", str)
    type_str = loader.get_field(reader, "general.type", str)
    if arch_str in [None, "pig", "cow"]:
        if is_text_model:
            raise ValueError("this gguf is not a text encoder; use a text model or safetensors")
        compat = "sd.cpp" if arch_str is None else arch_str
        import importlib

        convert = importlib.import_module(pkg.__name__ + ".tools.convert")
        arch_str = convert.detect_arch(set(name for name, _ in tensors)).arch
    elif arch_str not in loader.TXT_ARCH_LIST and is_text_model:
        if type_str not in loader.VIS_TYPE_LIST:
            raise ValueError(f"unexpected text model architecture: {arch_str!r}")
    elif arch_str not in loader.IMG_ARCH_LIST and not is_text_model:
        raise ValueError(f"unexpected architecture type: {arch_str!r}")

    t0 = time.time()
    buffers = remote.fetch([t for _, t in tensors], progress=progress)

    state_dict = {}
    qtype_dict = {}
    for name, tensor in tensors:
        buf = buffers.pop(tensor.name)
        tensor_type = tensor.tensor_type
        shape = loader.get_orig_shape(reader, tensor.name)
        if shape is None:
            shape = torch.Size(tuple(int(v) for v in reversed(tensor.shape)))
            if compat == "sd.cpp" and arch_str == "sdxl":
                if any(tensor.name.endswith(x) for x in (".proj_in.weight", ".proj_out.weight")):
                    while len(shape) > 2 and shape[-1] == 1:
                        shape = shape[:-1]

        dtype = _torch_dtype(tensor_type)
        flat = torch.frombuffer(buf, dtype=dtype)
        if dtype is torch.uint16:
            flat = flat.view(torch.bfloat16)
        if tensor_type in (gguf.GGMLQuantizationType.F32, gguf.GGMLQuantizationType.F16):
            flat = flat.view(*shape)
        state_dict[name] = ops.GGMLTensor(
            flat, tensor_type=tensor_type, tensor_shape=shape
        )
        if len(shape) <= 1 and tensor_type == gguf.GGMLQuantizationType.BF16:
            state_dict[name] = pkg.dequant.dequantize_tensor(
                state_dict[name], dtype=torch.float32
            )
        qtype = getattr(tensor_type, "name", repr(tensor_type))
        qtype_dict[qtype] = qtype_dict.get(qtype, 0) + 1

    LOG.info("gguf qtypes: %s", ", ".join(f"{k} ({v})" for k, v in qtype_dict.items()))
    LOG.info("state dict built in %.1fs (%d tensors)", time.time() - t0, len(state_dict))

    qsd = {k: v for k, v in state_dict.items() if pkg.dequant.is_quantized(v)}
    if qsd:
        largest = max(qsd, key=lambda k: qsd[k].numel())
        state_dict[largest].is_largest_weight = True

    extra = {"arch_str": arch_str, "metadata": loader.get_gguf_metadata(reader)}
    return state_dict, extra


def _cache_path(url, cache_dir):
    import os
    import urllib.parse

    import folder_paths

    base = os.path.basename(urllib.parse.urlparse(url).path) or "model.bin"
    if not cache_dir:
        dirs = folder_paths.get_folder_paths("diffusion_models")
        cache_dir = dirs[0] if dirs else folder_paths.get_temp_directory()
    return os.path.join(cache_dir, base)


class UnetLoaderGGUFStream:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "url": ("STRING", {"default": "", "multiline": False}),
                "workers": ("INT", {"default": 8, "min": 1, "max": 32}),
                "chunk_mb": ("INT", {"default": 8, "min": 1, "max": 64}),
            },
            "optional": {
                "handle_prefix": ("STRING", {"default": "model.diffusion_model."}),
                "cache_dir": ("STRING", {"default": ""}),
                "dequant_dtype": (["default", "target", "float32", "float16", "bfloat16"],),
                "patch_dtype": (["default", "target", "float32", "float16", "bfloat16"],),
                "patch_on_device": ("BOOLEAN", {"default": False}),
            },
        }

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "load_unet"
    CATEGORY = "bootleg/stream"
    TITLE = "Unet Loader (GGUF, HTTP stream)"

    def load_unet(self, url, workers, chunk_mb, handle_prefix="model.diffusion_model.",
                  cache_dir="", dequant_dtype="default", patch_dtype="default",
                  patch_on_device=False):
        if not url or not url.startswith(("http://", "https://")):
            raise ValueError("url must be an http(s) URL of a .gguf file")

        pkg = load_gguf_package()
        ops = pkg.ops.GGMLOps()
        if dequant_dtype in ("default", None):
            ops.Linear.dequant_dtype = None
        elif dequant_dtype == "target":
            ops.Linear.dequant_dtype = dequant_dtype
        else:
            ops.Linear.dequant_dtype = getattr(torch, dequant_dtype)
        if patch_dtype in ("default", None):
            ops.Linear.patch_dtype = None
        elif patch_dtype == "target":
            ops.Linear.patch_dtype = patch_dtype
        else:
            ops.Linear.patch_dtype = getattr(torch, patch_dtype)

        t0 = time.time()
        cache_path = _cache_path(url, cache_dir)
        remote = RemoteGGUF(url, workers=workers, chunk_mb=chunk_mb, cache_path=cache_path)
        bar = comfy.utils.ProgressBar(0)
        state = {"total": 0, "shown": 0}

        def progress(done, total):
            if total <= 0:
                return
            if state["total"] != total:
                state["total"] = total
                bar.total = total
            step = max(1, total // 200)
            if done >= total or done - state["shown"] >= step:
                state["shown"] = done
                bar.update_absolute(done, total)

        if remote.cache_hit:
            sd, extra = pkg.loader.gguf_sd_loader(cache_path, handle_prefix=handle_prefix)
            case = "disk_cache"
        else:
            sd, extra = build_state_dict(
                remote, remote.reader, handle_prefix=handle_prefix, progress=progress
            )
            case = "stream"
        download_s = time.time() - t0

        kwargs = {}
        if "metadata" in __import__("inspect").signature(
            comfy.sd.load_diffusion_model_state_dict
        ).parameters:
            kwargs["metadata"] = extra.get("metadata", {})
        model = comfy.sd.load_diffusion_model_state_dict(
            sd, model_options={"custom_operations": ops}, **kwargs
        )
        if model is None:
            raise RuntimeError(f"could not detect model type of {url}")

        nodes_mod = getattr(pkg, "nodes", None)
        if nodes_mod is None:
            import importlib

            nodes_mod = importlib.import_module(pkg.__name__ + ".nodes")
        model = nodes_mod.GGUFModelPatcher.clone(model)
        model.patch_on_device = patch_on_device
        LOG.info(
            "case=%s url=%s bytes=%d download_s=%.1f total_s=%.1f mib_s=%.1f workers=%d chunk_mb=%d",
            case, url, remote.size, download_s, time.time() - t0,
            (remote.size / 1048576.0) / max(download_s, 1e-6), workers, chunk_mb,
        )
        del sd
        gc.collect()
        return (model,)


class UnetLoaderSafetensorsStream:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "url": ("STRING", {"default": "", "multiline": False}),
                "workers": ("INT", {"default": 8, "min": 1, "max": 32}),
                "chunk_mb": ("INT", {"default": 8, "min": 1, "max": 64}),
                "weight_dtype": (
                    ["default", "fp8_e4m3fn", "fp8_e4m3fn_fast", "fp8_e5m2"],
                    {"advanced": True},
                ),
                "cache_dir": ("STRING", {"default": ""}),
            },
        }

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "load_unet"
    CATEGORY = "bootleg/stream"
    TITLE = "Unet Loader (safetensors, HTTP stream)"

    def load_unet(self, url, workers, chunk_mb, weight_dtype="default", cache_dir=""):
        if not url or not url.startswith(("http://", "https://")):
            raise ValueError("url must be an http(s) URL of a .safetensors file")

        import inspect

        from .safetensors_http import RemoteSafetensors

        t0 = time.time()
        cache_path = _cache_path(url, cache_dir)
        remote = RemoteSafetensors(url, workers=workers, chunk_mb=chunk_mb,
                                   cache_path=cache_path)
        bar = comfy.utils.ProgressBar(0)
        state = {"total": 0, "shown": 0}

        def progress(done, total):
            if total <= 0:
                return
            state["total"] = total
            if done >= total or done - state["shown"] >= max(1, total // 200):
                state["shown"] = done
                bar.update_absolute(done, total)

        if remote.cache_hit:
            sd, metadata = comfy.utils.load_torch_file(cache_path, return_metadata=True)
            extra = {"metadata": metadata or {}, "arch_str": None}
            case = "disk_cache"
        else:
            sd, extra = remote.build_state_dict(progress=progress)
            case = "stream"
        download_s = time.time() - t0

        model_options = {}
        if weight_dtype == "fp8_e4m3fn":
            model_options["dtype"] = torch.float8_e4m3fn
        elif weight_dtype == "fp8_e4m3fn_fast":
            model_options["dtype"] = torch.float8_e4m3fn
            model_options["fp8_optimizations"] = True
        elif weight_dtype == "fp8_e5m2":
            model_options["dtype"] = torch.float8_e5m2

        kwargs = {}
        if "metadata" in inspect.signature(
            comfy.sd.load_diffusion_model_state_dict
        ).parameters:
            kwargs["metadata"] = extra.get("metadata", {})
        model = comfy.sd.load_diffusion_model_state_dict(sd, model_options=model_options, **kwargs)
        if model is None:
            raise RuntimeError(f"could not detect model type of {url}")
        LOG.info(
            "case=%s_st url=%s bytes=%d download_s=%.1f total_s=%.1f mib_s=%.1f "
            "workers=%d chunk_mb=%d",
            case, url, remote.size, download_s, time.time() - t0,
            (remote.size / 1048576.0) / max(download_s, 1e-6), workers, chunk_mb,
        )
        del sd
        gc.collect()
        return (model,)


NODE_CLASS_MAPPINGS = {
    "UnetLoaderGGUFStream": UnetLoaderGGUFStream,
    "UnetLoaderSafetensorsStream": UnetLoaderSafetensorsStream,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "UnetLoaderGGUFStream": "Unet Loader (GGUF/HTTP stream)",
    "UnetLoaderSafetensorsStream": "Unet Loader (safetensors/HTTP stream)",
}
