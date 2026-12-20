"""Frozen decoder wrapper: loading, cache restoration, layer truncation, and embedding stats."""
from __future__ import annotations

import contextlib
import inspect
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

os.environ.setdefault("TORCH_CUDNN_SDPA_ENABLED", "0")

import torch
import torch.nn as nn
from safetensors import safe_open
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from transformers.initialization import no_init_weights

from ..cache import CacheSnapshot, cache_seq_len, detach_cache_tensors, restore_cache, snapshot_cache

FA2_MAX_HEAD_DIM = 256


def _disable_cudnn_sdp() -> None:
    """Disable cuDNN SDPA backend so 4D boolean masks execute reliably across all backbones."""
    if torch.cuda.is_available():
        try:
            torch.backends.cuda.enable_cudnn_sdp(False)
        except AttributeError:
            pass


def autocast(device: torch.device | str = "cuda"):
    """Return fp16 autocast context on CUDA, or nullcontext on CPU."""
    dev_type = device.type if isinstance(device, torch.device) else str(device).split(":", 1)[0]
    if dev_type == "cuda" and torch.cuda.is_available():
        return torch.amp.autocast("cuda", dtype=torch.float16)
    return contextlib.nullcontext()


class _IdentityNorm(nn.Module):
    """Bypass final RMSNorm when reading intermediate decoder block outputs via truncated layers."""

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return hidden_states


@contextlib.contextmanager
def truncated_layers(core: nn.Module, read_layer: int | None, num_layers: int) -> Iterator[None]:
    """Restrict decoder forward execution to layers `0..read_layer-1` matching `hidden_states[read_layer]`.

    In HuggingFace Transformers, `out.hidden_states[ell]` for `1 <= ell < L` is the output of
    decoder block `ell - 1` *before* `core.norm`, whereas `out.last_hidden_state` applies
    `core.norm`. When truncating to `read_layer < L`, we temporarily set `num_hidden_layers = read_layer`
    (or slice `core.layers` when per-layer embeddings depend on full `num_hidden_layers`, as in Gemma-4)
    and swap `core.norm` to `_IdentityNorm` so `out.last_hidden_state` equals full-model
    `out.hidden_states[read_layer]` bit-for-bit at ~`(read_layer / L)` compute cost.
    """
    if read_layer is None or int(read_layer) >= int(num_layers):
        yield
        return
    target = int(read_layer)
    if not 1 <= target < int(num_layers):
        raise ValueError(f"read_layer={target} must be in [1, {num_layers - 1}]")
    slice_layers = hasattr(core, "layers") and hasattr(core, "embed_tokens_per_layer")
    cfgs = [core.config]
    text_cfg = getattr(core.config, "text_config", None)
    if text_cfg is not None:
        cfgs.append(text_cfg)
    saved_n = [getattr(c, "num_hidden_layers", num_layers) for c in cfgs]
    saved_layers = core.layers if slice_layers else None
    has_norm = hasattr(core, "norm")
    saved_norm = core.norm if has_norm else None
    try:
        if slice_layers:
            core.layers = nn.ModuleList(list(saved_layers)[:target])
        else:
            for c in cfgs:
                c.num_hidden_layers = target
        if has_norm:
            core.norm = _IdentityNorm()
        yield
    finally:
        if has_norm:
            core.norm = saved_norm
        if slice_layers:
            core.layers = saved_layers
        else:
            for c, n in zip(cfgs, saved_n):
                c.num_hidden_layers = n


@contextlib.contextmanager
def attention_impl(config: Any, name: str) -> Iterator[None]:
    """Temporarily override `config._attn_implementation` (e.g. switch FA2 -> SDPA for 4D masks)."""
    if name == "sdpa":
        _disable_cudnn_sdp()
    old = getattr(config, "_attn_implementation", None)
    if old == name:
        yield
        return
    config._attn_implementation = name
    try:
        yield
    finally:
        config._attn_implementation = old


def max_head_dim(config: Any) -> int:
    dims = []
    for part in (config, getattr(config, "text_config", None)):
        if part is None:
            continue
        for name in ("head_dim", "global_head_dim"):
            if getattr(part, name, None):
                dims.append(int(getattr(part, name)))
        if getattr(part, "hidden_size", None) and getattr(part, "num_attention_heads", None):
            dims.append(int(part.hidden_size) // int(part.num_attention_heads))
    return max(dims) if dims else 0


def choose_attention(config: Any, *, allow_fa2: bool = True) -> str:
    """Use FlashAttention-2 when supported and compatible, otherwise PyTorch SDPA."""
    if not allow_fa2 or not torch.cuda.is_available():
        return "sdpa"
    if max_head_dim(config) > FA2_MAX_HEAD_DIM or torch.cuda.get_device_capability()[0] < 8:
        return "sdpa"
    try:
        import flash_attn  # noqa: F401
    except ImportError:
        return "sdpa"
    return "flash_attention_2"


def resolve_local_snapshot(hf_id: str, *, backbone_name: str | None = None) -> str:
    """Return local override or cached HF snapshot directory if present, else return `hf_id`."""
    if backbone_name:
        env_key = f"PROBETOK_MODEL_PATH_{backbone_name.upper()}"
        override = os.environ.get(env_key)
        if override:
            p = Path(override).expanduser()
            if p.is_dir():
                return str(p)
            raise FileNotFoundError(f"{env_key}={override!r} does not point to an existing directory")

    hub = Path(os.environ.get("HF_HUB_CACHE") or (Path(os.environ.get("HF_HOME", "~/.cache/huggingface")) / "hub")).expanduser()
    repo_dir = hub / f"models--{hf_id.replace('/', '--')}"
    snaps = sorted((repo_dir / "snapshots").glob("*")) if (repo_dir / "snapshots").is_dir() else []
    complete = [s for s in snaps if (s / "config.json").is_file() and any(s.glob("*.safetensors"))]
    if complete:
        return str(complete[-1])
    if snaps:
        return str(snaps[-1])
    return hf_id


def embed_scale_value(core: nn.Module) -> float | None:
    """Return Gemma-style scalar `embed_tokens.embed_scale` if present."""
    tokens = getattr(core, "embed_tokens", None)
    scale = getattr(tokens, "embed_scale", None) if tokens is not None else None
    if scale is None:
        return None
    if torch.is_tensor(scale):
        return float(scale.detach().float().reshape(-1)[0].item())
    return float(scale)


def dequantize_fp8_state(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Dequantize block-wise FP8 weights (`weight_scale_inv`) into fp16 (used by Ministral-3)."""
    out: dict[str, torch.Tensor] = {}
    for key, val in state.items():
        if key.endswith(".weight_scale_inv") or key.endswith(".activation_scale"):
            continue
        scale_key = f"{key}_scale_inv"
        if scale_key in state and val.dtype == torch.float8_e4m3fn:
            scale = state[scale_key].float()
            w = val.float()
            while scale.ndim < w.ndim:
                scale = scale.unsqueeze(-1)
            if scale.shape[-1] == 1 and scale.ndim == w.ndim:
                out[key] = (w * scale).to(torch.float16)
            else:
                # 2D block scaling: repeat each block factor cleanly and crop to weight shape
                expanded = scale
                for dim in range(w.ndim):
                    if expanded.shape[dim] != w.shape[dim]:
                        factor = (w.shape[dim] + expanded.shape[dim] - 1) // expanded.shape[dim]
                        expanded = expanded.repeat_interleave(factor, dim=dim)
                slices = tuple(slice(0, s) for s in w.shape)
                out[key] = (w * expanded[slices]).to(torch.float16)
        else:
            out[key] = val
    return out


def compute_embedding_stats(core: nn.Module) -> dict[str, float | None]:
    """Measure per-dimension token embedding std (`sigma_emb`) and mean token L2 norm."""
    tokens = getattr(core, "embed_tokens", None)
    if tokens is None or not hasattr(tokens, "weight"):
        raise RuntimeError("Core model lacks embed_tokens.weight")
    w32 = tokens.weight.detach().float()
    sigma = float(w32.std(dim=0, unbiased=False).mean().item())
    mean_norm = float(torch.linalg.vector_norm(w32, dim=1).mean().item())
    scale = embed_scale_value(core)
    if scale is not None:
        mean_norm *= scale
    return {
        "sigma_emb_measured": sigma,
        "token_mean_norm": mean_norm,
        "embed_scale": scale,
    }


@dataclass
class BackboneBundle:
    """Loaded frozen decoder wrapper together with its tokenizer and metadata."""

    backbone: "Backbone"
    model: nn.Module
    core: nn.Module
    tokenizer: Any
    device: torch.device
    dtype: torch.dtype
    hidden_size: int
    num_layers: int
    eos_token_ids: tuple[int, ...]
    sliding_window: int | None = None
    embed_scale: float | None = None


class InferenceMode:
    """Compatibility alias kept lightweight; GDN switching handled by Qwen35Backbone."""

    @staticmethod
    @contextlib.contextmanager
    def null():
        yield


class Backbone:
    """Base frozen causal LM wrapper handling incremental cache steps and rollbacks."""

    tokenizer_kwargs: dict[str, Any] = {"use_fast": True}

    def __init__(
        self,
        *,
        name: str,
        hf_id: str,
        kind: str,
        family: str,
        hidden_size: int,
        num_layers: int,
        has_ple: bool,
        supports_flash_attention_2: bool,
    ) -> None:
        self.name = name
        self.hf_id = hf_id
        self.kind = kind
        self.family = family
        self.hidden_size = int(hidden_size)
        self.num_layers = int(num_layers)
        self.has_ple = bool(has_ple)
        self.supports_flash_attention_2 = bool(supports_flash_attention_2)

    def _eos_ids(self, tokenizer: Any, model: nn.Module) -> tuple[int, ...]:
        raw = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
        if raw is None:
            raw = getattr(tokenizer, "eos_token_id", None)
        if raw is None:
            return ()
        if isinstance(raw, (list, tuple)):
            return tuple(int(x) for x in raw)
        return (int(raw),)

    def load(
        self,
        *,
        device: str | torch.device = "cuda",
        dtype: torch.dtype = torch.float16,
        attn: str = "auto",
        local_files_only: bool = False,
    ) -> BackboneBundle:
        _disable_cudnn_sdp()
        source = resolve_local_snapshot(self.hf_id, backbone_name=self.name)
        tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=local_files_only, **self.tokenizer_kwargs)
        cfg = AutoConfig.from_pretrained(source, local_files_only=local_files_only)
        impl = choose_attention(cfg, allow_fa2=self.supports_flash_attention_2) if attn == "auto" else attn
        model = AutoModelForCausalLM.from_pretrained(
            source,
            config=cfg,
            dtype=dtype,
            attn_implementation=impl,
            local_files_only=local_files_only,
        ).to(device)
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        core = getattr(model, "model", model)
        return BackboneBundle(
            backbone=self,
            model=model,
            core=core,
            tokenizer=tokenizer,
            device=next(core.parameters()).device,
            dtype=next(core.parameters()).dtype,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            eos_token_ids=self._eos_ids(tokenizer, model),
            embed_scale=embed_scale_value(core),
        )

    def core_kwargs(
        self,
        core: nn.Module,
        cache: Any,
        *,
        input_ids: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        per_layer_inputs: torch.Tensor | None = None,
        attention_mask: Any = None,
        position_ids: torch.Tensor | None = None,
        cache_position: torch.Tensor | None = None,
        output_hidden_states: bool = False,
    ) -> dict[str, Any]:
        if inputs_embeds is not None:
            q_len = int(inputs_embeds.shape[1])
            dev = inputs_embeds.device
        elif input_ids is not None:
            q_len = int(input_ids.shape[1])
            dev = input_ids.device
        else:
            raise ValueError("Provide either input_ids or inputs_embeds")

        past = cache_seq_len(cache) if cache is not None else 0
        if cache_position is None:
            cache_position = torch.arange(past, past + q_len, device=dev)
        if position_ids is None:
            position_ids = cache_position.unsqueeze(0)

        kw: dict[str, Any] = {
            "use_cache": True,
            "past_key_values": cache,
            "return_dict": True,
            "cache_position": cache_position,
            "position_ids": position_ids,
        }
        if inputs_embeds is not None:
            kw["inputs_embeds"] = inputs_embeds
        else:
            kw["input_ids"] = input_ids
        if attention_mask is not None:
            kw["attention_mask"] = attention_mask
        if output_hidden_states:
            kw["output_hidden_states"] = True

        params = inspect.signature(core.forward).parameters
        if "per_layer_inputs" in params and per_layer_inputs is not None:
            kw["per_layer_inputs"] = per_layer_inputs
        elif inputs_embeds is not None and self.has_ple and per_layer_inputs is None:
            raise RuntimeError("Gemma-4 inputs_embeds step requires explicit per_layer_inputs")
        return kw

    def scale_probe_embedding(self, bundle: BackboneBundle, emb: torch.Tensor) -> torch.Tensor:
        out = emb.to(device=bundle.device, dtype=bundle.dtype)
        scale = bundle.embed_scale
        if scale is not None and abs(scale - 1.0) > 1e-6:
            out = out * out.new_tensor(scale)
        return out

    def snapshot_cache(self, cache: Any) -> CacheSnapshot:
        return snapshot_cache(cache)

    def restore_cache(self, cache: Any, snap: CacheSnapshot) -> None:
        restore_cache(cache, snap)

    @contextlib.contextmanager
    def probe_kernel_context(self) -> Iterator[None]:
        yield

    @contextlib.contextmanager
    def fused_probe_context(self, q: int = 2) -> Iterator[None]:
        del q
        yield


class CheckpointRemapBackbone(Backbone):
    """Text-only loader extracting language-model weights from multimodal safetensors."""

    key_map: list[tuple[str, str]] = []

    @property
    def text_class(self):
        raise NotImplementedError

    def _remap_safetensors(self, snap_dir: Path) -> dict[str, torch.Tensor]:
        shards = sorted(snap_dir.glob("*.safetensors"))
        if not shards:
            raise FileNotFoundError(f"No safetensors shards in {snap_dir}")
        mapped: dict[str, torch.Tensor] = {}
        for shard in shards:
            with safe_open(str(shard), framework="pt") as handle:
                for key in handle.keys():
                    for src, dst in self.key_map:
                        if key.startswith(src):
                            mapped[dst + key[len(src) :]] = handle.get_tensor(key)
                            break
        if not any(k.startswith("model.") for k in mapped):
            raise RuntimeError(f"No weights matched key_map={self.key_map} in {snap_dir}")
        return dequantize_fp8_state(mapped)

    def load(
        self,
        *,
        device: str | torch.device = "cuda",
        dtype: torch.dtype = torch.float16,
        attn: str = "auto",
        local_files_only: bool = False,
    ) -> BackboneBundle:
        _disable_cudnn_sdp()
        source = resolve_local_snapshot(self.hf_id, backbone_name=self.name)
        snap = Path(source)
        if not snap.is_dir():
            if local_files_only:
                raise FileNotFoundError(
                    f"Local snapshot not found for {self.hf_id!r}. Run without --local-files-only "
                    f"to download from Hugging Face Hub or set PROBETOK_MODEL_PATH_{self.name.upper()}."
                )
            from huggingface_hub import snapshot_download

            source = snapshot_download(self.hf_id, local_files_only=False)
            snap = Path(source)
        tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=local_files_only, **self.tokenizer_kwargs)
        full_cfg = AutoConfig.from_pretrained(source, local_files_only=local_files_only)
        text_cfg = getattr(full_cfg, "text_config", full_cfg)
        impl = choose_attention(text_cfg, allow_fa2=self.supports_flash_attention_2) if attn == "auto" else attn
        text_cfg._attn_implementation = impl

        with no_init_weights():
            model = self.text_class(text_cfg)
        state = self._remap_safetensors(snap)
        missing, _ = model.load_state_dict(state, strict=False)
        missing_real = [k for k in missing if "inv_freq" not in k and k != "lm_head.weight"]
        if missing_real:
            raise RuntimeError(f"Missing weights after remap for {self.hf_id}: {missing_real[:10]}")
        if hasattr(model, "tie_weights"):
            model.tie_weights()
        model = model.to(dtype=dtype, device=device)
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        core = getattr(model, "model", model)
        return BackboneBundle(
            backbone=self,
            model=model,
            core=core,
            tokenizer=tokenizer,
            device=next(core.parameters()).device,
            dtype=next(core.parameters()).dtype,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            eos_token_ids=self._eos_ids(tokenizer, model),
            embed_scale=embed_scale_value(core),
        )
