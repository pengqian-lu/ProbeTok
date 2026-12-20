"""Qwen-3.5 9B hybrid Gated-DeltaNet + full-attention backbone loader."""
from __future__ import annotations

import contextlib
from typing import Any, Iterator

import torch
import torch.nn.functional as F

from .base import Backbone, BackboneBundle


def stream_causal_conv1d_from_state(
    hidden_states: torch.Tensor,
    conv_state: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    activation: str | None = None,
) -> torch.Tensor:
    """Continue causal depthwise conv1d for `T >= 1` using cached pre-conv window.

    Stock HuggingFace Transformers only uses the cached conv state when `seq_len == 1`,
    leaving multi-token continuations isolated from the prior prefix. Concatenating
    `conv_state` before `hidden_states` matches single-pass full-sequence convolution.
    """
    _, hidden_size, seq_len = hidden_states.shape
    hidden_states_new = torch.cat([conv_state, hidden_states], dim=-1).to(weight.dtype)
    out = F.conv1d(hidden_states_new, weight.unsqueeze(1), bias, padding=0, groups=hidden_size)
    out = out[:, :, -seq_len:]
    if activation in ("silu", "swish", None):
        out = F.silu(out)
    else:
        raise ValueError(f"Unsupported conv activation: {activation!r}")
    return out.to(hidden_states.dtype)


class Qwen35Backbone(Backbone):
    """Loader for `Qwen/Qwen3.5-9B` with hybrid FLA chunked prefill + recurrent probe support."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._probe_gdn_flag: list[bool] = [False]
        self._gdn_fused_q: list[int] = [0]

    def load(
        self,
        *,
        device: str | torch.device = "cuda",
        dtype: torch.dtype = torch.float16,
        attn: str = "sdpa",
        local_files_only: bool = False,
    ) -> BackboneBundle:
        bundle = super().load(device=device, dtype=dtype, attn="sdpa", local_files_only=local_files_only)
        self._install_gdn_runtime_patches(bundle.model)
        return bundle

    def gdn_layer_indices(self, bundle: BackboneBundle, *, max_layer: int | None = None) -> list[int]:
        cfg = getattr(bundle.core.config, "text_config", None) or bundle.core.config
        limit = bundle.num_layers if max_layer is None else int(max_layer)
        return [i for i, lt in enumerate(getattr(cfg, "layer_types", ())) if lt == "linear_attention" and i < limit]

    @contextlib.contextmanager
    def probe_kernel_context(self) -> Iterator[None]:
        """Use differentiable `torch_recurrent` GDN kernel during probe scoring and training."""
        prev = self._probe_gdn_flag[0]
        self._probe_gdn_flag[0] = True
        try:
            yield
        finally:
            self._probe_gdn_flag[0] = prev

    @contextlib.contextmanager
    def fused_probe_context(self, q: int = 2) -> Iterator[None]:
        """Expand GDN recurrent/conv states across `q` isolated query slots during fused forward."""
        prev = self._gdn_fused_q[0]
        self._gdn_fused_q[0] = int(q)
        try:
            yield
        finally:
            self._gdn_fused_q[0] = prev

    def _install_gdn_runtime_patches(self, model: torch.nn.Module) -> int:
        """Install GDN kernel routing and multi-token streaming cache continuation on each GDN layer."""
        import transformers.models.qwen3_5.modeling_qwen3_5 as qmod

        torch_rec = getattr(qmod, "torch_recurrent_gated_delta_rule", None)
        apply_pad_mask = getattr(qmod, "apply_mask_to_padding_states")
        flag = self._probe_gdn_flag
        fused_q = self._gdn_fused_q
        patched = 0

        for mod in model.modules():
            if type(mod).__name__ != "Qwen3_5GatedDeltaNet" or getattr(mod, "_probetok_gdn_patched", False):
                continue

            orig_chunk = mod.chunk_gated_delta_rule
            orig_fused = mod.recurrent_gated_delta_rule

            def _call_gdn(
                fn,
                query,
                key,
                value,
                g,
                beta,
                initial_state=None,
                output_final_state=False,
                use_qk_l2norm_in_kernel=False,
                kwargs=None,
            ):
                is_probe = flag[0]
                if initial_state is not None and is_probe:
                    initial_state = initial_state.clone()
                extra = dict(kwargs or {})
                if fn is torch_rec:
                    extra.pop("chunk_size", None)
                out, ht = fn(
                    query,
                    key,
                    value,
                    g=g,
                    beta=beta,
                    initial_state=initial_state,
                    output_final_state=output_final_state,
                    use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                    **extra,
                )
                if ht is not None and is_probe:
                    ht = ht.clone()
                return out, ht

            def _chunk_policy(
                query,
                key,
                value,
                g,
                beta,
                initial_state=None,
                output_final_state=False,
                use_qk_l2norm_in_kernel=False,
                _orig_chunk=orig_chunk,
                _orig_fused=orig_fused,
                **kwargs,
            ):
                if initial_state is None:
                    use = _orig_chunk
                elif flag[0] and torch_rec is not None:
                    use = torch_rec
                else:
                    use = _orig_fused
                return _call_gdn(
                    use, query, key, value, g, beta, initial_state, output_final_state, use_qk_l2norm_in_kernel, kwargs
                )

            def _recurrent_policy(
                query,
                key,
                value,
                g,
                beta,
                initial_state=None,
                output_final_state=False,
                use_qk_l2norm_in_kernel=False,
                _orig_fused=orig_fused,
                **kwargs,
            ):
                use = torch_rec if (flag[0] and torch_rec is not None) else _orig_fused
                return _call_gdn(
                    use, query, key, value, g, beta, initial_state, output_final_state, use_qk_l2norm_in_kernel, kwargs
                )

            mod.chunk_gated_delta_rule = _chunk_policy
            mod.recurrent_gated_delta_rule = _recurrent_policy

            def _gdn_single_forward(
                hidden_states: torch.Tensor,
                cache_params: Any = None,
                attention_mask: torch.Tensor | None = None,
                _mod=mod,
            ) -> torch.Tensor:
                hidden_states = apply_pad_mask(hidden_states, attention_mask)
                batch_size, seq_len, _ = hidden_states.shape

                use_precomputed_states = (
                    cache_params is not None and cache_params.has_previous_state(_mod.layer_idx) and seq_len == 1
                )

                if use_precomputed_states:
                    conv_state = cache_params.layers[_mod.layer_idx].conv_states
                    recurrent_state = cache_params.layers[_mod.layer_idx].recurrent_states

                mixed_qkv = _mod.in_proj_qkv(hidden_states).transpose(1, 2)
                z = _mod.in_proj_z(hidden_states).reshape(batch_size, seq_len, -1, _mod.head_v_dim)
                b = _mod.in_proj_b(hidden_states)
                a = _mod.in_proj_a(hidden_states)

                if use_precomputed_states:
                    mixed_qkv = _mod.causal_conv1d_update(
                        mixed_qkv,
                        conv_state,
                        _mod.conv1d.weight.squeeze(1),
                        _mod.conv1d.bias,
                        _mod.activation,
                    )
                else:
                    if cache_params is not None:
                        layer = cache_params.layers[_mod.layer_idx]
                        has_prev = layer.has_previous_state() if callable(layer.has_previous_state) else bool(layer.has_previous_state)
                        if has_prev:
                            mixed_qkv_pre = mixed_qkv
                            mixed_qkv = stream_causal_conv1d_from_state(
                                mixed_qkv,
                                layer.conv_states,
                                _mod.conv1d.weight.squeeze(1),
                                _mod.conv1d.bias,
                                _mod.activation,
                            )
                            cache_params.update_conv_state(mixed_qkv_pre, _mod.layer_idx)
                        else:
                            conv_init = mixed_qkv
                            pad_left = _mod.conv_kernel_size - mixed_qkv.shape[-1]
                            if pad_left > 0:
                                conv_init = F.pad(mixed_qkv, (pad_left, 0))
                            elif pad_left < 0:
                                conv_init = mixed_qkv[..., -_mod.conv_kernel_size :]
                            cache_params.update_conv_state(conv_init, _mod.layer_idx)
                            if _mod.causal_conv1d_fn is not None:
                                mixed_qkv = _mod.causal_conv1d_fn(
                                    x=mixed_qkv,
                                    weight=_mod.conv1d.weight.squeeze(1),
                                    bias=_mod.conv1d.bias,
                                    activation=_mod.activation,
                                    seq_idx=None,
                                )
                            else:
                                mixed_qkv = F.silu(_mod.conv1d(mixed_qkv)[:, :, :seq_len])
                    elif _mod.causal_conv1d_fn is not None:
                        mixed_qkv = _mod.causal_conv1d_fn(
                            x=mixed_qkv,
                            weight=_mod.conv1d.weight.squeeze(1),
                            bias=_mod.conv1d.bias,
                            activation=_mod.activation,
                            seq_idx=None,
                        )
                    else:
                        mixed_qkv = F.silu(_mod.conv1d(mixed_qkv)[:, :, :seq_len])

                mixed_qkv = mixed_qkv.transpose(1, 2)
                query, key, value = torch.split(mixed_qkv, [_mod.key_dim, _mod.key_dim, _mod.value_dim], dim=-1)
                query = query.reshape(batch_size, seq_len, -1, _mod.head_k_dim)
                key = key.reshape(batch_size, seq_len, -1, _mod.head_k_dim)
                value = value.reshape(batch_size, seq_len, -1, _mod.head_v_dim)

                beta = b.sigmoid()
                g = -_mod.A_log.float().exp() * F.softplus(a.float() + _mod.dt_bias)
                if _mod.num_v_heads // _mod.num_k_heads > 1:
                    rep = _mod.num_v_heads // _mod.num_k_heads
                    query = query.repeat_interleave(rep, dim=2)
                    key = key.repeat_interleave(rep, dim=2)

                if not use_precomputed_states:
                    init_state = None
                    if cache_params is not None:
                        rec_layer = cache_params.layers[_mod.layer_idx]
                        if getattr(rec_layer, "is_recurrent_states_initialized", False) and rec_layer.recurrent_states is not None:
                            init_state = rec_layer.recurrent_states
                    core_attn_out, last_recurrent_state = _mod.chunk_gated_delta_rule(
                        query,
                        key,
                        value,
                        g=g,
                        beta=beta,
                        initial_state=init_state,
                        output_final_state=cache_params is not None,
                        use_qk_l2norm_in_kernel=True,
                    )
                else:
                    core_attn_out, last_recurrent_state = _mod.recurrent_gated_delta_rule(
                        query,
                        key,
                        value,
                        g=g,
                        beta=beta,
                        initial_state=recurrent_state,
                        output_final_state=cache_params is not None,
                        use_qk_l2norm_in_kernel=True,
                    )

                if cache_params is not None:
                    cache_params.update_recurrent_state(last_recurrent_state, _mod.layer_idx)

                core_attn_out = _mod.norm(core_attn_out.reshape(-1, _mod.head_v_dim), z.reshape(-1, _mod.head_v_dim))
                return _mod.out_proj(core_attn_out.reshape(batch_size, seq_len, -1))

            def gdn_forward(
                hidden_states: torch.Tensor,
                cache_params: Any = None,
                attention_mask: torch.Tensor | None = None,
                _mod=mod,
                _single=_gdn_single_forward,
            ) -> torch.Tensor:
                q = fused_q[0]
                if q > 1:
                    if cache_params is None:
                        raise RuntimeError("Qwen3.5 fused GDN forward requires cache_params")
                    bsz, seq_len, dim = hidden_states.shape
                    if seq_len != q:
                        raise RuntimeError(f"Qwen3.5 fused GDN forward expected seq_len={q}, got {seq_len}")
                    layer = cache_params.layers[_mod.layer_idx]
                    if getattr(layer, "conv_states", None) is None or getattr(layer, "recurrent_states", None) is None:
                        raise RuntimeError("Qwen3.5 fused GDN forward requires pre-initialized recurrent cache states")
                    layer.conv_states = layer.conv_states.repeat_interleave(q, dim=0)
                    layer.recurrent_states = layer.recurrent_states.repeat_interleave(q, dim=0)
                    out = _single(
                        hidden_states.reshape(bsz * q, 1, dim),
                        cache_params=cache_params,
                        attention_mask=None,
                    )
                    keep = torch.arange(bsz, device=hidden_states.device) * q + (q - 1)
                    layer.conv_states = layer.conv_states.index_select(0, keep)
                    layer.recurrent_states = layer.recurrent_states.index_select(0, keep)
                    return out.reshape(bsz, q, dim)
                return _single(hidden_states, cache_params=cache_params, attention_mask=attention_mask)

            mod.forward = gdn_forward
            mod._probetok_gdn_patched = True
            patched += 1

        if patched == 0:
            raise RuntimeError("No Qwen3_5GatedDeltaNet layers found when installing GDN runtime patches")
        return patched
