"""Birkhoff-Loop Causal Language Model:
  - Inkling-style Looped Core (`4+8x3+4`, gate_rank=64, per-pass KV + sconv)
  - mHC-lite exact 24-permutation Birkhoff-von Neumann (or Sinkhorn mHC)
  - MHAR + InfiLoop Temporal Decay + ARLoop Sliding-Window Block AttnRes
  - DIFF V2 FlashAttention-native Differential Attention + v_0 Value Residual
  - Olmicro Peri-Norm + Scaled/Normed Embeddings + Zero-VRAM z-loss
  - DeepSeek Engram Single-Gather O(1) Conditional Memory + Grouped-MM Sparse MoE
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from ..config import ModelConfig
from .attn_res import BlockAttnRes
from .engram import EngramMemory, build_canonical_vocab_map
from .losses import chunked_linear_cross_entropy
from .mhc import ManifoldHyperConnection
from .moe import SparseMoE
from .primitives import (
    CausalShortConv,
    LayerKVCache,
    QwenGatedAttention,
    RMSNorm,
    RotaryEmbedding,
    SmearGate,
    SwiGLUFFN,
    build_norm,
)


class MTPHead(nn.Module):
    """DeepSeek-V3/V4 / MiMo-V2 Multi-Token Prediction (t+2) auxiliary head sharing lm_head."""

    def __init__(self, d_model: int, norm_eps: float = 1e-6) -> None:
        super().__init__()
        self.h_norm = RMSNorm(d_model, eps=norm_eps)
        self.e_norm = RMSNorm(d_model, eps=norm_eps)
        self.proj = nn.Linear(2 * d_model, d_model, bias=False)
        self.ffn = SwiGLUFFN(d_model, d_model * 2)
        self.out_norm = RMSNorm(d_model, eps=norm_eps)
        nn.init.normal_(self.proj.weight, std=0.02)

    def forward(self, h_t: torch.Tensor, next_tok_emb: torch.Tensor) -> torch.Tensor:
        """Fuse hidden state h_t [B, T-1, D] with ground-truth emb(x_{t+1}) -> h_{t+1}^MTP."""
        fused = self.proj(torch.cat([self.h_norm(h_t), self.e_norm(next_tok_emb)], dim=-1))
        return self.out_norm(fused + self.ffn(fused))


class AdaptiveExitGate(nn.Module):
    """Ouro-style (arXiv:2510.25741) learned per-pass halting gate with entropy regularization."""

    def __init__(self, d_model: int, norm_eps: float = 1e-6) -> None:
        super().__init__()
        self.norm = RMSNorm(d_model, eps=norm_eps)
        self.proj = nn.Linear(d_model, 1, bias=True)
        nn.init.zeros_(self.proj.weight)
        nn.init.constant_(self.proj.bias, -1.0)  # Moderate initial exit hazard (~0.27)

    def hazard(self, h: torch.Tensor) -> torch.Tensor:
        """Return per-token exit hazard probability q_p in (0, 1) of shape [B, T]."""
        return torch.sigmoid(self.proj(self.norm(h)).float()).squeeze(-1)


class CrossLoopGate(nn.Module):
    """Inkling 2 Mini-style low-rank (gate_rank=64) cross-loop message controller."""

    def __init__(self, d_model: int, gate_rank: int = 64, norm_eps: float = 1e-6) -> None:
        super().__init__()
        self.norm = RMSNorm(d_model, eps=norm_eps)
        self.down = nn.Linear(d_model, gate_rank, bias=False)
        self.up = nn.Linear(gate_rank, d_model, bias=True)
        self.pass_embed = nn.Parameter(torch.zeros(d_model))
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, x_streams: torch.Tensor, prev_summary: torch.Tensor) -> torch.Tensor:
        msg = self.up(F.silu(self.down(self.norm(prev_summary)))) + self.pass_embed.to(
            prev_summary.dtype
        )
        return x_streams + msg.unsqueeze(2)


class BirkhoffLoopLayer(nn.Module):
    """Single physical Transformer layer supporting mHC-lite / mHC, DIFF V2 / Gated GQA, & MoE."""

    def __init__(self, cfg: ModelConfig, layer_idx: int, use_moe_here: bool) -> None:
        super().__init__()
        self.cfg = cfg
        self.layer_idx = layer_idx
        self.use_mhc = cfg.use_mhc
        self.use_short_conv = cfg.use_short_conv

        self.attn_norm = build_norm(cfg.d_model, norm_type=cfg.norm_type, eps=cfg.norm_eps)
        self.attn_post_norm = (
            build_norm(cfg.d_model, norm_type=cfg.norm_type, eps=cfg.norm_eps)
            if cfg.use_peri_norm
            else None
        )
        self.attn = QwenGatedAttention(
            d_model=cfg.d_model,
            n_heads=cfg.n_heads,
            n_kv_heads=cfg.n_kv_heads,
            head_dim=cfg.head_dim,
            attention_type=cfg.attention_type,
            use_qk_norm=cfg.use_qk_norm,
            use_gated_attention=cfg.use_gated_attention,
            use_value_residual=cfg.use_value_residual,
            norm_eps=cfg.norm_eps,
        )

        self.ffn_norm = build_norm(cfg.d_model, norm_type=cfg.norm_type, eps=cfg.norm_eps)
        self.ffn_post_norm = (
            build_norm(cfg.d_model, norm_type=cfg.norm_type, eps=cfg.norm_eps)
            if cfg.use_peri_norm
            else None
        )
        if use_moe_here:
            self.ffn: nn.Module = SparseMoE(
                d_model=cfg.d_model,
                num_experts=cfg.moe_num_experts,
                top_k=cfg.moe_top_k,
                expert_hidden=cfg.moe_expert_hidden,
                shared_hidden=cfg.moe_shared_hidden,
                bias_lr=cfg.moe_bias_lr,
            )
        else:
            self.ffn = SwiGLUFFN(cfg.d_model, cfg.ffn_hidden)

        if cfg.use_short_conv:
            self.short_conv = CausalShortConv(cfg.d_model, kernel_size=cfg.short_conv_kernel)
        else:
            self.short_conv = None

        if cfg.use_mhc:
            self.mhc_attn = ManifoldHyperConnection(
                d_model=cfg.d_model,
                n_streams=cfg.mhc_streams,
                mode=cfg.mhc_mode,
                sinkhorn_iters=cfg.mhc_sinkhorn_iters,
                alpha_init=cfg.mhc_alpha_init,
                norm_eps=cfg.norm_eps,
            )
            self.mhc_ffn = ManifoldHyperConnection(
                d_model=cfg.d_model,
                n_streams=cfg.mhc_streams,
                mode=cfg.mhc_mode,
                sinkhorn_iters=cfg.mhc_sinkhorn_iters,
                alpha_init=cfg.mhc_alpha_init,
                norm_eps=cfg.norm_eps,
            )

    def forward(
        self,
        x_streams: torch.Tensor,
        rope: RotaryEmbedding,
        kv_cache: LayerKVCache | None = None,
        v0: torch.Tensor | None = None,
        track_max_logit: bool = False,
        collect_mhc_stats: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor] | None]:
        """Run one attention + FFN/MoE pass over x_streams [B, T, S, D].

        Returns (x_streams_next, v_cur [B, n_kv_heads, T, head_dim], optional mHC telemetry).
        """
        stats: dict[str, torch.Tensor] | None = {} if collect_mhc_stats else None

        # --- Sublayer 1: Attention (+ optional causal short conv) ---
        if self.use_mhc:
            h_pre, h_post, h_res = self.mhc_attn.compute_mappings(x_streams)
            h_in = self.mhc_attn.read(x_streams, h_pre)
        else:
            h_in = x_streams[:, :, 0, :]

        h_norm = self.attn_norm(h_in)
        if self.short_conv is not None:
            prev_conv = None if kv_cache is None else kv_cache.conv_state
            h_norm, next_conv = self.short_conv(h_norm, conv_state=prev_conv)
            if kv_cache is not None:
                kv_cache.conv_state = next_conv

        attn_out, v_cur = self.attn(
            h_norm,
            rope=rope,
            kv_cache=kv_cache,
            v0=v0,
            track_max_logit=track_max_logit,
        )
        if self.attn_post_norm is not None:
            attn_out = self.attn_post_norm(attn_out)

        if self.use_mhc:
            x_streams = self.mhc_attn.write(x_streams, attn_out, h_post, h_res)
            if stats is not None:
                stats["h_res_attn"] = h_res.detach().mean(dim=(0, 1))
        else:
            x_streams = x_streams + attn_out.unsqueeze(2)

        # --- Sublayer 2: FFN or Sparse MoE ---
        if self.use_mhc:
            h_pre, h_post, h_res = self.mhc_ffn.compute_mappings(x_streams)
            h_in = self.mhc_ffn.read(x_streams, h_pre)
        else:
            h_in = x_streams[:, :, 0, :]

        ffn_out = self.ffn(self.ffn_norm(h_in))
        if self.ffn_post_norm is not None:
            ffn_out = self.ffn_post_norm(ffn_out)

        if self.use_mhc:
            x_streams = self.mhc_ffn.write(x_streams, ffn_out, h_post, h_res)
            if stats is not None:
                stats["h_res_ffn"] = h_res.detach().mean(dim=(0, 1))
        else:
            x_streams = x_streams + ffn_out.unsqueeze(2)

        return x_streams, v_cur, stats


@dataclass
class PassCache:
    """Complete per-logical-visit KV + short-conv + Engram + SmearGate rolling history cache."""

    layer_caches: list[LayerKVCache]
    engram_conv_states: dict[int, torch.Tensor | None] = field(default_factory=dict)
    recent_tokens: torch.Tensor | None = None
    smear_state: torch.Tensor | None = None

    @classmethod
    def create(cls, cfg: ModelConfig) -> PassCache:
        return cls(
            layer_caches=[LayerKVCache() for _ in range(cfg.n_logical_layers)],
            engram_conv_states={idx: None for idx in cfg.engram_layers},
            recent_tokens=None,
            smear_state=None,
        )


class BirkhoffLoopLM(nn.Module):
    """Looped-depth Causal Language Model with Birkhoff-polytope hyper-connections."""

    def __init__(self, cfg: ModelConfig, build_canonical_vocab: bool = False) -> None:
        super().__init__()
        self.cfg = cfg
        self.n_streams = cfg.active_streams

        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.embed_scale = math.sqrt(cfg.d_model) if cfg.use_embed_norm else 1.0
        self.embed_norm = (
            build_norm(cfg.d_model, norm_type=cfg.norm_type, eps=cfg.norm_eps)
            if cfg.use_embed_norm
            else None
        )
        self.smear_gate = SmearGate(cfg.d_model) if cfg.use_smear_gate else None
        self.rope = RotaryEmbedding(
            head_dim=cfg.head_dim,
            max_seq_len=cfg.max_seq_len,
            theta=cfg.rope_theta,
        )

        def _use_moe(phys_idx: int) -> bool:
            return cfg.use_moe and phys_idx >= cfg.moe_start_layer

        self.prelude_layers = nn.ModuleList(
            [BirkhoffLoopLayer(cfg, i, _use_moe(i)) for i in range(cfg.n_prelude_layers)]
        )
        core_offset = cfg.n_prelude_layers
        self.core_layers = nn.ModuleList(
            [
                BirkhoffLoopLayer(cfg, core_offset + i, _use_moe(core_offset + i))
                for i in range(cfg.n_core_layers)
            ]
        )
        coda_offset = core_offset + cfg.n_core_layers
        self.coda_layers = nn.ModuleList(
            [
                BirkhoffLoopLayer(cfg, coda_offset + i, _use_moe(coda_offset + i))
                for i in range(cfg.n_coda_layers)
            ]
        )

        if cfg.n_core_layers > 0 and cfg.num_passes > 1:
            self.cross_loop_gates = nn.ModuleList(
                [
                    CrossLoopGate(
                        d_model=cfg.d_model,
                        gate_rank=cfg.cross_loop_gate_rank,
                        norm_eps=cfg.norm_eps,
                    )
                    for _ in range(cfg.num_passes)
                ]
            )
        else:
            self.cross_loop_gates = nn.ModuleList()

        if cfg.use_block_attn_res:
            n_blocks = max(
                1, (cfg.n_logical_layers + cfg.attn_res_block_size - 1) // cfg.attn_res_block_size
            )
            self.block_attn_res = nn.ModuleList(
                [
                    BlockAttnRes(
                        cfg.d_model,
                        n_heads=cfg.attn_res_heads,
                        window=cfg.attn_res_window,
                        use_infiloop_decay=cfg.use_infiloop_decay,
                        norm_eps=cfg.norm_eps,
                    )
                    for _ in range(n_blocks)
                ]
            )
        else:
            self.block_attn_res = nn.ModuleList()

        self.engrams = nn.ModuleDict()
        if cfg.use_engram and cfg.engram_layers:
            canon_map = (
                build_canonical_vocab_map(cfg.vocab_size, tokenizer_name=cfg.tokenizer_name)
                if build_canonical_vocab
                else None
            )
            for logical_idx in cfg.engram_layers:
                if 0 <= logical_idx < cfg.n_logical_layers:
                    self.engrams[str(logical_idx)] = EngramMemory(
                        d_model=cfg.d_model,
                        vocab_size=cfg.vocab_size,
                        engram_dim=cfg.engram_dim,
                        num_heads=cfg.engram_num_heads,
                        table_size=cfg.engram_table_size,
                        orders=cfg.engram_orders,
                        gate_bias_init=cfg.engram_gate_bias_init,
                        norm_eps=cfg.norm_eps,
                        canonical_map=canon_map,
                    )

        self.final_norm = build_norm(cfg.d_model, norm_type=cfg.norm_type, eps=cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight

        self.mtp_head = MTPHead(cfg.d_model, norm_eps=cfg.norm_eps) if cfg.use_mtp else None
        self.exit_gate = (
            AdaptiveExitGate(cfg.d_model, norm_eps=cfg.norm_eps)
            if (cfg.use_exit_gate and cfg.n_core_layers > 0 and cfg.num_passes > 1)
            else None
        )

        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.normal_(self.tok_emb.weight, std=0.02)
        if not self.cfg.tie_embeddings:
            nn.init.normal_(self.lm_head.weight, std=0.02)
        scale = (2.0 * max(1, self.cfg.n_logical_layers)) ** -0.5
        for layer in [*self.prelude_layers, *self.core_layers, *self.coda_layers]:
            nn.init.normal_(layer.attn.w_qkv.weight, std=0.02)
            nn.init.normal_(layer.attn.w_o.weight, std=0.02 * scale)
            if isinstance(layer.ffn, SwiGLUFFN):
                nn.init.normal_(layer.ffn.w_gate_up.weight, std=0.02)
                nn.init.normal_(layer.ffn.w_down.weight, std=0.02 * scale)
            elif isinstance(layer.ffn, SparseMoE):
                nn.init.normal_(layer.ffn.router.weight, std=0.02)
                nn.init.normal_(layer.ffn.w_gate_up, std=0.02)
                nn.init.normal_(layer.ffn.w_down, std=0.02 * scale)
                if layer.ffn.shared_expert is not None:
                    nn.init.normal_(layer.ffn.shared_expert.w_gate_up.weight, std=0.02)
                    nn.init.normal_(layer.ffn.shared_expert.w_down.weight, std=0.02 * scale)

    def _logical_schedule(
        self,
        num_passes_override: int | None = None,
    ) -> list[tuple[str, int, BirkhoffLoopLayer]]:
        passes = self.cfg.num_passes if num_passes_override is None else max(0, num_passes_override)
        schedule: list[tuple[str, int, BirkhoffLoopLayer]] = []
        for layer in self.prelude_layers:
            schedule.append(("prelude", 0, layer))
        if len(self.core_layers) > 0:
            for p in range(passes):
                for layer in self.core_layers:
                    schedule.append(("core", p, layer))
        for layer in self.coda_layers:
            schedule.append(("coda", 0, layer))
        return schedule

    def _prepare_engram_tokens(
        self,
        input_ids: torch.Tensor,
        past_cache: PassCache | None,
    ) -> tuple[torch.Tensor, int]:
        max_order = max(self.cfg.engram_orders) if self.cfg.engram_orders else 1
        hist_len = max(0, max_order - 1)
        if past_cache is None or hist_len == 0:
            return input_ids, 0
        if past_cache.recent_tokens is None:
            prefix_len = 0
            full_ids = input_ids
        else:
            prefix_len = past_cache.recent_tokens.shape[1]
            full_ids = torch.cat([past_cache.recent_tokens, input_ids], dim=1)
        past_cache.recent_tokens = full_ids[:, -hist_len:].detach()
        return full_ids, prefix_len

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
        past_cache: PassCache | None = None,
        return_hidden_states: bool = False,
        return_telemetry: bool = False,
        track_max_logit: bool = False,
        num_passes_override: int | None = None,
        return_logits: bool | None = None,
    ) -> dict[str, Any]:
        bsz, seq_len = input_ids.shape
        x = self.tok_emb(input_ids)
        if x.is_cuda and torch.is_autocast_enabled("cuda"):
            x = x.to(torch.get_autocast_dtype("cuda"))
        elif x.device.type == "cpu" and torch.is_autocast_enabled("cpu"):
            x = x.to(torch.get_autocast_dtype("cpu"))
        if self.embed_norm is not None:
            x = self.embed_norm(x * self.embed_scale)
        if self.smear_gate is not None:
            prev_smear = None if past_cache is None else past_cache.smear_state
            x, next_smear = self.smear_gate(x, prev_emb=prev_smear)
            if past_cache is not None:
                past_cache.smear_state = next_smear
        x_streams = x.unsqueeze(2).expand(bsz, seq_len, self.n_streams, self.cfg.d_model).clone()

        engram_ids, engram_prefix = self._prepare_engram_tokens(input_ids, past_cache)

        completed_blocks: list[torch.Tensor] = []
        block_size = max(1, self.cfg.attn_res_block_size)
        hidden_visits: list[torch.Tensor] = []
        pass_end_states: list[torch.Tensor] = []
        telemetry: dict[str, Any] = {
            "visit_norms": [],
            "mhc_h_res": [],
            "attn_res_weights": [],
            "engram_gates": {},
        }

        schedule = self._logical_schedule(num_passes_override=num_passes_override)
        prev_pass_idx = -1
        prev_core_summary: torch.Tensor | None = None
        v0_anchor: torch.Tensor | None = None  # ARLoop (Nov 2026) first-layer value residual
        core_len = len(self.core_layers)
        core_seen_in_pass = 0

        for logical_idx, (stage, pass_idx, layer) in enumerate(schedule):
            if self.cfg.use_block_attn_res and logical_idx > 0 and (logical_idx % block_size == 0):
                completed_blocks.append(x_streams)
                blk_id = min(logical_idx // block_size, len(self.block_attn_res) - 1)
                if return_telemetry:
                    x_streams, w_blk = self.block_attn_res[blk_id](
                        completed_blocks[:-1], completed_blocks[-1], return_weights=True
                    )
                    telemetry["attn_res_weights"].append(w_blk.detach().mean(dim=(1, 2, 3)).cpu())
                else:
                    x_streams = self.block_attn_res[blk_id](
                        completed_blocks[:-1], completed_blocks[-1], return_weights=False
                    )

            if stage == "core" and pass_idx != prev_pass_idx:
                if len(self.cross_loop_gates) > 0:
                    gate_idx = min(pass_idx, len(self.cross_loop_gates) - 1)
                    summary = x_streams.mean(dim=2) if prev_core_summary is None else prev_core_summary
                    x_streams = self.cross_loop_gates[gate_idx](x_streams, summary)
                prev_pass_idx = pass_idx
                core_seen_in_pass = 0

            engram_key = str(logical_idx)
            if engram_key in self.engrams:
                engram_mod = self.engrams[engram_key]
                h_summary = x_streams.mean(dim=2)
                prev_e_conv = None if past_cache is None else past_cache.engram_conv_states.get(logical_idx)
                delta_e, alpha_e, next_e_conv = engram_mod(
                    h_summary,
                    engram_ids,
                    conv_state=prev_e_conv,
                    token_prefix_len=engram_prefix,
                )
                if past_cache is not None:
                    past_cache.engram_conv_states[logical_idx] = next_e_conv
                x_streams = x_streams + delta_e.unsqueeze(2)
                if return_telemetry:
                    telemetry["engram_gates"][logical_idx] = float(alpha_e.detach().mean().item())

            kv = None if past_cache is None else past_cache.layer_caches[logical_idx]
            cur_v0 = v0_anchor if (self.cfg.use_value_residual and logical_idx > 0) else None

            if self.cfg.gradient_checkpointing and self.training and past_cache is None:
                if cur_v0 is None:
                    def _run_first(
                        xs: torch.Tensor, _layer: BirkhoffLoopLayer = layer
                    ) -> tuple[torch.Tensor, torch.Tensor]:
                        out, v_c, _ = _layer(
                            xs,
                            rope=self.rope,
                            kv_cache=None,
                            v0=None,
                            track_max_logit=track_max_logit,
                            collect_mhc_stats=False,
                        )
                        return out, v_c

                    x_streams, v_cur = checkpoint(_run_first, x_streams, use_reentrant=False)
                else:
                    def _run_with_v0(
                        xs: torch.Tensor, v_ref: torch.Tensor, _layer: BirkhoffLoopLayer = layer
                    ) -> torch.Tensor:
                        out, _, _ = _layer(
                            xs,
                            rope=self.rope,
                            kv_cache=None,
                            v0=v_ref,
                            track_max_logit=track_max_logit,
                            collect_mhc_stats=False,
                        )
                        return out

                    x_streams = checkpoint(_run_with_v0, x_streams, cur_v0, use_reentrant=False)
                    v_cur = None
                layer_stats = None
            else:
                x_streams, v_cur, layer_stats = layer(
                    x_streams,
                    rope=self.rope,
                    kv_cache=kv,
                    v0=cur_v0,
                    track_max_logit=track_max_logit,
                    collect_mhc_stats=return_telemetry,
                )

            if logical_idx == 0 and v_cur is not None:
                v0_anchor = v_cur

            if stage == "core":
                prev_core_summary = x_streams.mean(dim=2)
                core_seen_in_pass += 1
                if core_seen_in_pass == core_len:
                    pass_end_states.append(prev_core_summary)

            if return_hidden_states:
                hidden_visits.append(x_streams.mean(dim=2))
            if return_telemetry:
                telemetry["visit_norms"].append(
                    float(x_streams.detach().float().norm(dim=-1).mean().item())
                )
                if layer_stats and "h_res_attn" in layer_stats:
                    telemetry["mhc_h_res"].append(
                        {
                            "logical_idx": logical_idx,
                            "attn": layer_stats["h_res_attn"].cpu(),
                            "ffn": layer_stats["h_res_ffn"].cpu(),
                        }
                    )

        h_final = self.final_norm(x_streams.mean(dim=2))

        # Use Cut-CE style chunked linear cross-entropy when training w/o explicit logit request
        need_logits = (targets is None) if return_logits is None else return_logits
        use_chunked = (
            self.cfg.use_chunked_ce and (targets is not None) and (not need_logits)
        )

        logits = None
        loss = None
        z_w = self.cfg.z_loss_weight if self.training else 0.0
        if use_chunked:
            loss = chunked_linear_cross_entropy(
                h_final,
                self.lm_head.weight,
                targets,
                chunk_size=self.cfg.ce_chunk_size,
                z_loss_weight=z_w,
            )
        else:
            logits = self.lm_head(h_final)
            if targets is not None:
                logits_f = logits.reshape(-1, logits.size(-1)).float()
                targets_f = targets.reshape(-1)
                loss = F.cross_entropy(logits_f, targets_f, ignore_index=-100)
                if z_w > 0.0:
                    valid = (targets_f != -100).float()
                    lse = torch.logsumexp(logits_f, dim=-1)
                    loss = loss + z_w * ((lse * lse) * valid).sum() / valid.sum().clamp_min(1.0)

        # Auxiliary losses strictly during training when targets are supplied
        if targets is not None and self.training:
            # 1. DeepSeek-V3/V4 Multi-Token Prediction (t+2) auxiliary supervision
            if self.mtp_head is not None and seq_len > 1 and self.cfg.mtp_loss_weight > 0.0:
                valid_next = targets[:, :-1] != -100
                safe_next_ids = torch.where(
                    valid_next, targets[:, :-1], torch.zeros_like(targets[:, :-1])
                )
                next_emb = self.tok_emb(safe_next_ids).detach().to(h_final.dtype)
                h_mtp = self.mtp_head(h_final[:, :-1, :], next_emb)
                mtp_targets = targets[:, 1:]
                mtp_loss = chunked_linear_cross_entropy(
                    h_mtp, self.lm_head.weight, mtp_targets, chunk_size=self.cfg.ce_chunk_size
                )
                loss = loss + self.cfg.mtp_loss_weight * mtp_loss

            # 2. Ouro Adaptive Exit Gate: per-pass survival distribution + entropy-regularized deep supervision
            if self.exit_gate is not None and len(pass_end_states) > 1 and self.cfg.exit_loss_weight > 0.0:
                n_p = len(pass_end_states)
                survival = torch.ones((bsz, seq_len), device=h_final.device, dtype=torch.float32)
                exit_probs_list: list[torch.Tensor] = []
                for p_idx in range(n_p):
                    if p_idx < n_p - 1:
                        q_p = self.exit_gate.hazard(pass_end_states[p_idx])
                        p_exit = survival * q_p
                        survival = survival * (1.0 - q_p)
                    else:
                        p_exit = survival
                    exit_probs_list.append(p_exit)
                exit_probs = torch.stack(exit_probs_list, dim=0).clamp_min(1e-7)  # [P, B, T]
                # Deep supervision on intermediate passes weighted by mean exit probability
                aux_ce = torch.zeros((), device=h_final.device, dtype=torch.float32)
                for p_idx in range(n_p - 1):
                    w_p = exit_probs[p_idx].mean()
                    h_p = self.final_norm(pass_end_states[p_idx])
                    ce_p = chunked_linear_cross_entropy(
                        h_p, self.lm_head.weight, targets, chunk_size=self.cfg.ce_chunk_size
                    )
                    aux_ce = aux_ce + w_p * ce_p
                # Entropy regularization prevents trivial collapse to always exiting at Pass 1 or Pass K
                entropy = -(exit_probs * exit_probs.log()).sum(dim=0).mean()
                loss = loss + self.cfg.exit_loss_weight * aux_ce - self.cfg.exit_entropy_weight * entropy
                if return_telemetry:
                    telemetry["exit_probs"] = exit_probs.detach().mean(dim=(1, 2)).cpu().tolist()

        result: dict[str, Any] = {"logits": logits, "loss": loss}
        if return_hidden_states:
            result["hidden_states"] = hidden_visits
        if return_telemetry:
            result["telemetry"] = telemetry
        return result

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int = 64,
        temperature: float = 0.8,
        top_k: int = 50,
    ) -> torch.Tensor:
        self.eval()
        cache = PassCache.create(self.cfg)
        out = self.forward(prompt_ids, past_cache=cache)
        generated = prompt_ids
        next_logits = out["logits"][:, -1, :]

        for _ in range(max_new_tokens):
            if temperature <= 0.0:
                next_tok = torch.argmax(next_logits, dim=-1, keepdim=True)
            else:
                scaled = next_logits / temperature
                if top_k > 0:
                    vals, _ = torch.topk(scaled, min(top_k, scaled.size(-1)))
                    scaled = scaled.masked_fill(scaled < vals[:, [-1]], float("-inf"))
                probs = F.softmax(scaled, dim=-1)
                next_tok = torch.multinomial(probs, num_samples=1)
            generated = torch.cat([generated, next_tok], dim=1)
            out = self.forward(next_tok, past_cache=cache)
            next_logits = out["logits"][:, -1, :]
        return generated

    def param_summary(self) -> dict[str, Any]:
        total_params = sum(p.numel() for p in self.parameters())
        engram_params = sum(p.numel() for p in self.engrams.parameters())
        emb_params = self.tok_emb.weight.numel()

        def _layer_active_params(layer: BirkhoffLoopLayer) -> int:
            total_l = sum(p.numel() for p in layer.parameters())
            if isinstance(layer.ffn, SparseMoE):
                moe = layer.ffn
                routed_total = moe.w_gate_up.numel() + moe.w_down.numel()
                routed_active = int(routed_total * (moe.top_k / moe.num_experts))
                return total_l - routed_total + routed_active
            return total_l

        prelude_act = sum(_layer_active_params(layer) for layer in self.prelude_layers)
        core_act = sum(_layer_active_params(layer) for layer in self.core_layers)
        coda_act = sum(_layer_active_params(layer) for layer in self.coda_layers)

        active_single_pass = emb_params + prelude_act + core_act + coda_act
        effective_looped_active = (
            emb_params + prelude_act + core_act * self.cfg.num_passes + coda_act
        )
        est_flops_per_token = 6 * max(1, effective_looped_active - emb_params)

        return {
            "total_params": total_params,
            "engram_params": engram_params,
            "backbone_physical_params": total_params - engram_params,
            "active_params_single_pass": active_single_pass,
            "effective_active_params_looped": effective_looped_active,
            "physical_layers": self.cfg.n_physical_layers,
            "logical_layers": self.cfg.n_logical_layers,
            "est_train_flops_per_token": est_flops_per_token,
        }
