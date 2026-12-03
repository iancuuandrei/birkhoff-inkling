# Architecture & Systems Specification — Birkhoff-Loop

## 1. Tensor Contracts & Mixed-Precision Boundaries

| Stage | Tensor Shape | Compute Precision | Notes |
| :--- | :--- | :---: | :--- |
| Scaled + Normed Emb $\to$ `SmearGate` $\to$ Stream Lift | `[B, T, n, D]` (`n=4` w/ mHC-lite, `1` w/o) | `bf16` | `rms_norm(embed(x)*sqrt(D))` + 1-token causal smear + stream lift |
| `mHC-lite` Fused `phi_all` + BvN Matmul | `[B, T, n*D] -> [B, T, 24] @ [24, 16]` | `fp32` softmax / `bf16` | Exact `<1e-6` doubly stochasticity (`mode="bvn"`); fused Triton mix+scatter |
| `Peri-Norm` (`attn_norm` / `attn_post_norm` / `ffn_post_norm`) | `[B, T, D]` | `bf16` (native `F.rms_norm`) | Bounds residual branch deltas across all 32 looped visits |
| `MHAR + InfiLoop + ARLoop` Block AttnRes | `[W, B, T, n, H, d_h] -> [W, B, T, n, H]` | **`fp32`** | `H=8` subspace heads, learned temporal decay, sliding window `W=4` |
| `DIFF V2` Attention (`w_qkv`, SDPA, `w_o`) | `Q: [B, 2h, T, d_h]`, `K/V: [B, h_kv, T, d_h]` | `bf16` / optional `fp8` | Native `enable_gqa=True`, fused Triton cancel+transpose, $v_0$ anchor |
| `EngramMemory` Hash Gather + Gate | `[B, T, H_tot] -> [B, T, D]` | `int64` idx / `bf16` | Tokenizer-agnostic NFKC map; fused Triton/C++20 hash + 1 mega-table gather |
| `SparseMoE` Router Softmax & Dispatch | `[N, E]` / `[N*k, D]` | **`fp32` router** / `bf16` GEMM | `torch._grouped_mm` (2 launches on CUDA); deferred post-step bias update |
| Chunked Linear CE + Zero-VRAM `z-loss` | `[chunk=1024, V]` | **`fp32` loss** / `bf16` grad | Exact analytical `CE + 1e-5 * logsumexp^2`; cuts peak VRAM ~40–50% |
| `MTPHead` ($t+2$) & `AdaptiveExitGate` | `[B, T-1, D]` / `[P, B, T]` | `bf16` / `fp32` hazards | Shares `lm_head`; training-only auxiliary supervision |
| `NorMuon` + `Dion3` Gram-NS + `CWD` | `[m, m]` Gram | `bf16` GNS / `fp32` moments | 2 rectangular GEMMs vs 10; full-rank `dion_fraction=1.0` default on 1 GPU |

---

## 2. Per-Pass Cache Contract (`PassCache`)

Mirroring Thinking Machines' *Inkling 2 Mini* (Nov 2026), loop passes **do not share KV or `sconv` states** because latent representations evolve semantically across Pass 1 (parse), Pass 2 (compute), and Pass 3 (verify):

- `PassCache.layer_caches`: list of `L_logical` independent `LayerKVCache(k, v, conv_state)` slots.
- `PassCache.recent_tokens`: trailing `max_order - 1` token IDs so `EngramMemory` computes identical causal $N$-gram hashes during single-token decoding as during full-sequence prefill.
- `PassCache.smear_state`: trailing 1-token embedding state `[B, 1, D]` for exact `SmearGate` incremental decoding.
- Verified to `< 1e-4` numerical equivalence in `tests/test_end_to_end.py::test_kv_cache_exact_equivalence_across_loops_and_engram` and `tests/test_stability_and_eval.py::test_olmicro_peri_norm_and_embed_norm_kv_cache_parity` with `Peri-Norm + embed_norm + SmearGate + DIFF V2 + v_0 + mHC-lite + MHAR/InfiLoop/ARLoop + Engram` all active.

---

## 3. Parameter Routing Split (`NorMuon` Gram-NS vs. Fused `AdamW + CWD`)

| Parameter Group | Optimizer | Weight Decay | Rationale |
| :--- | :--- | :---: | :--- |
| 2D hidden linear weights (`w_qkv`, `w_o`, `w_gate_up`, `w_down`) | `PolarExpressMuon` (`use_gram_ns=True`, `use_normuon=True`, `use_cautious_wd=True`) | `0.01` (`CWD`) | Gram-space spectral steepest descent + Frobenius-preserving row scaling |
| 3D MoE expert weights (`w_gate_up`, `w_down`) | `PolarExpressMuon` (`use_gram_ns=True`, `use_normuon=True`) | `0.01` (`CWD`) | Batched per-expert 2D Gram orthogonalization |
| Engram hash tables (`engrams.*.tables.weight`) | `AdamW (fused)` (`engram_lr`) | `0.0` | Sparse lookup rows must never be orthogonalized or decayed |
| Embeddings, `lm_head`, `mHC`, `BlockAttnRes`, `CrossLoopGate`, `router`, `w_lambda`, `w_gate`, `v_res_logit`, `smear_gate`, `mtp_head`, `exit_gate`, `embed_norm`, Peri-Norms/Derf, convs | `AdamW (fused)` (`adamw_lr`) | `0.01` (2D) / `0.0` (1D/emb) | Preserves exact calibration of gating, decay, norms, & manifold scalars |

---

## 4. Iso-FLOPs Ablation Matrix & Single-GPU Scaling Presets

| ID | Preset | Tokenizer (`V`) | Phys $\to$ Log | Total Params | Engram | 1-Pass Active | Eff. Looped Active | Tokens | Purpose |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **A1** | `baseline-dense-32l` | `gpt2` (`50,304`) | 32 $\to$ 32 | **264.1M** | 0.0M | 259.4M | **259.4M** | 2B | Iso-FLOPs/tok dense baseline (2× weights) |
| **A2** | `baseline-dense-16l` | `gpt2` (`50,304`) | 16 $\to$ 16 | **153.7M** | 0.0M | 149.0M | **149.0M** | 4B | Iso-Params & Iso-Total-FLOPs baseline |
| **A3** | `ablation-loop` | `gpt2` (`50,304`) | 16 $\to$ 32 | **154.0M** | 0.0M | 149.0M | **259.4M** | 2B | Looped `4+8×3+4` + `MHAR/InfiLoop/ARLoop` |
| **A4** | `ablation-mhc-loop` | `gpt2` (`50,304`) | 16 $\to$ 32 | **157.3M** | 0.0M | 152.2M | **265.8M** | 2B | `+ mHC-lite` (exact 24-perm BvN streams) |
| **A5** | `ablation-full` | `gpt2` (`50,304`) | 16 $\to$ 32 | **184.8M** | 27.5M | 152.2M | **265.8M** | 2B | Full Birkhoff-Loop (`+ Engram`) |
| **S1** | `scale-1.2b-moe` | `SmolLM2` (`49,152`) | 16 $\to$ 32 | **1.27B** | 205.5M | 263.5M | **478.3M** | 15B | 20E top-2 MoE + Engram + 2-Stage WSD `ClimbMix` |
| **S2** | `scale-2.0b-moe` | `SmolLM2` (`49,152`) | 16 $\to$ 32 | **1.99B** | 342.1M | 391.4M | **722.9M** | 30B | 20E top-2 MoE + Engram + 2-Stage WSD `ClimbMix` |

*(Note: `Total Params` includes training-only `MTPHead` (~4.7M on 768d / ~8.4M on 1024d) and `AdaptiveExitGate`, which are discarded at inference and excluded from `Eff. Looped Active`.)*

---

## 5. Single-GPU Hardware & Kernel Engineering (`H100 sm_90` vs. `RTX PRO 6000 sm_120`)

1. **Blackwell Workstation (`sm_120`, RTX PRO 6000 96 GB) vs. Datacenter Blackwell (`sm_100`, B200):**
   - `sm_120` uses SM80-style `mma.sync` + TMA (**no `tcgen05`, no TMEM, no Hopper `WGMMA`**) and has **~99 KB shared memory/SM** (vs. H100's 228 KB).
   - Therefore `birkhoff-loop` uses **PyTorch native SDPA (cuDNN / FlashAttention-2)** and **compact register/small-tile Triton kernels** (`kernels.py`) that run cleanly across Ampere (`sm_80`), Ada (`sm_89`), Hopper (`sm_90`), and Blackwell Workstation (`sm_120`).
   - Recommended precision: **BF16** for 150M–500M (`A1`–`A5`) and **`torchao` FP8 (`Float8LinearConfig`)** for ≥1B (`S1`–`S2`). Native NVFP4 pretraining is intentionally avoided at ≤2B due to prototype RHT `wgrad` overhead.
2. **4 Fused Triton GPU Kernels (`kernels.py`) + C++20/OpenMP Native Engine (`native/birkhoff_native.cpp`):**
   - GPU Triton: (1) 4-stream Birkhoff mix+scatter, (2) causal multi-head Engram prime rolling hasher, (3) `DIFF V2` interleaved cancellation + transpose, (4) register-resident 4×4 log-Sinkhorn-Knopp.
   - CPU C++20+OpenMP: Multi-Hop generator (**691.9×**), Paired Moving-Block Bootstrap (**97.0×**), 10M-token Binary Shard Auditor (**8.9×**), 16-head Engram Hasher (**2.0×**).
3. **Zero-Waste Automation (`engine/autopilot.py`):** Hardware auto-tuning preserving exact tokens/step, automatic CUDA OOM micro-batch backoff, `SkipStep` rolling spike guard, CPU-resident WSD decay SWA souping, atomic Google Drive checkpoints, and automatic Colab `runtime.unassign()` on completion.
