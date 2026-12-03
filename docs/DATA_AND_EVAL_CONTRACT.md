# Data, Tokenizer, Causality & Evaluation Contract

## 1. Two-Track Pretraining & Tokenizer Strategy

### Track A — Controlled Architecture Ablations (`kjj0/fineweb10B-gpt2`, `GPT-2` 50,304)
Used for the strict 5-way iso-FLOPs ablation ladder (`A1`–`A5`) with direct `modded-nanogpt` benchmark compatibility:

- **Format:** Exact `llm.c` / `modded-nanogpt` binary specification:
  - Bytes `0..1023`: `256 × int32` header (`header[0] == 20240520` magic, `header[1] == 1` version, `header[2] == num_tokens`).
  - Bytes `1024..EOF`: contiguous `uint16` GPT-2 BPE token IDs (`vocab_size = 50257`, padded to `50304`).
- **Storage & Free-CPU Ingest:** 100M tokens = 200 MB/shard (`40` train shards + `1` val shard = **4.10B tokens ≈ 8.2 GB**, audited in ~49s off Google Drive via C++20 + OpenMP in `01_colab_free_cpu_token_ingest.ipynb`).
- **Loader:** `ShardDataLoader` memory-maps shards via `np.memmap`, tracks exact `(shard_idx, pos)` in checkpoints, and stages required shards to fast local `/content/data` NVMe SSD on Colab.

### Track B — High-Benchmark 2-Stage WSD Curated Streaming (`SmolLM2` 49,152)
Used for `scale-1.2b-moe` (15B tokens) and `scale-2.0b-moe` (30B tokens) to maximize downstream benchmarks (ARC, HellaSwag, PIQA, WinoGrande, MMLU-CF, GSM8K, HumanEval):

- **Why `HuggingFaceTB/SmolLM2-1.7B` (`49,152` vocab) over `GPT-2` / `Qwen3` / `DeepSeek-V3`:**
  - Matches Tao et al. (*Scaling Laws with Vocabulary*, NeurIPS) compute-optimal vocab curve (~43k–50k for 0.3B–2B models at 10B–30B tokens).
  - Avoids GPT-2's broken multi-digit arithmetic and Python indentation splits while avoiding the 100M–155M embedding/LM-head tax and under-trained multilingual tail of 100k–152k tokenizers (`Dolma2`, `DeepSeek-V3`, `Qwen3`).
  - Pluggable via `src/birkhoff_loop/data/tokenizer.py` (`--tokenizer`) for arbitrary HF or `tiktoken` tokenizers.
- **2-Stage WSD Curated Mixtures (`src/birkhoff_loop/data/curated_mix.py`, live-verified ungated HF sources):**
  - **`climbmix_wsd`** *(default max-benchmark research mix; uses CC-BY-NC-4.0 ClimbMix)*:
    - **Stage 1 (WSD Stable, first 85%):** `75%` `karpathy/climbmix-400b-shuffle` + `15%` `OpenCoder-LLM/opc-fineweb-code-corpus` + `10%` `HuggingFaceTB/finemath` (`finemath-4plus`).
    - **Stage 2 (WSD Annealing Decay, final 15% — auto-switched by `Trainer`):** `35%` `climbmix` + `15%` `HuggingFaceTB/smollm-corpus` (`cosmopedia-v2`) + `20%` `finemath-4plus` + `20%` `opc-fineweb-code-corpus` + `10%` `HuggingFaceFW/fineweb-edu` (`sample-100BT`).
  - **`permissive_wsd`** *(100% commercially permissive ODC-By / CC-BY-4.0 alternative)*:
    - **Stage 1 (Stable):** `40%` `mlfoundations/dclm-baseline-1.0` + `35%` `fineweb-edu` + `15%` `opc-fineweb-code-corpus` + `10%` `finemath-4plus`.
    - **Stage 2 (Annealing):** `25%` `fineweb-edu` + `15%` `dclm-baseline-1.0` + `15%` `cosmopedia-v2` + `25%` `finemath-4plus` + `20%` `opc-fineweb-code-corpus`.
  - Resilient per-source fallback automatically redistributes weights if any streaming source experiences a transient Hugging Face hub error.

---

## 2. Strict Causality Contract

Every architectural component is unit-tested to verify **zero future-token leakage** (`tests/test_end_to_end.py::test_strict_autoregressive_causality` and `tests/test_components.py::test_engram_strict_causality_and_silent_start`):

1. **`SmearGate`:** Shifts strictly by $+1$ token with left zero-padding (or `PassCache.smear_state`); never reads $t+1$.
2. **Attention (`DIFF V2` / GQA):** Strictly causal SDPA mask (including multi-token chunked decode offsets).
3. **`CausalShortConv` (`sconv` / Canon-4):** Left-padded by `k - 1 = 3` zeros (or rolling `conv_state`); never reads $t+1$.
4. **`EngramMemory`:** $`N`$-gram hashes at position $`t`$ depend exclusively on $`(\tilde{x}_{t - o + 1}, \dots, \tilde{x}_t)`$ left-padded with `0`.
5. **`mHC-lite`, `Peri-Norm`, & `Block AttnRes`:** Strictly token-wise across streams and depth; zero cross-token mixing.

---

## 3. Gold-Standard Small-Model Evaluation & Interpretability Suite

1. **Iso-FLOPs Validation Loss & Perplexity:** Logged against cumulative active training FLOPs (`6 * N_eff_non_emb * tokens_seen`) in `metrics.jsonl` (with `z-loss` strictly disabled during eval).
2. **Cross-Tokenizer UTF-8 Bits-Per-Byte (`evaluate_bpb` in `engine/zeroshot.py`):** Scores identical held-out raw UTF-8 validation documents, enabling exact apples-to-apples comparison across `GPT-2`, `SmolLM2`, and `Dolma2` (`Olmicro-275M`).
3. **6-Task Cloze-Formulation (CF) Suite + Centered CORE Score (`engine/zeroshot.py`):** Evaluates `HellaSwag`, `PIQA`, `ARC-Easy`, `ARC-Challenge`, `WinoGrande`, and `MMLU-Cloze` (full answer completion with UTF-8 byte-length normalization — avoiding the random-chance floor of letter-only MCF on small models) plus a chance-centered aggregate CORE score.
4. **Iso-Token External Reference Comparator (`--compare-olmicro`):** Benchmarks Ai2's **`allenai/olmicro-275m-base` (`revision="stage1-step0001000"`, 2.62B tokens)** on the exact same UTF-8 BPB documents and 6-task CF suite.
5. **C++20 Paired Moving-Block Bootstrap (`native/__init__.py`):** Evaluates 10,000 block-bootstrap replicates on identical validation sequences to report exact $`\Delta\mathrm{loss}`$, 95% CI, and one-sided $`p`$-values across `A1`–`A5`.
6. **Zero-Retraining Loop Extrapolation (`K = 1..5`), Multi-Hop Depth (2/4/8 hops), & 32-Visit Tuned Lens:** Quantifies test-time compute scaling, relational pointer-chasing depth, and per-visit convergence telemetry (`visit_norms`, `mhc_h_res`, `attn_res_weights`, `engram_gates`).

---

## 4. Fault Tolerance, WSD Branching & Autopilot Recovery

- **Atomic Checkpoints:** Every save writes to `*.pt.tmp` and atomically renames (`tmp.replace(ckpt_path)`):
  - `latest.pt` (step, tokens, optimizer states, loader cursor),
  - `best.pt` (lowest val loss — auto-promoted from `swa.pt` when SWA wins),
  - `pre_decay.pt` (saved automatically at the WSD stable $\to$ decay boundary for multi-mix annealing / model souping),
  - `swa.pt` (zero-GPU-VRAM CPU SWA average over the WSD decay tail).
- **Autopilot State Machine (`pipeline_state.json`):** Persists stage completion on Google Drive so re-running `00_colab_autopilot_e2e.ipynb` after any 12h Colab disconnect skips finished stages and resumes training at the exact step.
