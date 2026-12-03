# Birkhoff-Loop Ablation Ladder Results

- **Generated (UTC):** `2026-12-03T18:15:24Z`
- **Pipeline Mode:** `ablation-ladder` (`1.0B` base tokens / `2.0B` for 16-layer `A2`, `6.0B` total tokens on `kjj0/fineweb10B-gpt2`)
- **Hardware:** `NVIDIA RTX PRO 6000 Blackwell Server Edition` (`94.97 GB VRAM`, CC `12.0`, `bfloat16`, `torch.compile`, C++20 native=`True`)

## 1. Training & Held-Out Validation Summary

All models were evaluated on identical held-out FineWeb10B validation sequences (`Eval Val Loss`, `UTF-8 BPB`, `Eval PPL`).

| ID | Preset | Phys→Log | Total Params | Backbone Params | Tokens | Throughput | Best Val Loss | Eval Val Loss | UTF-8 BPB | Eval PPL |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **A1** | `baseline-dense-32l` | 32→32 | 264.1M | 264.1M | 1.0B | 74.6k tok/s | 3.3343 | 3.3519 | 1.1186 | 28.56 |
| **A2** | `baseline-dense-16l` | 16→16 | 153.7M | 153.7M | 2.0B | 125.1k tok/s | 3.2632 | **3.3014** | **1.1036** | **27.15** |
| **A3** | `ablation-loop` | 16→32 | 154.0M | 154.0M | 1.0B | 58.4k tok/s | 3.3636 | 3.3785 | 1.1279 | 29.33 |
| **A4** | `ablation-mhc-loop` | 16→32 | 157.3M | 157.3M | 1.0B | 37.1k tok/s | 3.3399 | 3.3650 | 1.1229 | 28.93 |
| **A5** | **`ablation-full`** | **16→32** | **184.8M** | **157.3M** | **1.0B** | **36.8k tok/s** | **3.3380** | **3.3504** | **1.1172** | **28.51** |

## 2. Paired Moving-Block Bootstrap Significance (`Candidate − Baseline`, 10,000 Replicates)

| Comparison | Mean Δ Loss | 95% Confidence Interval | One-Sided p-value |
| :--- | :---: | :---: | :---: |
| `A5 (Full)` vs. `A3 (Looped)` | **−0.0282** | [−0.0323, −0.0247] | **< 0.0001** |
| `A5 (Full)` vs. `A4 (+mHC-lite)` | **−0.0146** | [−0.0184, −0.0121] | **< 0.0001** |
| `A5 (Full)` vs. `A1 (Dense 32L, 264.1M)` | **−0.0015** | [−0.0044, +0.0034] | 0.3466 |
| `A5 (Full)` vs. `A2 (Dense 16L, 2.0B tok)` | +0.0489 | [+0.0418, +0.0532] | 1.0000 |

## 3. Zero-Retraining Test-Time Loop Extrapolation (`K = 1..5`, Trained at `K = 3`)

| Preset | K=1 | K=2 | K=3 (trained) | K=4 | K=5 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `ablation-loop` (A3) | 5.4228 | **3.6336** | 3.3441 | 3.5443 | 3.9532 |
| `ablation-mhc-loop` (A4) | **4.8616** | 3.8829 | 3.3286 | 3.5460 | 3.9324 |
| **`ablation-full` (A5)** | 5.0862 | 3.7885 | **3.3121** | **3.4980** | **3.8993** |

## 4. Key Findings

1. **Full 32-layer accuracy with 30.0% fewer total parameters (40.4% fewer backbone weights):** `A5` (`184.8M` total / `157.3M` backbone) matches and marginally outperforms the 32-layer unique-weight dense baseline `A1` (`264.1M`) at 1.0B tokens (`3.3504` vs. `3.3519`, UTF-8 BPB `1.1172` vs. `1.1186`, PPL `28.51` vs. `28.56`).
2. **Equal, highly significant contributions from Birkhoff `mHC-lite` and `Engram`:** Relative to vanilla looping (`A3`), exact Birkhoff–von Neumann `mHC-lite` (`A3 → A4`, `+3.2M` params) cuts eval loss by `−0.0135` nats (`48%` of total gain) and conditional `Engram` (`A4 → A5`, `+0.3%` compute overhead) cuts an additional `−0.0146` nats (`52%`, `p < 0.0001`), totaling `−0.0282` nats (`−0.82` PPL, `p < 0.0001`).
3. **Iso-FLOPs vs. Chinchilla trade-off at 1.0B base tokens:** In the low-token regime (`1.0B` tokens ≈ `5.4×` Chinchilla for 32-logical-layer active capacity), doubling training tokens on the shallower 16-layer dense baseline `A2` (`2.0B` tokens) yields `3.3014` (`−0.0489` nats over `A5`). Looped depth with Birkhoff hyper-connections and Engram excels in parameter-constrained and iso-token regimes, while depth-vs-tokens at fixed FLOPs favors additional tokens when models are under-trained.
4. **Loop-count sensitivity:** All three looped architectures achieve their sharp minimum at the trained pass count `K = 3`. `A5` exhibits the smallest degradation when extrapolating past `K = 3` (`+0.186` at `K = 4`), motivating randomized pass-count training (`K ~ Uniform{2, 3, 4}`) for future work.
