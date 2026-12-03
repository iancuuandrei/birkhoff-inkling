# Mathematical Model — Birkhoff-Loop

This document specifies the formal equations, stability invariants, optimization geometry, and evaluation metrics implemented in `birkhoff-loop`.

---

## 1. Scaled Embeddings, `SmearGate`, & Looped Depth Decoupling

Given an input token sequence $`x = (x_1, \dots, x_T) \in \{0, \dots, V - 1\}^T`$, token embeddings undergo scaled RMS normalization (`use_embed_norm=True`) followed by a causal 1-token `SmearGate`:

```math
h_{\mathrm{emb}} = \mathrm{RMSNorm}\!\left(\sqrt{D} \cdot E(x)\right), \qquad
h^{(0)}_t = h_{\mathrm{emb}, t} + \sigma\!\big(W_s \, h_{\mathrm{emb}, t, :12}\big) \odot h_{\mathrm{emb}, t-1}
```

The sequence is then lifted into $`n`$ parallel residual streams ($`n = 4`$ when `use_mhc=True`, else $`n = 1`$):

```math
\mathbf{X}^{(0)} = \mathbf{1}_n \otimes h^{(0)} \in \mathbb{R}^{B \times T \times n \times D}
```

The network partitions $`L_{\mathrm{phys}} = L_{\mathrm{pre}} + L_{\mathrm{core}} + L_{\mathrm{coda}}`$ physical Transformer layers into $`L_{\mathrm{log}} = L_{\mathrm{pre}} + K \cdot L_{\mathrm{core}} + L_{\mathrm{coda}}`$ logical visits (default `4 + 8×3 + 4 = 32` visits from 16 physical layers). At the entry of each core pass $`p \in \{0, \dots, K - 1\}`$, a low-rank (`rank = 64`) cross-loop message gate conditions the shared weights on both pass identity and the prior pass summary $`\bar{h}_{\mathrm{prev}}`$:

```math
\mathbf{X} \leftarrow \mathbf{X} + \mathbf{1}_n \otimes \Big( W_{\mathrm{up}}^{(p)} \, \mathrm{SiLU}\!\big(W_{\mathrm{down}}^{(p)} \, \mathrm{RMSNorm}(\bar{h}_{\mathrm{prev}})\big) + e^{(p)} \Big)
```

Both $`W_{\mathrm{up}}^{(p)}`$ and $`e^{(p)}`$ are zero-initialized so Pass $`p`$ starts from an exact identity handoff.

---

## 2. Birkhoff `mHC-lite` (`arXiv:2601.05732`) & Peri-Norm

Unconstrained Hyper-Connections (HC) widen residuals into $`n`$ streams with arbitrary learned mixing matrices $`H_{\mathrm{res}}^{(\ell)} \in \mathbb{R}^{n \times n}`$; across $`L_{\mathrm{log}} = 32`$ visits, the product $`\prod_{\ell} H_{\mathrm{res}}^{(\ell)}`$ can amplify activations by more than $`10^3\times`$.

Each sublayer $`\mathcal{F}`$ maps the flattened normalized multi-stream state $`\tilde{x} = \mathrm{RMSNorm}(\mathrm{vec}(\mathbf{X})) \in \mathbb{R}^{B \times T \times nD}`$ via a single fused projection $`\Phi_{\mathrm{all}}`$:

```math
H_{\mathrm{pre}} = \sigma(\alpha_{\mathrm{pre}} \Phi_{\mathrm{pre}} \tilde{x} + b_{\mathrm{pre}}) \in (0, 1)^n, \qquad
H_{\mathrm{post}} = 2\sigma(\alpha_{\mathrm{post}} \Phi_{\mathrm{post}} \tilde{x} + b_{\mathrm{post}}) \in (0, 2)^n
```

We constrain $`H_{\mathrm{res}}`$ to the Birkhoff polytope of doubly stochastic matrices:

```math
\mathcal{B}_n = \left\{ M \in \mathbb{R}_{\ge 0}^{n \times n} \;\middle|\; M \mathbf{1} = \mathbf{1},\; M^\top \mathbf{1} = \mathbf{1} \right\}
```

### Default: Exact `mHC-lite` (`mode="bvn"`, `arXiv:2601.05732`)

By the Birkhoff–von Neumann theorem, every matrix in $`\mathcal{B}_n`$ is a convex combination of the $`n!`$ permutation matrices. For $`n = 4`$, we parameterize $`H_{\mathrm{res}}`$ directly over all $`4! = 24`$ permutation matrices $`\{P_1, \dots, P_{24}\}`$ (with $`P_1 = I_4`$):

```math
H_{\mathrm{res}} = \sum_{k=1}^{24} \mathrm{softmax}\!\left(\alpha_{\mathrm{res}} \Phi_{\mathrm{res}} \tilde{x} + b_{\mathrm{res}}\right)_k \, P_k
```

Initialized with $`b_{\mathrm{res}, 1} = 0.0`$ (identity) and $`b_{\mathrm{res}, k > 1} = -8.0`$, this yields exact $`< 10^{-6}`$ doubly stochastic error in one matmul with zero finite-Sinkhorn approximation gap.

### Ablation Option: Sinkhorn `mHC` (`mode="sinkhorn"`, `arXiv:2512.24880`)

Fused Triton `fp32` log-domain Sinkhorn–Knopp iterations:

```math
\log M^{(t + 1/2)} = \log M^{(t)} - \mathrm{logsumexp}_{\mathrm{col}}\!\left(\log M^{(t)}\right), \qquad
\log M^{(t + 1)} = \log M^{(t + 1/2)} - \mathrm{logsumexp}_{\mathrm{row}}\!\left(\log M^{(t + 1/2)}\right)
```

### Peri-Norm (`use_peri_norm=True`)

Every attention and FFN/MoE sublayer $`\mathcal{F}`$ applies both pre-normalization and post-normalization before scattering into the multi-stream residual:

```math
h_{\mathrm{in}} = \sum_{i=1}^{n} H_{\mathrm{pre}, i} \mathbf{X}_i, \qquad
\tilde{y} = \mathrm{Norm}_{\mathrm{post}}\!\big(\mathcal{F}(\mathrm{Norm}_{\mathrm{pre}}(h_{\mathrm{in}}))\big), \qquad
\mathbf{X}'_i = \sum_{j=1}^{n} H_{\mathrm{res}, ij} \mathbf{X}_j + H_{\mathrm{post}, i} \tilde{y}
```

### Stability Guarantees

1. **Spectral Bound:** Every $`M \in \mathcal{B}_n`$ satisfies $`\|M\|_2 \le 1`$.
2. **Compositional Closure:** $`\prod_{\ell=1}^{L_{\mathrm{log}}} H_{\mathrm{res}}^{(\ell)} \in \mathcal{B}_n`$ for arbitrary loop depth $`K`$.
3. **Bounded Per-Visit Deltas:** Post-sublayer normalization caps $`\|\tilde{y}\|_2`$ uniformly across all 32 logical visits, keeping activation norms bounded during training and test-time loop sweeps ($`K = 1 \dots 5`$).

---

## 3. Multi-Head Loop-Native Attention Residuals (`MHAR` + `InfiLoop` + `ARLoop`)

Combining `Block AttnRes` (`arXiv:2603.15031`), Multi-Head Attention Residuals (`MHAR`), `InfiLoop` temporal decay (`arXiv:2610.14191`), and `ARLoop` sliding depth windows (`arXiv:2611.05234`):

At block boundary $`m`$, let $`\mathbf{V}`$ stack the most recent $`W`$ depth sources (default $`W = 4`$) and $`\mathbf{K} = \mathrm{RMSNorm}(\mathbf{V})`$. Splitting width $`D`$ into $`H`$ independent subspace heads with zero-initialized pseudo-queries $`\mathbf{w}_m^{(h)} \in \mathbb{R}^{D/H}`$ (zero extra parameters over $`H = 1`$) and learned per-head decay $`\gamma_h = \mathrm{softplus}(\rho_h) \ge 0`$:

```math
\alpha_{j \to m}^{(h)} = \mathrm{softmax}_j\!\left( \frac{\langle \mathbf{w}_m^{(h)}, \mathbf{K}_j^{(h)} \rangle}{\sqrt{D / H}} - \gamma_h \cdot (m - j) \right), \qquad
\mathbf{X}_{\mathrm{out}}^{(h)} = \sum_{j} \alpha_{j \to m}^{(h)} \mathbf{V}_j^{(h)}
```

---

## 4. DeepSeek `Engram`: O(1) Causal Conditional Memory (`arXiv:2601.07372`)

To prevent the looped core from spending reasoning passes on static $`N`$-gram memorization, `Engram` injects deterministic lookup memory at early logical visits (default visits 1 and 3):

1. **Tokenizer-Agnostic Surface Canonicalization:** Token IDs from any configured tokenizer (`gpt2`, `SmolLM2`, `Dolma2`, etc.) are mapped via a deterministic NFKC + lowercase + strip lookup table $`\tilde{x}_t = \mathrm{Canon}(x_t)`$, increasing semantic density by ~20–23%.
2. **Strictly Causal Multi-Head Prime Hashing:** For $`N`$-gram orders $`o \in \{2, 3\}`$ and $`H`$ parallel heads, left-padded causal windows $`(\tilde{x}_{t - o + 1}, \dots, \tilde{x}_t)`$ are hashed with distinct odd primes modulo a prime table size $`S`$ into a single contiguous mega-table $`\mathbf{E} \in \mathbb{R}^{(|\mathcal{O}| H S) \times d_h}`$, producing $`z_t \in \mathbb{R}^{|\mathcal{O}| H d_h}`$ in **one GPU gather**.
3. **Silent-Start Context Gate:**

```math
k_t, v_t = W_{kv} z_t, \qquad
\alpha_t = \sigma\!\left(\frac{\langle \mathrm{RMSNorm}(h_t), \mathrm{RMSNorm}(k_t) \rangle}{\sqrt{D}} + b_g\right)
```

```math
\Delta h_t = W_{\mathrm{out}} \, \mathrm{SiLU}\!\big(\mathrm{CausalConv4}(\alpha_t v_t)\big)
```

Initialized with $`b_g = -3.0`$ and $`W_{\mathrm{out}} = \mathbf{0}`$ so `Engram` starts completely silent.

---

## 5. `DIFF V2` Attention, `Canon-4`, Value Residuals, & Sparse MoE

### `DIFF V2` Attention

Doubles query heads to $`2h`$ while preserving $`h_{kv}`$ KV heads so one native FlashAttention GQA kernel produces interleaved head pairs $`\mathrm{attn}_1 = \mathrm{attn}_{0::2}`$ and $`\mathrm{attn}_2 = \mathrm{attn}_{1::2}`$. With token- and head-specific projected $`\lambda(x)`$ and no per-head RMSNorm:

```math
y = \big(\mathrm{attn}_1 - \sigma(\lambda(x)) \odot \mathrm{attn}_2\big) W_O
```

Paired with first-layer value residual anchoring $`V_\ell = (1 - \sigma(g_\ell)) V_\ell + \sigma(g_\ell) V_0`$ and a 4-tap causal short convolution (`CausalShortConv`, `arXiv:2512.17351`).

### Normalization-Free `Derf` Option (`arXiv:2512.10938`)

Toggleable $`\mathrm{Derf}(x) = \gamma \, \mathrm{erf}(\alpha x + s) + \beta`$ alongside native fused `F.rms_norm`.

### Aux-Loss-Free Sparse MoE (`torch._grouped_mm`)

Routes tokens via $`\mathrm{TopK}(\mathrm{softmax}(W_r x) + b_{\mathrm{exp}})`$, weights expert outputs using unbiased normalized router probabilities, computes expert histograms via static-shape `scatter_add_` (zero `torch.compile` graph breaks), and updates $`b_{\mathrm{exp}}`$ branchlessly once per macro optimizer step.

---

## 6. Training Objectives, Zero-VRAM `z-loss`, Optimizer Geometry & SWA

### Chunked Linear Cross-Entropy & Zero-VRAM `z-loss` (`losses.py`)

Projects $`h_{\mathrm{final}}`$ in token chunks without materializing full $`[B \cdot T, V]`$ logits in HBM (~40–50% lower peak training VRAM). During training (`z_loss_weight = 1e-5`, disabled during eval), each chunk adds the log-partition stabilizer $`\alpha (\log Z)^2`$ where $`\log Z = \mathrm{logsumexp}(z)`$:

```math
\mathcal{L}(z, y) = \mathrm{CE}(z, y) + \alpha (\log Z)^2, \qquad
\frac{\partial \mathcal{L}}{\partial z_v} = p_v \big(1 + 2\alpha \log Z\big) - \mathbb{I}(v = y)
```

### Multi-Token Prediction (`MTP`) & `Ouro` Adaptive Exit Gate (`arXiv:2510.25741`)

Adds a $`t + 2`$ auxiliary prediction head sharing `lm_head` plus a learned per-pass exit hazard $`q_p = \sigma(w_{\mathrm{exit}}^\top \mathrm{RMSNorm}(h^{(p)}))`$ yielding exit probabilities $`p_k = q_k \prod_{j < k} (1 - q_j)`$ with deep supervision and entropy regularization $`-\beta H(p)`$.

### `Dion3` Gram-NS (`arXiv:2608.11612`) + `NorMuon` + Cautious Weight Decay (`CWD`)

Iterates Polar Express strictly in $`m \times m`$ Gram space:

```math
M_i = a_i I + b_i G_i + c_i G_i^2, \qquad
Y_{i+1} = M_i Y_i, \qquad
G_{i+1} = M_i G_i M_i
```

Then applies Frobenius-norm-preserving row-wise adaptive scaling (`NorMuon`):

```math
\mathcal{O}' = \frac{\mathcal{O}}{\sqrt{v_t} + \varepsilon}, \qquad
\mathcal{O}_{\mathrm{final}} = \mathcal{O}' \cdot \frac{\|\mathcal{O}\|_F}{\|\mathcal{O}'\|_F}
```

Decoupled weight decay is applied strictly on sign-aligned coordinates $`\mathbb{I}(\mathcal{O} \odot W \ge 0)`$ (`CWD`) alongside branchless QK-Clip. Single-GPU presets default to full-rank `dion_fraction = 1.0`.

### `SkipStep` Guard & WSD Decay-Tail CPU SWA (`trainer.py`)

- **`SkipStep` Rolling Spike Guard:** Maintains exponential moving loss statistics $`(\mu_t, \sigma_t)`$; any step with non-finite loss/grad or $`\mathcal{L}_t > \mu_t + 4\sigma_t`$ (after 50 warmup steps) skips the optimizer update cleanly.
- **CPU SWA Weight Averaging (`use_swa_decay=True`):** Averages snapshots on CPU (`0` extra GPU VRAM) over the low-LR final 40% of WSD cooldown:

```math
\theta_{\mathrm{SWA}}^{(k)} = \theta_{\mathrm{SWA}}^{(k-1)} + \frac{1}{k}\big(\theta^{(k)} - \theta_{\mathrm{SWA}}^{(k-1)}\big)
```

---

## 7. Evaluation Metrics & Interpretability

### Tokenizer-Agnostic UTF-8 Bits-Per-Byte (`BPB`)

Enables exact apples-to-apples comparison across `GPT-2` (`50k`), `SmolLM2` (`49k`), and `Dolma2` (`100k`, `allenai/olmicro-275m-base`) on identical held-out raw UTF-8 text:

```math
\mathrm{BPB} = \frac{\sum_{t} -\ln p(x_t \mid x_{<t})}{(\ln 2) \cdot N_{\mathrm{bytes}}}
```

### Chance-Centered Cloze-Formulation CORE Score

Evaluates 6 completion-formulated (CF) benchmarks (`HellaSwag`, `PIQA`, `ARC-Easy`, `ARC-Challenge`, `WinoGrande`, `MMLU-Cloze`) with UTF-8 byte-length normalization and centers each task against its random-guessing floor $`c_i \in \{0.25, 0.50\}`$:

```math
\mathrm{CORE}_{\mathrm{centered}} = \frac{1}{|T|} \sum_{i \in T} \frac{\mathrm{acc}_{i} - c_i}{1 - c_i}
```

### 32-Visit Tuned Lens

For each logical visit $`v \in \{0, \dots, L_{\mathrm{log}} - 1\}`$, trains a zero-initialized residual affine probe $`T_v(h_v) = h_v + W_v h_v + b_v`$ minimizing:

```math
\mathcal{L}_{\mathrm{lens}}(v) = \mathrm{KL}\!\Big(p_{\mathrm{final}} \;\Big\|\; \mathrm{softmax}\!\big(W_{\mathrm{lm}} \, \mathrm{Norm}(T_v(h_v))\big)\Big)
```
