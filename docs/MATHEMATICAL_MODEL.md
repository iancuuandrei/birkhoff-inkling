# Mathematical Model — Birkhoff-Loop

This document specifies the formal equations, stability invariants, optimization geometry, and evaluation metrics implemented in `birkhoff-loop`.

---

## 1. Scaled Embeddings, `SmearGate`, & Macro Looped Depth Decoupling

Given an input token sequence $x = (x_1, \dots, x_T) \in \lbrace 0, \dots, V-1 \rbrace^T$, token embeddings undergo Ai2 Olmicro-style scaling and normalization (`use_embed_norm=True`) followed by a `modded-nanogpt` causal 1-token `SmearGate`:

$$
h_{\text{emb}} = \mathrm{RMSNorm}\!\left(\sqrt{D} \cdot E(x)\right), \qquad h^{(0)}_t = h_{\text{emb}, t} + \sigma\!\big(W_s \, h_{\text{emb}, t, :12}\big) \odot h_{\text{emb}, t-1}
$$

The sequence is then lifted into $n$ parallel residual streams ($n=4$ when `use_mhc=True`, else $n=1$):

$$
\mathbf{X}^{(0)} = \mathbf{1}_n \otimes h^{(0)} \in \mathbb{R}^{B \times T \times n \times D}
$$

The network partitions $L_{\text{phys}} = L_{\text{pre}} + L_{\text{core}} + L_{\text{coda}}$ physical Transformer layers into $L_{\text{log}} = L_{\text{pre}} + K \cdot L_{\text{core}} + L_{\text{coda}}$ logical visits (default `4 + 8×3 + 4 = 32` visits from 16 physical layers). At the entry of each core pass $p \in \lbrace 0, \dots, K-1 \rbrace$, a low-rank (`rank = 64`) cross-loop message gate conditions the shared weights on both pass identity and the prior pass's summary $\bar{h}_{\text{prev}}$:

$$
\mathbf{X} \leftarrow \mathbf{X} + \mathbf{1}_n \otimes \Big( W_{\text{up}}^{(p)} \, \mathrm{SiLU}\!\big(W_{\text{down}}^{(p)} \, \mathrm{RMSNorm}(\bar{h}_{\text{prev}})\big) + e^{(p)} \Big)
$$

Both $W_{\text{up}}^{(p)}$ and $e^{(p)}$ are zero-initialized so Pass $p$ starts from a clean identity handoff.

---

## 2. `mHC-lite` (`arXiv:2601.05732`) & Peri-Norm (`Olmicro`)

Unconstrained Hyper-Connections (HC) widen residuals into $n$ streams with arbitrary learned mixing matrices $H_{\text{res}}^{(\ell)} \in \mathbb{R}^{n \times n}$; across $L_{\text{log}} = 32$ visits, the product $\prod_{\ell} H_{\text{res}}^{(\ell)}$ can amplify activations by $>10^3\times$.

Each sublayer $\mathcal{F}$ maps the flattened normalized multi-stream state $\tilde{x} = \mathrm{RMSNorm}(\mathrm{vec}(\mathbf{X})) \in \mathbb{R}^{B \times T \times nD}$ via a single fused projection $\Phi_{\text{all}}$:

$$
H_{\text{pre}} = \sigma(\alpha_{\text{pre}} \Phi_{\text{pre}} \tilde{x} + b_{\text{pre}}) \in (0, 1)^n, \qquad H_{\text{post}} = 2\sigma(\alpha_{\text{post}} \Phi_{\text{post}} \tilde{x} + b_{\text{post}}) \in (0, 2)^n
$$

We support two manifold parameterizations of $H_{\text{res}} \in \mathcal{B}_n = \lbrace M \in \mathbb{R}_{\ge 0}^{n \times n} \mid M \mathbf{1} = \mathbf{1},\; M^\top \mathbf{1} = \mathbf{1} \rbrace$:

- **Default — `mHC-lite` (`mode="bvn"`, Yang & Gao, Jan 2026, `arXiv:2601.05732`):** Uses the Birkhoff–von Neumann theorem to parameterize $H_{\text{res}}$ directly as an exact convex combination of all $n! = 24$ permutation matrices $\lbrace P_1, \dots, P_{24} \rbrace$ (with $P_1 = I_4$):

$$
H_{\text{res}} = \sum_{k=1}^{24} \mathrm{softmax}(\alpha_{\text{res}} \Phi_{\text{res}} \tilde{x} + b_{\text{res}})_k \, P_k
$$

Initialized with $b_{\text{res}, 1} = 0.0$ (identity) and $b_{\text{res}, k>1} = -8.0$, giving exact $<10^{-6}$ doubly stochasticity in one matmul with zero finite-Sinkhorn approximation gap.

- **Ablation — Sinkhorn `mHC` (`mode="sinkhorn"`, DeepSeek, `arXiv:2512.24880`):** Fused Triton `fp32` log-domain Sinkhorn-Knopp iterations:

$$
\log M^{(t+\frac{1}{2})} = \log M^{(t)} - \mathrm{logsumexp}_{\text{col}}(\log M^{(t)}), \qquad \log M^{(t+1)} = \log M^{(t+\frac{1}{2})} - \mathrm{logsumexp}_{\text{row}}(\log M^{(t+\frac{1}{2})})
$$

- **Peri-Norm (`use_peri_norm=True`, Ai2 OLMo 2 / Olmicro, Dec 2026):** Every attention and FFN/MoE sublayer $\mathcal{F}$ applies both pre-normalization and post-normalization before scattering into the multi-stream residual:

$$
h_{\text{in}} = \sum_{i=1}^n H_{\text{pre}, i} \mathbf{X}_i, \qquad \tilde{y} = \mathrm{Norm}_{\text{post}}\!\big(\mathcal{F}(\mathrm{Norm}_{\text{pre}}(h_{\text{in}}))\big), \qquad \mathbf{X}'_i = \sum_{j=1}^n H_{\text{res}, ij} \mathbf{X}_j + H_{\text{post}, i} \tilde{y}
$$

**Stability Guarantees:**
1. **Spectral Bound:** Every $M \in \mathcal{B}_n$ satisfies $\|M\|_2 \le 1$.
2. **Compositional Closure:** $\prod_{\ell=1}^{L_{\text{log}}} H_{\text{res}}^{(\ell)} \in \mathcal{B}_n$ for arbitrary loop depth $K$.
3. **Bounded Per-Visit Deltas:** Post-sublayer normalization caps $\|\tilde{y}\|_2$ uniformly across all 32 logical visits, preventing residual explosion during test-time loop extrapolation ($K = 1 \dots 5$).

---

## 3. Multi-Head Loop-Native Attention Residuals (`MHAR` + `InfiLoop` + `ARLoop`)

Extending Kimi's `Block AttnRes` (`arXiv:2603.15031`, Mar 2026) with **Multi-Head Attention Residuals (`MHAR`, Jul 2026)**, **InfiLoop (`arXiv:2610.14191`, Oct 2026)**, and **ARLoop (`arXiv:2611.05234`, Nov 2026)**:

At block boundary $m$, let $\mathbf{V}$ stack the most recent $W$ depth sources (ARLoop sliding window, default $W = 4$) and $\mathbf{K} = \mathrm{RMSNorm}(\mathbf{V})$. Splitting width $D$ into $H_{\text{depth}}$ independent subspace heads ($\mathbf{w}_m^{(h)} \in \mathbb{R}^{D/H}$, zero-initialized, zero extra parameters) with learned per-head temporal decay $\gamma_h = \mathrm{softplus}(\rho_h) \ge 0$ against latent overthinking:

$$
\alpha_{j \to m}^{(h)} = \mathrm{softmax}_j\!\left( \frac{\langle \mathbf{w}_m^{(h)}, \mathbf{K}_j^{(h)} \rangle}{\sqrt{D/H}} - \gamma_h \cdot (m - j) \right), \qquad \mathbf{X}_{\text{out}}^{(h)} = \sum_{j} \alpha_{j \to m}^{(h)} \mathbf{V}_j^{(h)}
$$

---

## 4. DeepSeek `Engram`: $\mathcal{O}(1)$ Causal Conditional Memory (`arXiv:2601.07372`)

To prevent the looped core from spending reasoning passes on static $N$-gram memorization, Engram injects deterministic lookup memory at early logical visits (default visits 1 and 3):

1. **Tokenizer-Agnostic Surface Canonicalization:** Token IDs from any configured tokenizer (`gpt2`, `SmolLM2`, `Dolma2`, etc.) are mapped via a deterministic NFKC + lowercase + strip lookup table $\tilde{x}_t = \mathrm{Canon}(x_t)$, increasing semantic density by ~20–23%.
2. **Strictly Causal Multi-Head Prime Hashing:** For $N$-gram orders $o \in \lbrace 2, 3 \rbrace$ and $H$ parallel heads, left-padded causal windows $(\tilde{x}_{t-o+1}, \dots, \tilde{x}_t)$ are hashed with distinct odd primes modulo a prime table size $S$ into a single contiguous mega-table $\mathbf{E} \in \mathbb{R}^{(|\mathcal{O}| H S) \times d_h}$, producing $z_t \in \mathbb{R}^{|\mathcal{O}| H d_h}$ in **one GPU gather**.
3. **Silent-Start Context Gate:**

$$
k_t, v_t = W_{kv} z_t, \qquad \alpha_t = \sigma\!\left(\frac{\langle \mathrm{RMSNorm}(h_t), \mathrm{RMSNorm}(k_t) \rangle}{\sqrt{D}} + b_g\right)
$$

$$
\Delta h_t = W_{\text{out}} \, \mathrm{SiLU}\!\big(\mathrm{CausalConv4}(\alpha_t v_t)\big)
$$

with $b_g = -3.0$ and $W_{\text{out}} = \mathbf{0}$ at initialization so Engram starts completely silent.

---

## 5. `DIFF V2` Attention, `Canon-4`, Value Residuals, & Sparse MoE

- **`DIFF V2` Attention (Microsoft Research, 2026):** Doubles query heads to $2h$ while preserving $h_{kv}$ KV heads so ONE native FlashAttention GQA kernel produces interleaved head pairs $\text{attn}_1 = \text{attn}_{0::2}$, $\text{attn}_2 = \text{attn}_{1::2}$. With token- and head-specific projected $\lambda(x)$ and zero unstable per-head RMSNorm:

$$
y = \big(\text{attn}_1 - \sigma(\lambda(x)) \odot \text{attn}_2\big) W_O
$$

Paired with `ARLoop` (Nov 2026) first-layer value residual anchoring $V_\ell = (1 - \sigma(g_\ell)) V_\ell + \sigma(g_\ell) V_0$ and Allen-Zhu's 4-tap causal `Canon` (`CausalShortConv`, `arXiv:2512.17351`).

- **Normalization-Free `Derf` Option (`arXiv:2512.10938`, CVPR 2026):** Toggleable $\mathrm{Derf}(x) = \gamma \, \mathrm{erf}(\alpha x + s) + \beta$ alongside native fused `F.rms_norm`.
- **Aux-Loss-Free Sparse MoE (Grouped-MM):** Routes via $\mathrm{TopK}(\mathrm{softmax}(W_r x) + b_{\text{exp}})$, weights outputs with unbiased normalized probs, and updates $b_{\text{exp}}$ once per macro optimizer step for 100% deterministic activation checkpointing & `torch.compile`.

---

## 6. Training Objectives, Zero-VRAM `z-loss`, Optimizer Geometry & SWA Souping

- **Chunked Linear Cross-Entropy with Exact Zero-VRAM `z-loss` (`losses.py`):** Projects $h_{\text{final}}$ in token chunks (`chunk_size=1024`) without materializing $[B \cdot T, V]$ logits in HBM (~40–50% lower peak training VRAM). During training (`z_loss_weight = 1e-5`, off during eval for pure validation CE/BPB), each chunk adds the Olmicro/PaLM log-partition stabilizer $\alpha (\log Z)^2$ where $\log Z = \mathrm{logsumexp}(z)$:

$$
\mathcal{L}(z, y) = \mathrm{CE}(z, y) + \alpha (\log Z)^2, \qquad \frac{\partial \mathcal{L}}{\partial z_v} = p_v \big(1 + 2\alpha \log Z\big) - \mathbb{I}(v = y)
$$

Because $\log Z$ is already computed for `softmax`, exact `z-loss` forward + analytical backward costs **zero extra VRAM** and is verified against PyTorch autograd to $< 10^{-5}$.

- **Multi-Token Prediction (`MTP`) & `Ouro` Adaptive Exit Gate (`arXiv:2510.25741`):** Adds a $t+2$ auxiliary prediction head sharing `lm_head` plus a learned per-pass exit hazard $q_p = \sigma(w_{\text{exit}}^\top \mathrm{RMSNorm}(h^{(p)}))$ yielding exit probabilities $p_k = q_k \prod_{j<k}(1-q_j)$ with deep supervision and entropy regularization $-\beta H(p)$.
- **`Dion3` Gram-NS (`arXiv:2608.11612`) + `NorMuon` + Cautious Weight Decay (`CWD`):** Iterates Polar Express strictly in $m \times m$ Gram space ($M_i = a_i I + b_i G_i + c_i G_i^2$, $Y_{i+1} = M_i Y_i$, $G_{i+1} = M_i G_i M_i$), applies Frobenius-norm-preserving row-wise adaptive scaling (`NorMuon`: $\mathcal{O}' = \mathcal{O} / (\sqrt{v_t}+\varepsilon)$, $\mathcal{O}_{\text{final}} = \mathcal{O}' \cdot \|\mathcal{O}\|_F / \|\mathcal{O}'\|_F$), and applies decoupled weight decay strictly on sign-aligned coordinates $\mathbb{I}(\mathcal{O} \odot W \ge 0)$ (`CWD`) alongside branchless Kimi K2 QK-Clip. Single-GPU presets default to full-rank `dion_fraction = 1.0`.
- **`SkipStep` Rolling Spike Guard (OLMo 2 / Olmicro):** Maintains exponential moving loss statistics $(\mu_t, \sigma_t)$; any step with non-finite loss/grad or $\mathcal{L}_t > \mu_t + 4\sigma_t$ (after 50 warmup steps) skips the optimizer update cleanly.
- **WSD Decay-Tail CPU SWA Souping (`use_swa_decay=True`):** Averages ~20 evenly spaced snapshots on CPU (`0` extra GPU VRAM) over the WSD decay window:

$$
\theta_{\text{SWA}}^{(k)} = \theta_{\text{SWA}}^{(k-1)} + \frac{1}{k}\big(\theta^{(k)} - \theta_{\text{SWA}}^{(k-1)}\big)
$$

---

## 7. Evaluation Metrics & Interpretability

- **Tokenizer-Agnostic UTF-8 Bits-Per-Byte (`BPB`):** Enables exact apples-to-apples comparison across GPT-2 (`50k`), SmolLM2 (`49k`), and Dolma2 (`100k`, `allenai/olmicro-275m-base`) on identical held-out raw UTF-8 validation text:

$$
\mathrm{BPB} = \frac{\sum_{t} -\ln p(x_t \mid x_{<t})}{(\ln 2) \cdot N_{\text{UTF-8 bytes}}}
$$

- **Chance-Centered Cloze-Formulation CORE Score:** Evaluates 6 completion-formulated (CF) benchmarks (`HellaSwag`, `PIQA`, `ARC-Easy`, `ARC-Challenge`, `WinoGrande`, `MMLU-Cloze`) with UTF-8 byte-length normalization and centers each task against its random-guessing floor $c_i \in \lbrace 0.25, 0.50 \rbrace$:

$$
\mathrm{CORE}_{\text{centered}} = \frac{1}{|T|} \sum_{i \in T} \frac{\mathrm{acc\_norm}_i - c_i}{1 - c_i}
$$

- **Goodfire-Style 32-Visit Tuned Lens:** For each logical visit $v \in \lbrace 0, \dots, L_{\text{log}}-1 \rbrace$, trains a zero-initialized residual affine probe $T_v(h_v) = h_v + W_v h_v + b_v$ minimizing:

$$
\mathcal{L}_{\text{lens}}(v) = \mathrm{KL}\!\Big(p_{\text{final}} \;\|\; \mathrm{softmax}\!\big(W_{\text{lm}} \, \mathrm{Norm}(T_v(h_v))\big)\Big)
$$
