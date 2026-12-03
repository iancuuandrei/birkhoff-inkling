"""Four custom fused Triton GPU kernels with automatic zero-overhead PyTorch fallbacks:

  1. `fast_sinkhorn_knopp`  — 4x4 register-resident log-Sinkhorn projection + Birkhoff VJP
  2. `fast_mhc_stream_write`— Fused 4-stream Birkhoff mix `H_res @ x + H_post * y` (1 HBM pass!)
  3. `fast_engram_hash`     — Fused multi-head causal rolling prime hasher (zero unfold/temp allocs!)
  4. `fast_diff_v2_cancel`  — Fused DIFF V2 interleaved `attn1 - sigmoid(lam)*attn2` + transpose
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    HAS_TRITON = False


# ===========================================================================
# Reference / Fallback Implementations (Exact PyTorch)
# ===========================================================================

def sinkhorn_knopp_pytorch(
    logits: torch.Tensor,
    num_iters: int = 15,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Pure PyTorch log-domain Sinkhorn-Knopp projection onto the Birkhoff polytope."""
    orig_dtype = logits.dtype
    log_m = logits.float()
    for _ in range(num_iters):
        log_m = log_m - torch.logsumexp(log_m, dim=-2, keepdim=True)
        log_m = log_m - torch.logsumexp(log_m, dim=-1, keepdim=True)
    m = torch.exp(log_m)
    m = m / m.sum(dim=-1, keepdim=True).clamp_min(eps)
    return m.to(orig_dtype)


def mhc_stream_write_pytorch(
    x_streams: torch.Tensor,
    sublayer_out: torch.Tensor,
    h_post: torch.Tensor,
    h_res: torch.Tensor,
) -> torch.Tensor:
    """Exact PyTorch n-stream Birkhoff mix + scatter (Inductor-fusible, avoids tiny cuBLAS bmm)."""
    dt = x_streams.dtype
    hr = h_res.to(dt)
    hp = h_post.to(dt).unsqueeze(-1)
    y = sublayer_out.to(dt).unsqueeze(-2)
    if x_streams.shape[2] == 4:
        x0, x1, x2, x3 = x_streams.unbind(dim=2)
        mixed = torch.stack(
            [
                hr[..., i, 0:1] * x0
                + hr[..., i, 1:2] * x1
                + hr[..., i, 2:3] * x2
                + hr[..., i, 3:4] * x3
                for i in range(4)
            ],
            dim=2,
        )
    else:
        mixed = (hr.unsqueeze(-1) * x_streams.unsqueeze(-3)).sum(dim=-2)
    return mixed + hp * y


def engram_hash_pytorch(
    canon: torch.Tensor,
    hash_mults: torch.Tensor,
    hash_active: torch.Tensor,
    head_offsets: torch.Tensor,
    table_size: int,
) -> torch.Tensor:
    """Exact PyTorch vectorized causal rolling prime hash -> [B, T, total_heads]."""
    bsz, seq_len = canon.shape
    total_heads, max_order = hash_mults.shape
    if max_order > 1:
        padded = F.pad(canon, (max_order - 1, 0), value=0)
        shifts = padded.unfold(dimension=1, size=max_order, step=1).flip(-1)
    else:
        shifts = canon.unsqueeze(-1)

    acc = torch.zeros((bsz, seq_len, total_heads), device=canon.device, dtype=torch.int64)
    for s in range(max_order):
        tok_s = (shifts[:, :, s : s + 1] + 1) * hash_mults[:, s].view(1, 1, -1)
        mask_s = hash_active[:, s].view(1, 1, -1)
        step_acc = (acc * 1315423911 + tok_s) % table_size
        acc = torch.where(mask_s != 0, step_acc, acc)
    return acc.clamp(0, table_size - 1) + head_offsets.view(1, 1, -1)


def diff_v2_cancel_pytorch(attn: torch.Tensor, lam_logits: torch.Tensor) -> torch.Tensor:
    """Exact PyTorch DIFF V2 interleaved cancellation -> [B, T, n_heads * head_dim]."""
    bsz, q_heads, seq_len, head_dim = attn.shape
    n_heads = q_heads // 2
    attn1 = attn[:, 0::2]
    attn2 = attn[:, 1::2]
    lam = torch.sigmoid(lam_logits).to(attn.dtype).transpose(1, 2).unsqueeze(-1)
    return (attn1 - lam * attn2).transpose(1, 2).contiguous().view(bsz, seq_len, n_heads * head_dim)


# ===========================================================================
# Custom Fused Triton GPU Kernels (Hopper / Blackwell / Ampere CUDA)
# ===========================================================================

if HAS_TRITON:

    # --- Kernel 1: Fused 4x4 Log-Sinkhorn-Knopp ---
    @triton.jit
    def _sinkhorn_4x4_fwd_kernel(
        logits_ptr,
        out_ptr,
        n_mats,
        NUM_ITERS: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        pid = tl.program_id(0)
        mat_offsets = pid * BLOCK_M + tl.arange(0, BLOCK_M)
        mask_m = mat_offsets < n_mats

        r = tl.arange(0, 4)
        c = tl.arange(0, 4)
        idx = mat_offsets[:, None, None] * 16 + r[None, :, None] * 4 + c[None, None, :]
        x = tl.load(logits_ptr + idx, mask=mask_m[:, None, None], other=0.0).to(tl.float32)

        for _ in tl.static_range(NUM_ITERS):
            col_max = tl.max(x, axis=1)
            col_lse = col_max + tl.log(tl.sum(tl.exp(x - col_max[:, None, :]), axis=1))
            x = x - col_lse[:, None, :]

            row_max = tl.max(x, axis=2)
            row_lse = row_max + tl.log(tl.sum(tl.exp(x - row_max[:, :, None]), axis=2))
            x = x - row_lse[:, :, None]

        m = tl.exp(x)
        m = m / tl.maximum(tl.sum(m, axis=2)[:, :, None], 1e-8)
        tl.store(out_ptr + idx, m, mask=mask_m[:, None, None])

    class _TritonSinkhorn4x4Fn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, logits: torch.Tensor, num_iters: int) -> torch.Tensor:
            orig_shape = logits.shape
            orig_dtype = logits.dtype
            flat = logits.contiguous().view(-1, 4, 4)
            n_mats = flat.shape[0]
            out = torch.empty((n_mats, 4, 4), device=logits.device, dtype=torch.float32)
            block_m = 64
            _sinkhorn_4x4_fwd_kernel[(triton.cdiv(n_mats, block_m),)](
                flat, out, n_mats, NUM_ITERS=num_iters, BLOCK_M=block_m
            )
            ctx.save_for_backward(out)
            ctx.orig_dtype = orig_dtype
            return out.view(orig_shape).to(orig_dtype)

        @staticmethod
        def backward(ctx, grad_out: torch.Tensor):
            (m,) = ctx.saved_tensors
            orig_shape = grad_out.shape
            g = grad_out.float().reshape(-1, 4, 4)
            a = torch.zeros((g.shape[0], 4, 1), device=g.device, dtype=torch.float32)
            b = torch.zeros((g.shape[0], 1, 4), device=g.device, dtype=torch.float32)
            for _ in range(8):
                a = (m * (g - b)).sum(dim=2, keepdim=True)
                b = (m * (g - a)).sum(dim=1, keepdim=True)
            return (m * (g - a - b)).view(orig_shape).to(ctx.orig_dtype), None

    # --- Kernel 2: Fused 4-Stream Birkhoff Mix + Scatter (1 HBM pass!) ---
    @triton.jit
    def _mhc_write_4stream_fwd_kernel(
        x_ptr,      # [N, 4, D]
        y_ptr,      # [N, D]
        hpost_ptr,  # [N, 4]
        hres_ptr,   # [N, 4, 4]
        out_ptr,    # [N, 4, D]
        D,
        BLOCK_D: tl.constexpr,
    ):
        tok_id = tl.program_id(0).to(tl.int64)
        d_blk = tl.program_id(1).to(tl.int64)
        d_offs = d_blk * BLOCK_D + tl.arange(0, BLOCK_D)
        d_mask = d_offs < D

        x_base = x_ptr + tok_id * 4 * D
        x0 = tl.load(x_base + 0 * D + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        x1 = tl.load(x_base + 1 * D + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        x2 = tl.load(x_base + 2 * D + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        x3 = tl.load(x_base + 3 * D + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        y = tl.load(y_ptr + tok_id * D + d_offs, mask=d_mask, other=0.0).to(tl.float32)

        hp_base = hpost_ptr + tok_id * 4
        hr_base = hres_ptr + tok_id * 16
        out_base = out_ptr + tok_id * 4 * D

        for i in tl.static_range(4):
            r0 = tl.load(hr_base + i * 4 + 0).to(tl.float32)
            r1 = tl.load(hr_base + i * 4 + 1).to(tl.float32)
            r2 = tl.load(hr_base + i * 4 + 2).to(tl.float32)
            r3 = tl.load(hr_base + i * 4 + 3).to(tl.float32)
            hp = tl.load(hp_base + i).to(tl.float32)
            val = r0 * x0 + r1 * x1 + r2 * x2 + r3 * x3 + hp * y
            tl.store(out_base + i * D + d_offs, val, mask=d_mask)

    class _TritonMHCWrite4StreamFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x_streams, sublayer_out, h_post, h_res):
            bsz, seq_len, _, d = x_streams.shape
            n_tok = bsz * seq_len
            x_c = x_streams.contiguous()
            y_c = sublayer_out.to(x_c.dtype).contiguous()
            hp_c = h_post.to(x_c.dtype).contiguous()
            hr_c = h_res.to(x_c.dtype).contiguous()
            out = torch.empty_like(x_c)
            block_d = 128
            grid = (n_tok, triton.cdiv(d, block_d))
            _mhc_write_4stream_fwd_kernel[grid](x_c, y_c, hp_c, hr_c, out, d, BLOCK_D=block_d)
            ctx.save_for_backward(x_c, y_c, hp_c, hr_c)
            ctx.orig_dtypes = (sublayer_out.dtype, h_post.dtype, h_res.dtype)
            return out

        @staticmethod
        def backward(ctx, grad_out):
            x_c, y_c, hp_c, hr_c = ctx.saved_tensors
            y_dt, hp_dt, hr_dt = ctx.orig_dtypes
            g = grad_out.to(x_c.dtype)
            # Exact analytical backward via fast batched matmuls
            dx = torch.matmul(hr_c.transpose(-2, -1), g)
            dy = torch.matmul(hp_c.unsqueeze(-2), g).squeeze(-2).to(y_dt)
            dh_post = (g * y_c.unsqueeze(-2)).sum(dim=-1).to(hp_dt)
            dh_res = torch.matmul(g, x_c.transpose(-2, -1)).to(hr_dt)
            return dx, dy, dh_post, dh_res

    # --- Kernel 3: Fused Multi-Head Causal Engram Prime Rolling Hasher ---
    @triton.jit
    def _engram_hash_kernel(
        canon_ptr,   # [B, T] int64
        mults_ptr,   # [H, max_order] int64
        active_ptr,  # [H, max_order] int64
        offs_ptr,    # [H] int64
        out_ptr,     # [B, T, H] int64
        T,
        H: tl.constexpr,
        MAX_ORDER: tl.constexpr,
        TABLE_SIZE: tl.constexpr,
        BLOCK_T: tl.constexpr,
    ):
        b_id = tl.program_id(0)
        t_blk = tl.program_id(1)
        h_id = tl.program_id(2)

        t_offs = t_blk * BLOCK_T + tl.arange(0, BLOCK_T)
        t_mask = t_offs < T
        acc = tl.zeros((BLOCK_T,), dtype=tl.int64)

        for s in tl.static_range(MAX_ORDER):
            act = tl.load(active_ptr + h_id * MAX_ORDER + s)
            if act != 0:
                mult = tl.load(mults_ptr + h_id * MAX_ORDER + s)
                src_t = t_offs - s
                valid = t_mask & (src_t >= 0)
                c_val = tl.load(canon_ptr + b_id * T + tl.maximum(src_t, 0), mask=valid, other=0)
                comb = acc * 1315423911 + (c_val + 1) * mult
                # Euclidean non-negative modulo matching PyTorch int64 `%`
                rem = comb % TABLE_SIZE
                acc = tl.where(rem < 0, rem + TABLE_SIZE, rem)

        h_off = tl.load(offs_ptr + h_id)
        out_idx = (b_id * T + t_offs) * H + h_id
        tl.store(out_ptr + out_idx, acc + h_off, mask=t_mask)

    # --- Kernel 4: Fused DIFF V2 Interleaved Cancellation + Head Transpose ---
    @triton.jit
    def _diff_v2_cancel_fwd_kernel(
        attn_ptr,   # [B, 2H, T, Dh]
        lam_ptr,    # [B, T, H]
        out_ptr,    # [B, T, H * Dh]
        B,
        T,
        H,
        Dh: tl.constexpr,
    ):
        bt = tl.program_id(0).to(tl.int64)
        h_id = tl.program_id(1).to(tl.int64)
        b_id = bt // T
        t_id = bt % T

        d_offs = tl.arange(0, Dh)
        base1 = ((b_id * (2 * H) + (2 * h_id)) * T + t_id) * Dh
        base2 = ((b_id * (2 * H) + (2 * h_id + 1)) * T + t_id) * Dh
        a1 = tl.load(attn_ptr + base1 + d_offs).to(tl.float32)
        a2 = tl.load(attn_ptr + base2 + d_offs).to(tl.float32)

        lam_raw = tl.load(lam_ptr + bt * H + h_id).to(tl.float32)
        lam = tl.sigmoid(lam_raw)
        val = a1 - lam * a2
        tl.store(out_ptr + (bt * H + h_id) * Dh + d_offs, val)

    class _TritonDiffV2CancelFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, attn: torch.Tensor, lam_logits: torch.Tensor) -> torch.Tensor:
            bsz, q_heads, seq_len, head_dim = attn.shape
            n_heads = q_heads // 2
            a_c = attn.contiguous()
            l_c = lam_logits.contiguous()
            out = torch.empty((bsz, seq_len, n_heads * head_dim), device=attn.device, dtype=attn.dtype)
            _diff_v2_cancel_fwd_kernel[(bsz * seq_len, n_heads)](
                a_c, l_c, out, bsz, seq_len, n_heads, Dh=head_dim
            )
            ctx.save_for_backward(a_c, l_c)
            return out

        @staticmethod
        def backward(ctx, grad_out: torch.Tensor):
            a_c, l_c = ctx.saved_tensors
            bsz, q_heads, seq_len, head_dim = a_c.shape
            n_heads = q_heads // 2
            g = grad_out.to(a_c.dtype).view(bsz, seq_len, n_heads, head_dim).transpose(1, 2)  # [B, H, T, Dh]
            lam = torch.sigmoid(l_c.float()).to(a_c.dtype).transpose(1, 2).unsqueeze(-1)  # [B, H, T, 1]

            grad_attn = torch.empty_like(a_c)
            grad_attn[:, 0::2] = g
            grad_attn[:, 1::2] = -lam * g
            a2 = a_c[:, 1::2]
            d_lam = -(g.float() * a2.float()).sum(dim=-1) * (
                lam.float().squeeze(-1) * (1.0 - lam.float().squeeze(-1))
            )
            grad_lam = d_lam.transpose(1, 2).to(l_c.dtype)
            return grad_attn, grad_lam


# ===========================================================================
# Public Dispatchers (Auto-Select Fused Triton on CUDA, Exact PyTorch Else)
# ===========================================================================

def fast_sinkhorn_knopp(logits: torch.Tensor, num_iters: int = 15, eps: float = 1e-8) -> torch.Tensor:
    if HAS_TRITON and logits.is_cuda and logits.shape[-2:] == (4, 4) and not torch.compiler.is_compiling():
        return _TritonSinkhorn4x4Fn.apply(logits, num_iters)
    return sinkhorn_knopp_pytorch(logits, num_iters=num_iters, eps=eps)


def fast_mhc_stream_write(
    x_streams: torch.Tensor,
    sublayer_out: torch.Tensor,
    h_post: torch.Tensor,
    h_res: torch.Tensor,
) -> torch.Tensor:
    if (
        HAS_TRITON
        and x_streams.is_cuda
        and x_streams.shape[2] == 4
        and not torch.compiler.is_compiling()
    ):
        return _TritonMHCWrite4StreamFn.apply(x_streams, sublayer_out, h_post, h_res)
    return mhc_stream_write_pytorch(x_streams, sublayer_out, h_post, h_res)


def fast_engram_hash(
    canon: torch.Tensor,
    hash_mults: torch.Tensor,
    hash_active: torch.Tensor,
    head_offsets: torch.Tensor,
    table_size: int,
) -> torch.Tensor:
    if HAS_TRITON and canon.is_cuda and not torch.compiler.is_compiling():
        bsz, seq_len = canon.shape
        total_heads, max_order = hash_mults.shape
        out = torch.empty((bsz, seq_len, total_heads), device=canon.device, dtype=torch.int64)
        block_t = 128
        grid = (bsz, triton.cdiv(seq_len, block_t), total_heads)
        _engram_hash_kernel[grid](
            canon.contiguous(),
            hash_mults.contiguous(),
            hash_active.contiguous(),
            head_offsets.contiguous(),
            out,
            seq_len,
            H=total_heads,
            MAX_ORDER=max_order,
            TABLE_SIZE=table_size,
            BLOCK_T=block_t,
        )
        return out
    return engram_hash_pytorch(canon, hash_mults, hash_active, head_offsets, table_size)


def fast_diff_v2_cancel(attn: torch.Tensor, lam_logits: torch.Tensor) -> torch.Tensor:
    head_dim = attn.shape[-1]
    is_pow2 = (head_dim & (head_dim - 1)) == 0
    if HAS_TRITON and attn.is_cuda and is_pow2 and not torch.compiler.is_compiling():
        return _TritonDiffV2CancelFn.apply(attn, lam_logits)
    return diff_v2_cancel_pytorch(attn, lam_logits)
