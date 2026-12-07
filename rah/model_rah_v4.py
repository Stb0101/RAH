#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Factor-token encoder for RAH inference."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch import einsum
from einops import rearrange, repeat

from .roi_utils import ROIIndexer, get_region_config

# ============================================================
# Region config is now defined in roi_utils.py (5+1 NSD-aligned regions).
# No hierarchy/CLIP-layer mapping needed (hier loss removed in v2).
# ============================================================


# ============================================================
# RegionEncoder (same as v1/v2/v3)
# ============================================================

class RegionEncoder(nn.Module):
    def __init__(self, num_voxels, num_tokens, hidden_dim=1024):
        super().__init__()
        self.lin1 = nn.Linear(1, num_tokens)
        self.lin2 = nn.Linear(num_voxels, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, x):
        x = x.unsqueeze(-1)
        x = self.lin1(x)
        x = x.transpose(1, 2)
        x = self.lin2(x)
        return self.norm(x)


# ============================================================
# Attention Type 1: PerceiverCrossAttention (全局注意力)
# Copied from perceiver.py (Flamingo).
# Q=latents, K/V=concat(input,latents). Input stays FIXED.
# ============================================================

class PerceiverCrossAttention(nn.Module):
    """
    Original Perceiver cross-attention from Flamingo.
    Q = latents, K/V = concat(media, latents).
    Allows latents to attend to both the input AND themselves.
    """
    def __init__(self, dim=1024, dim_head=96, heads=16):
        super().__init__()
        self.scale = dim_head ** -0.5
        self.heads = heads
        inner_dim = dim_head * heads

        self.norm_media = nn.LayerNorm(dim)
        self.norm_latents = nn.LayerNorm(dim)

        self.to_q = nn.Linear(dim, inner_dim, bias=False)
        self.to_kv = nn.Linear(dim, inner_dim * 2, bias=False)
        self.to_out = nn.Linear(inner_dim, dim, bias=False)

    def forward(self, x, latents):
        """
        x: input media [B, N_input, D] (region tokens, FIXED)
        latents: learnable queries [B, N_latent, D] (iteratively refined)
        """
        x = self.norm_media(x)
        latents = self.norm_latents(latents)

        h = self.heads

        q = self.to_q(latents)

        # K/V from BOTH input and latents
        kv_input = torch.cat((x, latents), dim=-2)
        k, v = self.to_kv(kv_input).chunk(2, dim=-1)

        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h=h), (q, k, v))

        q = q * self.scale

        sim = einsum('b h i d, b h j d -> b h i j', q, k)
        sim = sim - sim.amax(dim=-1, keepdim=True).detach()
        attn = sim.softmax(dim=-1)

        out = einsum('b h i j, b h j d -> b h i d', attn, v)
        out = rearrange(out, 'b h n d -> b n (h d)', h=h)
        return self.to_out(out)


# ============================================================
# Attention Type 2: RegionSelfAttention (脑区内注意力)
# Latents按region boundaries分组, 各组内部独立做self-attention.
# 手写 attention 以加入 sim-max 数值稳定化 (防止 fp16 softmax 溢出).
# ============================================================

class RegionSelfAttention(nn.Module):
    """Self-attention WITHIN each brain region group of latents.
    Uses manual attention with numerical stabilization (sim - max)
    to prevent fp16 overflow in softmax."""
    def __init__(self, hidden_dim=1024, num_heads=16, dropout=0.1):
        super().__init__()
        self.heads = num_heads
        self.dim_head = hidden_dim // num_heads
        self.scale = self.dim_head ** -0.5
        inner_dim = hidden_dim

        self.norm = nn.LayerNorm(hidden_dim)
        self.to_qkv = nn.Linear(hidden_dim, inner_dim * 3, bias=False)
        self.to_out = nn.Linear(inner_dim, hidden_dim, bias=False)
        self.dropout = nn.Dropout(dropout)

    def _attend(self, x):
        """Self-attention with numerical stabilization."""
        h = self.heads
        qkv = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h=h), qkv)
        q = q * self.scale
        sim = einsum('b h i d, b h j d -> b h i j', q, k)
        sim = sim - sim.amax(dim=-1, keepdim=True).detach()  # ← 数值稳定化
        attn = self.dropout(sim.softmax(dim=-1))
        out = einsum('b h i j, b h j d -> b h i d', attn, v)
        return rearrange(out, 'b h n d -> b n (h d)', h=h)

    def forward(self, x, region_boundaries):
        residual = x
        x_normed = self.norm(x)
        parts = []
        for start, end in region_boundaries:
            region_tokens = x_normed[:, start:end, :]
            parts.append(self.to_out(self._attend(region_tokens)))
        return residual + torch.cat(parts, dim=1)


# ============================================================
# Attention Type 3: CrossRegionAttention (脑区间注意力)
# 全局self-attention across ALL latent tokens, 让各脑区信息交互.
# 手写 attention 以加入 sim-max 数值稳定化.
# ============================================================

class CrossRegionAttention(nn.Module):
    """Global self-attention across ALL latent tokens for inter-region communication.
    Uses manual attention with numerical stabilization (sim - max)
    to prevent fp16 overflow in softmax."""
    def __init__(self, hidden_dim=1024, num_heads=16, dropout=0.1):
        super().__init__()
        self.heads = num_heads
        self.dim_head = hidden_dim // num_heads
        self.scale = self.dim_head ** -0.5
        inner_dim = hidden_dim

        self.norm = nn.LayerNorm(hidden_dim)
        self.to_qkv = nn.Linear(hidden_dim, inner_dim * 3, bias=False)
        self.to_out = nn.Linear(inner_dim, hidden_dim, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        residual = x
        x = self.norm(x)
        h = self.heads
        qkv = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h=h), qkv)
        q = q * self.scale
        sim = einsum('b h i d, b h j d -> b h i j', q, k)
        sim = sim - sim.amax(dim=-1, keepdim=True).detach()  # ← 数值稳定化
        attn = self.dropout(sim.softmax(dim=-1))
        out = einsum('b h i j, b h j d -> b h i d', attn, v)
        out = rearrange(out, 'b h n d -> b n (h d)', h=h)
        return residual + self.to_out(out)


# ============================================================
# Standard FFN (same structure as perceiver.py FeedForward)
# ============================================================

def make_ffn(dim=1024, mult=4):
    """Standard FFN matching perceiver.py FeedForward."""
    inner_dim = int(dim * mult)
    return nn.Sequential(
        nn.LayerNorm(dim),
        nn.Linear(dim, inner_dim, bias=False),
        nn.GELU(),
        nn.Linear(inner_dim, dim, bias=False),
    )


# ============================================================
# SemanticMoE v4: 3 experts, top-2 routing
# Only used at layers 4 and 6.
# ============================================================

class SemanticMoE_v4(nn.Module):
    """
    3 experts aligned with brain processing hierarchy, top-2 routing.
      Expert 0: low-level visual processing
      Expert 1: high-level categorical
      Expert 2: semantic/abstract
    """
    def __init__(self, hidden_dim=1024, num_experts=3, top_k=2, ff_mult=4):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        inner_dim = int(hidden_dim * ff_mult)

        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(hidden_dim),
                nn.Linear(hidden_dim, inner_dim, bias=False),
                nn.GELU(),
                nn.Linear(inner_dim, hidden_dim, bias=False),
            ) for _ in range(num_experts)
        ])
        self.router = nn.Linear(hidden_dim, num_experts, bias=False)

    def forward(self, x):
        B, N, D = x.shape

        logits = self.router(x)  # [B, N, E]
        weights, indices = logits.topk(self.top_k, dim=-1)
        weights = F.softmax(weights, dim=-1)

        expert_outputs = torch.stack([e(x) for e in self.experts], dim=2)  # [B, N, E, D]

        output = torch.zeros_like(x)
        for k in range(self.top_k):
            idx = indices[:, :, k]
            w = weights[:, :, k].unsqueeze(-1)
            sel = expert_outputs[torch.arange(B).unsqueeze(1), torch.arange(N).unsqueeze(0), idx]
            output = output + w * sel

        # Load balancing loss
        probs = F.softmax(logits, dim=-1)
        avg_probs = probs.mean(dim=(0, 1))
        mask = F.one_hot(indices[:, :, 0], self.num_experts).float()
        avg_mask = mask.mean(dim=(0, 1))
        aux_loss = self.num_experts * (avg_probs * avg_mask).sum()

        return output, aux_loss


# ============================================================
# Helper: compute region stats (for hierarchical loss)
# ============================================================

def compute_region_stats(voxels_dict):
    """Compute per-region statistics."""
    stats = []
    for name in sorted(voxels_dict.keys()):
        x = voxels_dict[name]
        s = torch.stack([x.mean(dim=1), x.std(dim=1),
                         x.max(dim=1).values,
                         torch.norm(x, dim=1) / (x.shape[1] ** 0.5)], dim=1)
        stats.append(s)
    return torch.cat(stats, dim=1)


# ============================================================
# RegionAwarePerceiver_v4
# 5 layers have PerceiverCrossAttn (L1,L2,L3,L5,L6).
# L2 has Region processing, L4 is Region-only (no CrossAttn), L6 has MoE.
# ============================================================

class RegionAwarePerceiver_v4(nn.Module):
    """
    6-layer encoder with mixed attention types for memory efficiency:
      L1: PerceiverCrossAttn + FFN                              (global extraction)
      L2: PerceiverCrossAttn + RegionSelfAttn + CrossRegionAttn + FFN  (global + region)
      L3: PerceiverCrossAttn + FFN                              (global extraction)
      L4: RegionSelfAttn + CrossRegionAttn + FFN                (region-only, no CrossAttn)
      L5: PerceiverCrossAttn + FFN                              (global extraction)
      L6: PerceiverCrossAttn + MoE(3 experts, top-2)            (global + MoE, no region)

    Input (region tokens) stays FIXED. Learnable latents are iteratively refined.
    """
    def __init__(self, dim=1024, hidden_size=1024,
                 dim_head=96, heads=16, num_latents=256,
                 ff_mult=4, num_moe_experts=3,
                 region_boundaries=None, moe_at_l5=False):
        super().__init__()
        self.num_latents = num_latents
        self.region_boundaries = region_boundaries

        # Per-region learnable latents
        self.region_latents = nn.ParameterList()
        for start, end in region_boundaries:
            n_tokens = end - start
            self.region_latents.append(nn.Parameter(torch.randn(n_tokens, dim)))

        # Latent region type embedding (mirrors input's RegionTypeEmbedding)
        self.latent_type_emb = nn.Embedding(len(region_boundaries), dim)

        self.ln_vision = nn.LayerNorm(dim)

        # PerceiverCrossAttention at L1,L2,L3,L5,L6 (5 layers, skip L4)
        self.cross_attn_layer_indices = {0, 1, 2, 4, 5}  # L1,L2,L3,L5,L6
        self.cross_attns = nn.ModuleDict()
        for i in self.cross_attn_layer_indices:
            self.cross_attns[str(i)] = PerceiverCrossAttention(
                dim=dim, dim_head=dim_head, heads=heads)

        # MoE layer indices: L6 always; optionally L5 (for v3)
        self.moe_layer_indices = {5}
        if moe_at_l5:
            self.moe_layer_indices.add(4)

        # FFN for each layer (MoE layers use SemanticMoE instead of FFN)
        self.ffns = nn.ModuleList()
        for i in range(6):
            if i in self.moe_layer_indices:
                self.ffns.append(SemanticMoE_v4(
                    hidden_dim=dim, num_experts=num_moe_experts, ff_mult=ff_mult))
            else:
                self.ffns.append(make_ffn(dim=dim, mult=ff_mult))

        # Region processing at L2, L4 (indices 1, 3)
        self.region_layer_indices = {1, 3}  # L2, L4 only (NOT L6)
        self.region_self_attns = nn.ModuleDict()
        self.cross_region_attns = nn.ModuleDict()
        for i in self.region_layer_indices:
            self.region_self_attns[str(i)] = RegionSelfAttention(
                hidden_dim=dim, num_heads=heads)
            self.cross_region_attns[str(i)] = CrossRegionAttention(
                hidden_dim=dim, num_heads=heads)

        self.norm = nn.LayerNorm(dim)
        self.llm_proj = nn.Linear(dim, hidden_size)

    def forward(self, x):
        """
        x: region tokens [B, 256, 1024] — stays FIXED throughout all layers.
        Returns: refined latents projected to hidden_size, plus aux losses.
        """
        x = self.ln_vision(x)

        # Construct region-structured latents
        # Each region's latents are separate parameters + region type embedding
        B = x.shape[0]
        latent_parts = []
        for idx, param in enumerate(self.region_latents):
            part = repeat(param, 'n d -> b n d', b=B)
            part = part + self.latent_type_emb.weight[idx]
            latent_parts.append(part)
        latents = torch.cat(latent_parts, dim=1)  # [B, 256, dim]

        aux_losses = {}
        moe_loss = torch.tensor(0.0, device=x.device)

        for i in range(6):
            # PerceiverCrossAttn at L1,L2,L3,L5,L6 (skip L4)
            if i in self.cross_attn_layer_indices:
                latents = self.cross_attns[str(i)](x, latents) + latents

            # Region processing at L2, L4
            if i in self.region_layer_indices:
                latents = self.region_self_attns[str(i)](latents, self.region_boundaries)
                latents = self.cross_region_attns[str(i)](latents)

            # FFN or MoE
            if i in self.moe_layer_indices:
                ff_out, ml = self.ffns[i](latents)
                latents = ff_out + latents
                moe_loss = moe_loss + ml
            else:
                latents = self.ffns[i](latents) + latents

        if self.moe_layer_indices:
            aux_losses['moe_loss'] = moe_loss

        latents = self.norm(latents)
        return self.llm_proj(latents), aux_losses


# ============================================================
# BrainRAHX_v4 (main model, ~195M)
# ============================================================

class BrainRAHX_v4(nn.Module):
    """Subject-specific tokenizers followed by the shared six-block encoder."""
    def __init__(self, all_region_indices, hidden_dim=1024, out_dim=1024,
                 use_region_type_emb=True, num_moe_experts=3, moe_at_l5=False):
        super().__init__()
        self.region_config = get_region_config()
        self.subs = sorted(all_region_indices.keys())
        first_sub = self.subs[0]
        self.region_names = sorted(all_region_indices[first_sub].keys())
        self.num_regions = len(self.region_names)
        self.hidden_dim = hidden_dim
        self.use_region_type_emb = use_region_type_emb

        # Per-subject indexers and encoders
        self.indexers = {}
        self.region_encoders = nn.ModuleDict()
        for sub in self.subs:
            self.indexers[sub] = ROIIndexer(all_region_indices[sub])
            for name in self.region_names:
                n_voxels = len(all_region_indices[sub][name])
                n_tokens = self.region_config[name]['num_tokens']
                self.region_encoders[f'sub{sub}_{name}'] = RegionEncoder(n_voxels, n_tokens, hidden_dim)

        if use_region_type_emb:
            self.region_type_embedding = nn.Embedding(self.num_regions, hidden_dim)

        # Region boundaries for latents (same token allocation as input)
        boundaries = []
        offset = 0
        for name in self.region_names:
            n = self.region_config[name]['num_tokens']
            boundaries.append((offset, offset + n))
            offset += n
        self.region_boundaries = boundaries
        assert offset == 256

        self.perceiver = RegionAwarePerceiver_v4(
            dim=hidden_dim, hidden_size=out_dim,
            dim_head=96, heads=16, num_latents=256,
            num_moe_experts=num_moe_experts,
            region_boundaries=self.region_boundaries,
            moe_at_l5=moe_at_l5,
        )

    def forward(self, voxels, subj_id, clip_features=None, return_region_tokens=False):
        indexer = self.indexers[subj_id]
        indexer.to(voxels.device)
        region_voxels = indexer.split(voxels)

        region_tokens_dict = {}
        all_tokens = []
        for i, name in enumerate(self.region_names):
            tokens = self.region_encoders[f'sub{subj_id}_{name}'](region_voxels[name])
            if self.use_region_type_emb:
                tokens = tokens + self.region_type_embedding.weight[i]
            region_tokens_dict[name] = tokens
            all_tokens.append(tokens)

        # Input x: region tokens [B, 256, 1024] — stays FIXED in Perceiver
        x = torch.cat(all_tokens, dim=1)

        output, aux_losses = self.perceiver(x)

        if return_region_tokens:
            return output, aux_losses, region_tokens_dict
        return output, aux_losses


# Hierarchical CLIP extraction removed in v2 (hier loss not used).
