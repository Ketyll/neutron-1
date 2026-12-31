"""KETYLL 1B, conventions Qwen3.5. Usage : py modele1b.py  (compte et auto-tests)"""
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint


@dataclass
class Config:
    vocab: int = 65536
    emb_rank: int = 384
    dim: int = 1536
    layers: int = 32
    attn_every: int = 4        # couches 4, 8, ..., 32
    ffn: int = 4608
    heads: int = 12            # têtes linéaires et têtes Q
    kv_heads: int = 4
    head_dim: int = 128
    conv: int = 4
    rope_frac: float = 0.25
    rope_theta: float = 1e6
    max_len: int = 65536
    chunk: int = 64
    checkpointing: bool = False


class RMSNorm(nn.Module):
    """Centrée sur zéro : x_normalisé * (1 + w)."""
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight, self.eps = nn.Parameter(torch.zeros(dim)), eps

    def forward(self, x):
        y = x.float()
        y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + self.eps)
        return (y * (1 + self.weight.float())).type_as(x)


def l2norm(x):
    return x * torch.rsqrt(x.pow(2).sum(-1, keepdim=True) + 1e-6)


def delta_rule(q, k, v, g, beta, state, chunk):
    """Règle delta à porte, par blocs. q,k,v : (B,H,T,D) ; g,beta : (B,H,T).

    Récurrence : S = e^g S ; u = beta (v - S^T k) ; S = S + k u^T ; sortie = S^T q
    """
    out = []
    for i in range(0, q.shape[2], chunk):
        qc, kc, vc = (x[:, :, i:i + chunk] for x in (q, k, v))
        bc = beta[:, :, i:i + chunk, None]
        G = g[:, :, i:i + chunk].cumsum(-1)
        decay = (G[..., :, None] - G[..., None, :]).tril().exp().tril()
        eG = G.exp()[..., None]
        L = (kc @ kc.mT) * decay * bc                 # seul le triangle strict sert
        u = torch.linalg.solve_triangular(
            L.tril(-1), bc * (vc - eG * (kc @ state)), upper=False, unitriangular=True)
        out.append(eG * (qc @ state) + ((qc @ kc.mT) * decay) @ u)
        rest = (G[..., -1:] - G).exp()[..., None]
        state = eG[:, :, -1:] * state + (kc * rest).mT @ u
    return torch.cat(out, dim=2), state


class GatedDeltaNet(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        inner = c.heads * c.head_dim
        self.in_proj_qkv = nn.Linear(c.dim, 3 * inner, bias=False)
        self.in_proj_z = nn.Linear(c.dim, inner, bias=False)
        self.in_proj_b = nn.Linear(c.dim, c.heads, bias=False)
        self.in_proj_a = nn.Linear(c.dim, c.heads, bias=False)
        self.conv1d = nn.Conv1d(3 * inner, 3 * inner, c.conv, groups=3 * inner, bias=False)
        self.dt_bias = nn.Parameter(torch.ones(c.heads))
        self.A_log = nn.Parameter(torch.empty(c.heads).uniform_(0.01, 16).log())
        self.norm_weight = nn.Parameter(torch.ones(c.head_dim))
        self.out_proj = nn.Linear(inner, c.dim, bias=False)

    def forward(self, x, cache):
        c = self.c
        B, T, _ = x.shape
        qkv = self.in_proj_qkv(x).mT
        if cache is None:
            prev = qkv.new_zeros(B, qkv.shape[1], c.conv - 1)
            state = x.new_zeros(B, c.heads, c.head_dim, c.head_dim, dtype=torch.float32)
        else:
            prev, state = cache
        full = torch.cat([prev, qkv], dim=-1)
        qkv = F.silu(self.conv1d(full)).mT
        q, k, v = (t.reshape(B, T, c.heads, c.head_dim).transpose(1, 2) for t in qkv.chunk(3, -1))

        with torch.autocast(x.device.type, enabled=False):   # récurrence en FP32
            q = l2norm(q.float()) * c.head_dim ** -0.5
            k = l2norm(k.float())
            beta = self.in_proj_b(x).float().sigmoid().mT
            g = (-self.A_log.float().exp()
                 * F.softplus(self.in_proj_a(x).float() + self.dt_bias.float())).mT
            o, state = delta_rule(q, k, v.float(), g, beta, state, c.chunk)
            o = o.transpose(1, 2)                            # (B,T,H,D)
            o = o * torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + 1e-6)
            z = self.in_proj_z(x).float().reshape(o.shape)
            o = (o * self.norm_weight.float() * F.silu(z)).flatten(2)
        return self.out_proj(o.to(x.dtype)), (full[:, :, -(c.conv - 1):], state)


def rope(x, pos, theta, n):
    """Rotation des n premières dimensions de chaque tête."""
    inv = theta ** (-torch.arange(0, n, 2, device=x.device).float() / n)
    ang = torch.outer(pos.float(), inv).repeat(1, 2)
    cos, sin = ang.cos().to(x.dtype), ang.sin().to(x.dtype)
    r, rest = x[..., :n], x[..., n:]
    half = torch.cat([-r[..., n // 2:], r[..., :n // 2]], -1)
    return torch.cat([r * cos + half * sin, rest], -1)


class Attention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        self.q_proj = nn.Linear(c.dim, 2 * c.heads * c.head_dim, bias=False)  # Q + porte
        self.k_proj = nn.Linear(c.dim, c.kv_heads * c.head_dim, bias=False)
        self.v_proj = nn.Linear(c.dim, c.kv_heads * c.head_dim, bias=False)
        self.o_proj = nn.Linear(c.heads * c.head_dim, c.dim, bias=False)
        self.q_norm, self.k_norm = RMSNorm(c.head_dim), RMSNorm(c.head_dim)

    def forward(self, x, cache):
        c = self.c
        B, T, _ = x.shape
        q, gate = self.q_proj(x).view(B, T, c.heads, 2 * c.head_dim).chunk(2, -1)
        q = self.q_norm(q).transpose(1, 2)
        k = self.k_norm(self.k_proj(x).view(B, T, c.kv_heads, c.head_dim)).transpose(1, 2)
        v = self.v_proj(x).view(B, T, c.kv_heads, c.head_dim).transpose(1, 2)
        past = 0 if cache is None else cache[0].shape[2]
        pos = torch.arange(past, past + T, device=x.device)
        n = int(c.head_dim * c.rope_frac)
        q, k = rope(q, pos, c.rope_theta, n), rope(k, pos, c.rope_theta, n)
        if cache is not None:
            k, v = torch.cat([cache[0], k], 2), torch.cat([cache[1], v], 2)
        rep = c.heads // c.kv_heads
        mask = None
        if past and T > 1:
            mask = torch.ones(T, past + T, dtype=torch.bool, device=x.device).tril(past)
        o = F.scaled_dot_product_attention(
            q, k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1),
            attn_mask=mask, is_causal=past == 0 and T > 1)
        o = o.transpose(1, 2).reshape(B, T, -1) * gate.reshape(B, T, -1).sigmoid()
        return self.o_proj(o), (k, v)


class MLP(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.gate_proj = nn.Linear(c.dim, c.ffn, bias=False)
        self.up_proj = nn.Linear(c.dim, c.ffn, bias=False)
        self.down_proj = nn.Linear(c.ffn, c.dim, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Block(nn.Module):
    def __init__(self, c, i):
        super().__init__()
        self.norm1, self.norm2 = RMSNorm(c.dim), RMSNorm(c.dim)
        self.mixer = Attention(c) if (i + 1) % c.attn_every == 0 else GatedDeltaNet(c)
        self.mlp = MLP(c)

    def forward(self, x, cache):
        y, cache = self.mixer(self.norm1(x), cache)
        x = x + y
        return x + self.mlp(self.norm2(x)), cache


class Model(nn.Module):
    def __init__(self, c=Config()):
        super().__init__()
        self.c = c
        self.embed = nn.Embedding(c.vocab, c.emb_rank)          # E
        self.embed_proj = nn.Linear(c.emb_rank, c.dim, bias=False)  # P, lié à la sortie
        self.blocks = nn.ModuleList(Block(c, i) for i in range(c.layers))
        self.norm = RMSNorm(c.dim)
        self.apply(self._init)

    def _init(self, m):
        if isinstance(m, (nn.Linear, nn.Conv1d, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
        if isinstance(m, Model):
            nn.init.normal_(m.embed_proj.weight, std=m.c.emb_rank ** -0.5)
            for b in m.blocks:
                for p in (b.mixer.o_proj if isinstance(b.mixer, Attention) else b.mixer.out_proj,
                          b.mlp.down_proj):
                    nn.init.normal_(p.weight, std=0.02 / (2 * m.c.layers) ** 0.5)

    def forward(self, ids, caches=None):
        """Renvoie (états cachés, caches). Les logits se calculent avec head()."""
        x = self.embed_proj(self.embed(ids))
        new = []
        for i, block in enumerate(self.blocks):
            past = None if caches is None else caches[i]
            if self.c.checkpointing and self.training and caches is None:
                x, cache = checkpoint(block, x, None, use_reentrant=False)
            else:
                x, cache = block(x, past)
            new.append(cache)
        return self.norm(x), new

    def head(self, h):
        return (h @ self.embed_proj.weight) @ self.embed.weight.T

    def loss(self, ids):
        h, _ = self(ids[:, :-1])
        return F.cross_entropy(self.head(h).flatten(0, 1).float(), ids[:, 1:].flatten())


def count():
    with torch.device("meta"):
        m = Model()
    n = sum(p.numel() for p in m.parameters())
    emb = m.embed.weight.numel() + m.embed_proj.weight.numel()
    gdn = sum(p.numel() for p in m.blocks[0].parameters())
    att = sum(p.numel() for p in m.blocks[3].parameters())
    print(f"couche linéaire {gdn:,} | couche attention {att:,} | embeddings {emb:,}")
    print(f"TOTAL {n:,}")
    assert n == 1_058_987_072


def selftest():
    torch.manual_seed(0)
    c = Config(vocab=200, emb_rank=16, dim=64, layers=4, ffn=96, heads=3, kv_heads=1,
               head_dim=16, chunk=8)
    m = Model(c).double().eval()
    ids = torch.randint(0, c.vocab, (2, 29))
    with torch.no_grad():
        full = m(ids)[0]
        h, caches = m(ids[:, :11])                       # prompt, puis 5 tokens, puis 1 par 1
        parts = [h]
        for a, b in [(11, 16)] + [(t, t + 1) for t in range(16, 29)]:
            h, caches = m(ids[:, a:b], caches)
            parts.append(h)
    err = (torch.cat(parts, 1) - full).abs().max().item()
    print(f"cache = passe complète : écart max {err:.1e}")
    assert err < 1e-5

    # la version par blocs doit égaler la récurrence écrite token par token
    B, H, T, D = 1, 2, 20, 8
    q, k, v = (torch.randn(B, H, T, D, dtype=torch.float64) for _ in range(3))
    k = l2norm(k)
    g, beta = -torch.rand(B, H, T, dtype=torch.float64), torch.rand(B, H, T, dtype=torch.float64)
    S = torch.zeros(B, H, D, D, dtype=torch.float64)
    fast, _ = delta_rule(q, k, v, g, beta, S, 7)
    slow = []
    for t in range(T):
        S = S * g[:, :, t, None, None].exp()
        kt = k[:, :, t, :, None]
        u = beta[:, :, t, None, None] * (v[:, :, t, None, :] - kt.mT @ S)
        S = S + kt @ u
        slow.append((q[:, :, t, None, :] @ S).squeeze(2))
    err = (fast - torch.stack(slow, 2)).abs().max().item()
    print(f"blocs = récurrence : écart max {err:.1e}")
    assert err < 1e-9

    m.float().train()
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    for step in range(30):
        loss = m.loss(ids)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step == 0:
            first = loss.item()
    print(f"surapprentissage : perte {first:.2f} -> {loss.item():.2f}")
    assert loss.item() < 0.6 * first


if __name__ == "__main__":
    count()
    selftest()
    print("OK")
