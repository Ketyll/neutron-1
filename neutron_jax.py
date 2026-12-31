"""NEUTRON 1 en JAX. Paramètres : dictionnaire plat, mêmes noms et formes que modele1b.py."""
import math
from dataclasses import dataclass

import jax
import jax.numpy as jnp


@dataclass(frozen=True)
class Config:
    vocab: int = 65536
    emb_rank: int = 384
    dim: int = 1536
    layers: int = 32
    attn_every: int = 4
    ffn: int = 4608
    heads: int = 12
    kv_heads: int = 4
    head_dim: int = 128
    conv: int = 4
    rope_frac: float = 0.25
    rope_theta: float = 1e6
    chunk: int = 64


def is_attn(c, i):
    return (i + 1) % c.attn_every == 0


def shapes(c):
    inner, kv = c.heads * c.head_dim, c.kv_heads * c.head_dim
    s = {"embed.weight": (c.vocab, c.emb_rank), "embed_proj.weight": (c.dim, c.emb_rank),
         "norm.weight": (c.dim,)}
    for i in range(c.layers):
        b, m = f"blocks.{i}.", f"blocks.{i}.mixer."
        s[b + "norm1.weight"] = s[b + "norm2.weight"] = (c.dim,)
        s[b + "mlp.gate_proj.weight"] = s[b + "mlp.up_proj.weight"] = (c.ffn, c.dim)
        s[b + "mlp.down_proj.weight"] = (c.dim, c.ffn)
        if is_attn(c, i):
            s[m + "q_proj.weight"] = (2 * inner, c.dim)
            s[m + "k_proj.weight"] = s[m + "v_proj.weight"] = (kv, c.dim)
            s[m + "o_proj.weight"] = (c.dim, inner)
            s[m + "q_norm.weight"] = s[m + "k_norm.weight"] = (c.head_dim,)
        else:
            s[m + "in_proj_qkv.weight"] = (3 * inner, c.dim)
            s[m + "in_proj_z.weight"] = (inner, c.dim)
            s[m + "in_proj_b.weight"] = s[m + "in_proj_a.weight"] = (c.heads, c.dim)
            s[m + "conv1d.weight"] = (3 * inner, 1, c.conv)
            s[m + "out_proj.weight"] = (c.dim, inner)
            s[m + "dt_bias"] = s[m + "A_log"] = (c.heads,)
            s[m + "norm_weight"] = (c.head_dim,)
    return s


def init(c, seed=0):
    names = shapes(c)
    keys = jax.random.split(jax.random.PRNGKey(seed), len(names))
    p = {}
    for (n, sh), key in zip(names.items(), keys):
        if n.endswith(("dt_bias", "norm_weight")):
            p[n] = jnp.ones(sh, jnp.float32)
        elif n.endswith("A_log"):
            p[n] = jnp.log(jax.random.uniform(key, sh, minval=0.01, maxval=16.0))
        elif "norm" in n:
            p[n] = jnp.zeros(sh, jnp.float32)
        else:
            std = 0.02
            if n == "embed_proj.weight":
                std = c.emb_rank ** -0.5
            elif n.endswith(("o_proj.weight", "out_proj.weight", "down_proj.weight")):
                std = 0.02 / math.sqrt(2 * c.layers)
            p[n] = std * jax.random.normal(key, sh, jnp.float32)
    return p


def from_torch(model):
    return {k: jnp.asarray(v.detach().cpu().numpy()) for k, v in model.state_dict().items()}


def lin(p, name, x, dtype):
    return x.astype(dtype) @ p[name + ".weight"].astype(dtype).T


def rms(x, w):
    y = x.astype(jnp.float32)
    y = y * jax.lax.rsqrt(jnp.mean(y * y, -1, keepdims=True) + 1e-6)
    return (y * (1 + w)).astype(x.dtype)


def delta_rule(q, k, v, g, beta, chunk):
    """q,k,v : (B,H,T,D) ; g,beta : (B,H,T). Formes statiques (complétion par zéros)."""
    B, H, T, D = q.shape
    pad = (-T) % chunk
    N = (T + pad) // chunk

    def split(x):
        x = jnp.pad(x, [(0, 0), (0, 0), (0, pad)] + [(0, 0)] * (x.ndim - 3))
        return jnp.moveaxis(x.reshape((B, H, N, chunk) + x.shape[3:]), 2, 0)

    def step(state, xs):
        qc, kc, vc, gc, bc = xs
        bc = bc[..., None]
        G = jnp.cumsum(gc, -1)
        decay = jnp.tril(jnp.exp(jnp.tril(G[..., :, None] - G[..., None, :])))
        eG = jnp.exp(G)[..., None]
        L = (kc @ jnp.swapaxes(kc, -1, -2)) * decay * bc
        u = jax.lax.linalg.triangular_solve(
            L, bc * (vc - eG * (kc @ state)), left_side=True, lower=True, unit_diagonal=True)
        out = eG * (qc @ state) + ((qc @ jnp.swapaxes(kc, -1, -2)) * decay) @ u
        rest = jnp.exp(G[..., -1:] - G)[..., None]
        state = eG[:, :, -1:] * state + jnp.swapaxes(kc * rest, -1, -2) @ u
        return state, out

    state = jnp.zeros((B, H, D, D), jnp.float32)
    _, out = jax.lax.scan(step, state, tuple(split(x) for x in (q, k, v, g, beta)))
    return jnp.moveaxis(out, 0, 2).reshape(B, H, N * chunk, D)[:, :, :T]


def gated_deltanet(p, m, x, c, dtype):
    B, T, _ = x.shape
    f32 = jnp.float32
    qkv = lin(p, m + "in_proj_qkv", x, dtype)
    w = p[m + "conv1d.weight"][:, 0, :].astype(dtype)
    full = jnp.pad(qkv, [(0, 0), (c.conv - 1, 0), (0, 0)])
    qkv = jax.nn.silu(sum(full[:, j:j + T] * w[:, j] for j in range(c.conv)))
    q, k, v = (t.reshape(B, T, c.heads, c.head_dim).transpose(0, 2, 1, 3).astype(f32)
               for t in jnp.split(qkv, 3, -1))
    q = q * jax.lax.rsqrt(jnp.sum(q * q, -1, keepdims=True) + 1e-6) * c.head_dim ** -0.5
    k = k * jax.lax.rsqrt(jnp.sum(k * k, -1, keepdims=True) + 1e-6)
    a = lin(p, m + "in_proj_a", x, dtype).astype(f32)
    g = -jnp.exp(p[m + "A_log"]) * jax.nn.softplus(a + p[m + "dt_bias"])
    beta = jnp.moveaxis(lin(p, m + "in_proj_b", x, dtype).astype(f32), 2, 1)
    beta = jax.nn.sigmoid(beta)
    o = delta_rule(q, k, v, jnp.moveaxis(g, 2, 1), beta, c.chunk).transpose(0, 2, 1, 3)
    o = o * jax.lax.rsqrt(jnp.mean(o * o, -1, keepdims=True) + 1e-6)
    z = lin(p, m + "in_proj_z", x, dtype).astype(f32).reshape(o.shape)
    o = (o * p[m + "norm_weight"] * jax.nn.silu(z)).reshape(B, T, -1)
    return lin(p, m + "out_proj", o, dtype)


def rope(x, c):
    """x : (B,T,H,D). Rotation des n premières dimensions."""
    n = int(c.head_dim * c.rope_frac)
    inv = c.rope_theta ** (-jnp.arange(0, n, 2, dtype=jnp.float32) / n)
    ang = jnp.tile(jnp.arange(x.shape[1], dtype=jnp.float32)[:, None] * inv, (1, 2))
    cos = jnp.cos(ang)[None, :, None, :].astype(x.dtype)
    sin = jnp.sin(ang)[None, :, None, :].astype(x.dtype)
    r = x[..., :n]
    half = jnp.concatenate([-r[..., n // 2:], r[..., :n // 2]], -1)
    return jnp.concatenate([r * cos + half * sin, x[..., n:]], -1)


def attention(p, m, x, c, dtype):
    B, T, _ = x.shape
    qg = lin(p, m + "q_proj", x, dtype).reshape(B, T, c.heads, 2 * c.head_dim)
    q, gate = jnp.split(qg, 2, -1)
    k = lin(p, m + "k_proj", x, dtype).reshape(B, T, c.kv_heads, c.head_dim)
    v = lin(p, m + "v_proj", x, dtype).reshape(B, T, c.kv_heads, c.head_dim)
    q = rope(rms(q, p[m + "q_norm.weight"]), c)
    k = rope(rms(k, p[m + "k_norm.weight"]), c)
    rep = c.heads // c.kv_heads
    k, v = jnp.repeat(k, rep, 2), jnp.repeat(v, rep, 2)
    s = jnp.einsum("bthd,bshd->bhts", q, k).astype(jnp.float32) / math.sqrt(c.head_dim)
    s = jnp.where(jnp.tril(jnp.ones((T, T), bool)), s, -jnp.inf)
    o = jnp.einsum("bhts,bshd->bthd", jax.nn.softmax(s, -1).astype(dtype), v)
    o = o.reshape(B, T, -1) * jax.nn.sigmoid(gate.reshape(B, T, -1))
    return lin(p, m + "o_proj", o, dtype)


def block(p, i, x, c, dtype):
    b = f"blocks.{i}."
    mixer = attention if is_attn(c, i) else gated_deltanet
    x = x + mixer(p, b + "mixer.", rms(x, p[b + "norm1.weight"]), c, dtype)
    y = rms(x, p[b + "norm2.weight"])
    y = jax.nn.silu(lin(p, b + "mlp.gate_proj", y, dtype)) * lin(p, b + "mlp.up_proj", y, dtype)
    return x + lin(p, b + "mlp.down_proj", y, dtype)


def forward(p, ids, c, dtype=jnp.float32, remat=False):
    """États cachés (B,T,dim)."""
    x = lin(p, "embed_proj", p["embed.weight"][ids], dtype)
    for i in range(c.layers):
        def f(p_, x_, i=i):
            return block(p_, i, x_, c, dtype)
        x = (jax.checkpoint(f) if remat else f)(p, x)
    return rms(x, p["norm.weight"])


def loss(p, ids, c, dtype=jnp.float32, remat=False, size=512):
    """Entropie croisée moyenne ; les logits sont calculés par tranches."""
    h = forward(p, ids[:, :-1], c, dtype, remat)
    tgt = ids[:, 1:]
    B, T, D = h.shape
    pad = (-T) % size
    N = (T + pad) // size
    mask = jnp.pad(jnp.ones((B, T)), [(0, 0), (0, pad)])
    h = jnp.moveaxis(jnp.pad(h, [(0, 0), (0, pad), (0, 0)]).reshape(B, N, size, D), 1, 0)
    tgt = jnp.moveaxis(jnp.pad(tgt, [(0, 0), (0, pad)]).reshape(B, N, size), 1, 0)
    mask = jnp.moveaxis(mask.reshape(B, N, size), 1, 0)

    @jax.checkpoint
    def nll(xs):
        hs, t, m = xs
        r = hs.astype(jnp.float32) @ p["embed_proj.weight"]
        logp = jax.nn.log_softmax(r @ p["embed.weight"].T, -1)
        return -jnp.sum(jnp.take_along_axis(logp, t[..., None], -1)[..., 0] * m)

    return jnp.sum(jax.lax.map(nll, (h, tgt, mask))) / (B * T)
