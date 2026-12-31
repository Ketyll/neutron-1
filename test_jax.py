"""Parité PyTorch / JAX. Usage : py test_jax.py"""
from functools import partial
from math import prod

import jax
import jax.numpy as jnp
import numpy as np
import torch

import modele1b
import neutron_jax as nj


def strong_model(kw):
    """Poids forts : chaque couche pèse sur la sortie, donc une erreur se voit."""
    torch.manual_seed(0)
    m = modele1b.Model(modele1b.Config(**kw))
    with torch.no_grad():
        for mod in m.modules():
            if isinstance(mod, (torch.nn.Linear, torch.nn.Conv1d)):
                mod.weight.normal_(0, mod.weight.shape[-1] ** -0.5)
            elif isinstance(mod, modele1b.RMSNorm):
                mod.weight.normal_(0, 0.1)
        m.embed.weight.normal_(0, 0.1)
        for b in m.blocks:
            if hasattr(b.mixer, "A_log"):
                b.mixer.A_log.uniform_(-4, 0)
                b.mixer.norm_weight.normal_(1, 0.1)
    return m


def check(label, kw, T, grads):
    m, c = strong_model(kw), nj.Config(**kw)
    p = nj.from_torch(m)
    assert {k: v.shape for k, v in p.items()} == nj.shapes(c), "noms ou formes différents"
    ids = torch.randint(0, c.vocab, (2, T))
    j_ids = jnp.asarray(ids.numpy())
    with torch.no_grad():
        ref = m(ids)[0].numpy()
    out = np.asarray(jax.jit(partial(nj.forward, c=c))(p, j_ids))
    err = np.abs(out - ref).max() / np.abs(ref).max()
    print(f"{label} : sortie, écart relatif {err:.1e}")
    ok = err < 1e-4
    if grads:
        lt = m.loss(ids)
        lt.backward()
        lj, g = jax.jit(jax.value_and_grad(partial(nj.loss, c=c, remat=True)))(p, j_ids)
        print(f"{label} : perte PyTorch {lt.item():.5f} | JAX {float(lj):.5f}")
        errs = {n: np.linalg.norm(np.asarray(g[n]) - v.grad.numpy())
                / (np.linalg.norm(v.grad.numpy()) + 1e-8) for n, v in m.named_parameters()}
        worst = max(errs, key=errs.get)
        print(f"{label} : pire gradient {errs[worst]:.1e} ({worst})")
        ok = ok and abs(lt.item() - float(lj)) < 1e-3 and errs[worst] < 1e-2
    return ok


if __name__ == "__main__":
    n = sum(prod(s) for s in nj.shapes(nj.Config()).values())
    print(f"paramètres JAX : {n:,}")
    mini = dict(vocab=200, emb_rank=16, dim=64, layers=4, ffn=96, heads=3, kv_heads=1,
                head_dim=16, chunk=8)
    results = [n == 1_058_987_072,
               check("mini", mini, 29, grads=True),
               check("largeur réelle", dict(vocab=1000, layers=4), 100, grads=False)]
    print("PARITÉ OK" if all(results) else "PARITÉ ÉCHOUÉE")
