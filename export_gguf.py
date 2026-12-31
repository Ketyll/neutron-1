"""Exporte un mini KETYLL (4 couches) en GGUF (arch qwen35) et compare llama.cpp à PyTorch.

Usage : py export_gguf.py            (llama-server doit être dans le PATH)
        py export_gguf.py C:/chemin/llama-server.exe
"""
import json, shutil, subprocess, sys, time, urllib.request
from pathlib import Path

import gguf
import numpy as np
import torch
from tokenizers import Tokenizer

from modele1b import Attention, Config, Model, RMSNorm

HERE = Path(__file__).parent
TOK = HERE / "tok_test" / "tok_65536.json"
OUT = HERE / "mini.gguf"
URL = "http://127.0.0.1:8089"


def test_model():
    """Poids aléatoires assez forts pour que chaque couche pèse sur les logits."""
    torch.manual_seed(0)
    m = Model(Config(layers=4)).eval()
    with torch.no_grad():
        for mod in m.modules():
            if isinstance(mod, (torch.nn.Linear, torch.nn.Conv1d)):
                mod.weight.normal_(0, mod.weight.shape[-1] ** -0.5)
            elif isinstance(mod, RMSNorm):
                mod.weight.normal_(0, 0.1)
        m.embed.weight.normal_(0, 0.1)
        for b in m.blocks:
            if not isinstance(b.mixer, Attention):
                b.mixer.A_log.uniform_(-4, 0)          # oubli lent : teste l'état
                b.mixer.norm_weight.normal_(1, 0.1)
    return m


def export(m):
    c = m.c
    w = gguf.GGUFWriter(str(OUT), "qwen35")
    ints = {
        "context_length": c.max_len, "embedding_length": c.dim, "block_count": c.layers,
        "feed_forward_length": c.ffn, "attention.head_count": c.heads,
        "attention.head_count_kv": c.kv_heads, "attention.key_length": c.head_dim,
        "attention.value_length": c.head_dim, "rope.dimension_count": int(c.head_dim * c.rope_frac),
        "ssm.conv_kernel": c.conv, "ssm.inner_size": c.heads * c.head_dim,
        "ssm.state_size": c.head_dim, "ssm.time_step_rank": c.heads, "ssm.group_count": c.heads,
    }
    for key, value in ints.items():
        w.add_uint32(f"qwen35.{key}", value)
    w.add_float32("qwen35.attention.layer_norm_rms_epsilon", 1e-6)
    w.add_float32("qwen35.rope.freq_base", c.rope_theta)
    w.add_array("qwen35.rope.dimension_sections", [6, 5, 5, 0])

    # Tokenizer : BPE byte-level, pré-découpage Qwen2
    data = json.loads(TOK.read_text(encoding="utf-8"))
    vocab = dict(data["model"]["vocab"])
    special = {t["content"]: t["id"] for t in data["added_tokens"]}
    vocab.update(special)
    tokens = sorted(vocab, key=vocab.get)
    assert len(tokens) == c.vocab
    w.add_string("tokenizer.ggml.model", "gpt2")
    w.add_string("tokenizer.ggml.pre", "qwen2")
    w.add_array("tokenizer.ggml.tokens", tokens)
    w.add_array("tokenizer.ggml.token_type", [3 if t in special else 1 for t in tokens])
    w.add_array("tokenizer.ggml.merges",
                [m_ if isinstance(m_, str) else " ".join(m_) for m_ in data["model"]["merges"]])
    w.add_uint32("tokenizer.ggml.eos_token_id", special["<|endoftext|>"])
    w.add_bool("tokenizer.ggml.add_bos_token", False)

    def put(name, t):
        w.add_tensor(name, np.ascontiguousarray(t.detach().float().numpy()))

    def norm(name, mod):                # llama.cpp attend 1 + w
        put(name + ".weight", 1 + mod.weight)

    put("token_embd.weight", m.embed.weight @ m.embed_proj.weight.T)   # matrice dense, liée
    norm("output_norm", m.norm)
    for i, b in enumerate(m.blocks):
        p, x = f"blk.{i}.", b.mixer
        norm(p + "attn_norm", b.norm1)
        norm(p + "post_attention_norm", b.norm2)
        if isinstance(x, Attention):
            for name, lin in [("attn_q", x.q_proj), ("attn_k", x.k_proj),
                              ("attn_v", x.v_proj), ("attn_output", x.o_proj)]:
                put(p + name + ".weight", lin.weight)
            norm(p + "attn_q_norm", x.q_norm)
            norm(p + "attn_k_norm", x.k_norm)
        else:
            for name, lin in [("attn_qkv", x.in_proj_qkv), ("attn_gate", x.in_proj_z),
                              ("ssm_beta", x.in_proj_b), ("ssm_alpha", x.in_proj_a),
                              ("ssm_out", x.out_proj)]:
                put(p + name + ".weight", lin.weight)
            put(p + "ssm_conv1d.weight", x.conv1d.weight[:, 0, :])
            put(p + "ssm_dt.bias", x.dt_bias)
            put(p + "ssm_a", -x.A_log.exp())
            put(p + "ssm_norm.weight", x.norm_weight)
        for name, lin in [("ffn_gate", b.mlp.gate_proj), ("ffn_up", b.mlp.up_proj),
                          ("ffn_down", b.mlp.down_proj)]:
            put(p + name + ".weight", lin.weight)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print("écrit", OUT, f"{OUT.stat().st_size / 1e6:.0f} Mo")


def post(path, body):
    req = urllib.request.Request(URL + path, json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.load(r)


def compare(m, server):
    log = open(HERE / "llama_server.log", "w")
    proc = subprocess.Popen([server, "-m", str(OUT), "-c", "512", "-ngl", "0", "--port", "8089"],
                            stdout=log, stderr=subprocess.STDOUT)
    try:
        for _ in range(180):
            if proc.poll() is not None:
                raise SystemExit("llama-server s'est arrêté : voir llama_server.log")
            try:
                urllib.request.urlopen(URL + "/health", timeout=2)
                break
            except OSError:
                time.sleep(1)
        else:
            raise SystemExit("llama-server ne répond pas : voir llama_server.log")

        tok = Tokenizer.from_file(str(TOK))
        bad = 0
        for text in ["The capital of France is Paris.", r"$\int_0^1 x^2\,dx = \frac{1}{3}$",
                     "def f(n):\n    return n % 2 == 0\n", "∀ε>0 ∃δ: |x−a|<δ ⇒ café ≤ 12345",
                     "<|im_start|>user\nHello!<|im_end|>\n"]:
            ours = tok.encode(text).ids
            theirs = post("/tokenize", {"content": text, "parse_special": True})["tokens"]
            if ours != theirs:
                bad += 1
                print("tokenizer différent :", repr(text), ours[:12], theirs[:12])
        print(f"tokenizer : {5 - bad}/5 identiques")

        torch.manual_seed(1)
        prompt = torch.randint(300, m.c.vocab, (100,)).tolist()     # plus long qu'un bloc de 64
        res = post("/completion", {"prompt": prompt, "n_predict": 6, "temperature": 0,
                                   "n_probs": 10, "cache_prompt": False, "ignore_eos": True})
        ids, worst = list(prompt), 0.0
        for step in res["completion_probabilities"]:
            with torch.no_grad():
                h, _ = m(torch.tensor([ids]))
                ref = m.head(h[0, -1]).log_softmax(-1)
            diff = max(abs(ref[t["id"]].item() - t["logprob"]) for t in step["top_logprobs"])
            same = ref.argmax().item() == step["top_logprobs"][0]["id"]
            print(f"position {len(ids)} : écart max {diff:.4f} | même 1er token : {same}")
            worst = max(worst, diff)
            ids.append(step["top_logprobs"][0]["id"])
        ok = worst < 0.02 and bad == 0
        print("EXPORT OK" if ok else f"DIFFÉRENCES (écart max {worst:.4f})")
    finally:
        proc.terminate()
        log.close()


if __name__ == "__main__":
    server = sys.argv[1] if len(sys.argv) > 1 else shutil.which("llama-server")
    if not server:
        raise SystemExit("llama-server introuvable : winget install llama.cpp, puis nouveau terminal")
    model = test_model()
    export(model)
    compare(model, server)
