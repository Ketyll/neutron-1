"""Test 65 536 / 98 304 / 131 072. Usage : py tok_test.py data | train | eval"""
import hashlib, json, re, sys, unicodedata
from collections import Counter
from itertools import islice
from pathlib import Path

from tokenizers import Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers

ROOT = Path("D:/KETYLL/MODEL1B/tok_test")
SIZES = [65536, 98304, 131072]
SPECIALS = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>", "<calc>", "</calc>"]
TEST_MB = 30
SOURCES = {  # nom: (dépôt HF, config, Mo d'entraînement)
    "web": ("HuggingFaceTB/smollm-corpus", "fineweb-edu-dedup", 700),
    "cosmo": ("HuggingFaceTB/smollm-corpus", "cosmopedia-v2", 500),
    "math": ("HuggingFaceTB/finemath", "finemath-4plus", 500),
    "code": ("codeparrot/codeparrot-clean-valid", None, 300),
    "wiki": ("wikimedia/wikipedia", "20231101.en", 300),
}
# Caractères attendus : ASCII, latin-1, grec, ponctuation, exposants, flèches, maths
ALLOWED = re.compile("[\t\n\r\x20-\x7e\u00a0-\u00ff\u0370-\u03ff\u2000-\u23ff"
                     "\u27c0-\u27ff\u2900-\u2aff\U0001d400-\U0001d7ff]")
# Découpage Qwen2 (chiffres un par un)
PATTERN = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}|"
           r" ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")


def lines(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)["text"]


def gz_rows(repo):
    """Lit les .json.gz ligne par ligne (pyarrow cale sur les gros documents)."""
    import gzip, random
    from huggingface_hub import HfApi, hf_hub_download

    files = sorted(f for f in HfApi().list_repo_files(repo, repo_type="dataset") if f.endswith(".json.gz"))
    random.Random(42).shuffle(files)
    for f in files:
        with gzip.open(hf_hub_download(repo, f, repo_type="dataset"), "rt", encoding="utf-8") as h:
            for line in h:
                yield json.loads(line)


def data():
    import ftfy
    from datasets import load_dataset

    seen = set()
    for split in ("train", "test"):
        (ROOT / split).mkdir(parents=True, exist_ok=True)
    for name, (repo, config, train_mb) in SOURCES.items():
        done = ROOT / "train" / f"{name}.jsonl"
        if done.exists() and done.stat().st_size >= train_mb * 1e6:
            print(name, "déjà téléchargé")
            continue
        if name == "code":
            rows = gz_rows(repo)
        else:
            ds = load_dataset(repo, config, split="train", streaming=True)
            rows = ds.shuffle(seed=42, buffer_size=5000)
        sizes = {"test": 0, "train": 0}
        limits = {"test": TEST_MB * 1e6, "train": train_mb * 1e6}
        with open(ROOT / "test" / f"{name}.jsonl", "w", encoding="utf-8") as test, \
             open(ROOT / "train" / f"{name}.jsonl", "w", encoding="utf-8") as train:
            for row in rows:
                text = row.get("text") or row.get("content") or ""
                text = ftfy.fix_text(text, uncurl_quotes=False)  # répare « Ã© » etc.
                if not text.strip() or len(ALLOWED.sub("", text)) > 0.01 * len(text):
                    continue
                key = hashlib.md5(text.encode()).digest()
                if key in seen:
                    continue
                seen.add(key)
                split = "test" if sizes["test"] < limits["test"] else "train"
                (test if split == "test" else train).write(json.dumps({"text": text}) + "\n")
                sizes[split] += len(text)
                if sizes["train"] >= limits["train"]:
                    break
        print(name, {k: f"{v / 1e6:.0f} Mo" for k, v in sizes.items()}, flush=True)


def truncate(full, size):
    """Les N premières fusions d'un BPE forment le tokenizer plus petit."""
    vocab = full["model"]["vocab"]
    merges = []
    for m in full["model"]["merges"]:
        a, b = m.split(" ") if isinstance(m, str) else m
        if vocab[a + b] >= size:
            break
        merges.append(m)
    model = {**full["model"], "merges": merges,
             "vocab": {t: i for t, i in vocab.items() if i < size}}
    return {**full, "model": model}


def train():
    tok = Tokenizer(models.BPE())
    tok.normalizer = normalizers.NFC()  # jamais NFKC : il transforme x² en x2
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(PATTERN), behavior="isolated"),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=max(SIZES), min_frequency=2, special_tokens=SPECIALS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=True)
    files = sorted((ROOT / "train").glob("*.jsonl"))
    tok.train_from_iterator((t for f in files for t in lines(f)), trainer)
    full = json.loads(tok.to_str())
    for size in SIZES:
        small = Tokenizer.from_str(json.dumps(truncate(full, size)))
        assert small.get_vocab_size() == size, (size, small.get_vocab_size())
        small.save(str(ROOT / f"tok_{size}.json"))
        print("écrit", size)


def evaluate():
    toks = {s: Tokenizer.from_file(str(ROOT / f"tok_{s}.json")) for s in SIZES}
    gains = {s: [] for s in SIZES}
    for f in sorted((ROOT / "test").glob("*.jsonl")):
        docs = list(lines(f))
        chars = sum(map(len, docs))
        count = {}
        for s, tok in toks.items():
            enc = tok.encode_batch(docs)
            count[s] = sum(len(e.ids) for e in enc)
            for e, d in zip(enc[:500], docs[:500]):
                assert tok.decode(e.ids, skip_special_tokens=False) == unicodedata.normalize("NFC", d)
        for s in SIZES:
            gain = 100 * (1 - count[s] / count[SIZES[0]])
            gains[s].append(gain)
            print(f"{f.stem:6} {s:6}  {1000 * count[s] / chars:6.1f} tok/1000 car.  gain {gain:5.2f} %")
    mean = {s: sum(g) / len(g) for s, g in gains.items()}
    print("\nGain moyen vs 65K :", {s: round(g, 2) for s, g in mean.items()})
    choice = 131072 if mean[131072] >= 3 else 98304 if mean[98304] >= 2 else 65536
    print("Choix selon la règle :", choice)

    # Tokens rares : dans combien de documents apparaissent-ils ?
    tok, tf, df = toks[131072], Counter(), Counter()
    for f in sorted((ROOT / "train").glob("*.jsonl")):
        docs = islice(lines(f), 40000)
        while batch := list(islice(docs, 1000)):
            for e in tok.encode_batch(batch):
                tf.update(e.ids)
                df.update(set(e.ids))
    ids = range(len(SPECIALS) + 256, 131072)
    print("jamais vus :", sum(df[i] == 0 for i in ids),
          "| dans moins de 5 documents :", sum(df[i] < 5 for i in ids))
    with open(ROOT / "rare_tokens.txt", "w", encoding="utf-8") as out:
        for i in sorted(ids, key=lambda i: (df[i], tf[i]))[:3000]:
            out.write(f"{i}\t{tok.id_to_token(i)}\t{tok.decode([i])!r}\tocc={tf[i]}\tdocs={df[i]}\n")


if __name__ == "__main__":
    {"data": data, "train": train, "eval": evaluate}[sys.argv[1]]()
