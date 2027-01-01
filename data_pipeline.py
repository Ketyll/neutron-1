"""Filtrage du corpus NEUTRON 1 sur échantillon.

py data_pipeline.py probe       vérifie l'accès et les colonnes de chaque source
py data_pipeline.py sample 50   traite environ 50 Mo de texte brut par source
"""
import gzip, hashlib, json, random, re, sys, zlib
from collections import Counter
from pathlib import Path

HERE = Path(__file__).parent
OUT = HERE / "data_sample"          # ignoré par git
BENCH = HERE / "benchmarks"         # tes benchmarks (.txt .json .jsonl .csv), jamais publiés
NGRAM = 13

# Ordre = priorité : en cas de doublon, la première source garde le document.
SOURCES = [  # nom, dépôt, config, type, milliards de tokens uniques visés, passes
    ("math_nemotron", "nvidia/Nemotron-CC-Math-v1", "4plus", "math", 8.0, 2),
    ("math_finemath", "HuggingFaceTB/finemath", "finemath-4plus", "math", 4.5, 2),
    ("code", "common-pile/stackv2_edu_filtered", "gz", "code", 7.5, 2),
    ("arxiv", "common-pile/arxiv_papers_filtered", "gz", "long", 3.5, 2),
    ("books", "common-pile/pre_1929_books_filtered", "gz", "long", 1.5, 2),
    ("wiki", "wikimedia/wikipedia", "20231101.en", "text", 2.5, 2),
    ("cosmo", "HuggingFaceTB/smollm-corpus", "cosmopedia-v2", "text", 5.0, 2),
    ("web_stem", "EssentialAI/eai-taxonomy-stem-w-dclm-100b-sample", None, "web", 35.0, 1),
]

ALLOWED = re.compile("[\t\n\r\x20-\x7e\u00a0-\u00ff\u0370-\u03ff\u2000-\u23ff"
                     "\u27c0-\u27ff\u2900-\u2aff\U0001d400-\U0001d7ff]")
STOP = set("the of and to a in is that for it as with be on this are by we an or from at can which".split())
FORUM = re.compile(r"(?im)\b(posted by|originally posted|join date|reply with quote|asked \d+ \w+ ago|"
                   r"answered \d+ \w+ ago|\d+ replies|upvotes?|thanks for (the )?(reply|sharing|posting))\b")
BAD_TYPES = {"Q&A Forum", "Comment Section", "Social/Forum", "Spam / Ads", "Product Page"}
CODE_LANGS = {"Python", "C", "C++", "Java", "JavaScript", "Rust", "Go", "Julia", "R"}


QA_PAGE = re.compile(r"(?im)^\s*(add your answer:?|still have questions\?|wiki user)\s*$")
COMMENTS = re.compile(r"(?im)^\s*(leave a (reply|comment)|post a comment|\d+ (comments|responses)( to .*)?)\s*$")
NOISE = re.compile(r"(?im)^.*(^\s*advertisements?:?\s*$|(margin\w+|\\\w+) has been altered|violates the ICML style|"
                   r"not change the page layout|not able to reliably undo).*\n?")


def clean(text, kind):
    """Retire le bruit sans rejeter le document."""
    if kind == "code":
        return text
    if kind == "web":
        m = COMMENTS.search(text, len(text) // 3)      # coupe la zone de commentaires en fin de page
        if m:
            text = text[:m.start()]
    return NOISE.sub("", text)


def words(t):
    return re.findall(r"\w+", t.lower())


def reject(text, kind, row):
    """Renvoie la raison du rejet, ou None."""
    meta = row.get("metadata") or {}
    if isinstance(meta, str):
        meta = json.loads(meta)
    tax = row.get("eai_taxonomy") or {}
    doc_type = (((tax.get("document_type_v2") or {}).get("primary")) or {}).get("label")
    if doc_type in BAD_TYPES:
        return "forum_ou_pub"
    if kind != "code" and QA_PAGE.search(text):
        return "forum_ou_pub"
    if kind == "code":
        lang = meta.get("language") or row.get("language")
        if lang and lang not in CODE_LANGS:
            return "autre_langage"
        score = row.get("int_score", meta.get("int_score"))
        if score is not None and score < 3:
            return "score_faible"
    if len(text) < 200:
        return "trop_court"
    if len(text) > 2_000_000:
        return "trop_long"
    if len(ALLOWED.sub("", text)) > 0.01 * len(text):
        return "caracteres"
    head = text[:20000].encode()
    if len(head) > 1000 and len(zlib.compress(head)) / len(head) < (0.12 if kind == "code" else 0.2):
        return "repetitif"
    lines = [x.strip() for x in text.split("\n") if x.strip()]
    long_lines = [x for x in lines if len(x) > 30]
    if kind != "code" and len(long_lines) > 10 and 1 - len(set(long_lines)) / len(long_lines) > 0.3:
        return "lignes_repetees"
    if kind == "web":
        if len(lines) > 20 and sum(len(x.split()) < 4 for x in lines) / len(lines) > 0.6:
            return "menus"
        if len(FORUM.findall(text)) >= 3:
            return "forum_ou_pub"
    if kind not in ("code", "math"):
        w = words(text[:20000])
        if len(w) > 50 and sum(x in STOP for x in w) / len(w) < 0.12:
            return "pas_anglais"
    if kind == "math":
        if text.count("$$") % 2 or text.count("\\begin{") != text.count("\\end{"):
            return "latex_casse"
    return None


def grams(text):
    w = words(text)
    return (" ".join(w[i:i + NGRAM]) for i in range(len(w) - NGRAM + 1))


def benchmark_grams():
    from datasets import load_dataset
    found = set()
    for repo, config, fields in [("openai/gsm8k", "main", ["question", "answer"]),
                                 ("openai/openai_humaneval", "openai_humaneval", ["prompt", "canonical_solution"]),
                                 ("cais/mmlu", "all", ["question"])]:
        try:
            for row in load_dataset(repo, config, split="test"):
                for f in fields:
                    found.update(grams(row[f]))
        except Exception as e:
            print("ATTENTION benchmark non chargé :", repo, type(e).__name__)
    own = [p for p in BENCH.rglob("*") if p.suffix in (".txt", ".json", ".jsonl", ".csv")] if BENCH.exists() else []
    for p in own:
        for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
            found.update(grams(line.replace("\\n", " ")))
    print(f"décontamination : {len(found):,} séquences, {len(own)} fichiers perso")
    return found


def stream(repo, config):
    if config == "gz":      # lecture progressive, sans télécharger les fichiers entiers
        from huggingface_hub import HfFileSystem
        fs = HfFileSystem()
        files = sorted(fs.glob(f"datasets/{repo}/**/*.json*.gz"))
        assert files, "aucun fichier .json.gz trouvé"
        random.Random(42).shuffle(files)
        for f in files:
            with fs.open(f, "rb") as raw, gzip.open(raw, "rt", encoding="utf-8") as h:
                for line in h:
                    yield json.loads(line)
    else:
        from datasets import load_dataset
        yield from load_dataset(repo, config, split="train", streaming=True).shuffle(seed=42, buffer_size=2000)


def code_stream(repo):
    """Les fichiers sont rangés par langage : on en repère un ou plusieurs par langage voulu, puis on mélange."""
    from huggingface_hub import HfFileSystem
    fs = HfFileSystem()
    files = sorted(fs.glob(f"datasets/{repo}/**/*.json*.gz"))
    assert files, "aucun fichier .json.gz trouvé"
    random.Random(42).shuffle(files)

    def read(f, block=5 * 2**20):
        with fs.open(f, "rb", block_size=block) as raw, gzip.open(raw, "rt", encoding="utf-8") as h:
            for line in h:
                yield json.loads(line)

    by_lang = {}
    for i, f in enumerate(files, 1):
        lang = next(read(f, 2**16))["metadata"].get("language")
        if lang in CODE_LANGS:
            by_lang.setdefault(lang, []).append(f)
        if i % 20 == 0:
            print(f"repérage des langages : {i}/{len(files)} fichiers", flush=True)
    print("fichiers par langage :", {k: len(v) for k, v in by_lang.items()}, flush=True)
    assert by_lang, "aucun langage voulu trouvé"
    live = {k: (row for f in v for row in read(f)) for k, v in by_lang.items()}
    rng = random.Random(42)
    while live:
        langs = list(live)
        others = max(1, len([k for k in langs if k != "Python"]))
        lang = rng.choices(langs, [0.45 if k == "Python" else 0.55 / others for k in langs])[0]
        row = next(live[lang], None)
        if row is None:
            del live[lang]
        else:
            yield row


def probe():
    for name, repo, config, *_ in SOURCES:
        try:
            row = next(iter(stream(repo, config)))
            print(f"OK    {name:14} colonnes : {', '.join(row)}")
        except Exception as e:
            print(f"ÉCHEC {name:14} {type(e).__name__}: {str(e)[:200]}")


def sample(mb, only=None):
    import ftfy
    from datasketch import MinHash, MinHashLSH
    from tokenizers import Tokenizer

    tok_path = HERE / "tok_test" / "tok_65536.json"
    tok = Tokenizer.from_file(str(tok_path))
    (OUT / "audit").mkdir(parents=True, exist_ok=True)
    bench = benchmark_grams()
    seen, lsh, report = set(), MinHashLSH(threshold=0.8, num_perm=64), []
    for name, repo, config, kind, target, passes in SOURCES:
        if only and name != only:
            continue
        count, size, kept_size, tokens = Counter(), 0, 0, 0
        audit = {"gardes": [], "rejetes": []}
        rng = random.Random(0)
        try:
            with open(OUT / f"{name}.jsonl", "w", encoding="utf-8") as out:
                for row in (code_stream(repo) if kind == "code" else stream(repo, config)):
                    text = row.get("text") or row.get("content") or ""
                    text = ftfy.fix_text(text, uncurl_quotes=False)
                    size += len(text)
                    text = clean(text, kind)
                    why = reject(text, kind, row)
                    if not why:
                        key = hashlib.md5(" ".join(text.lower().split()).encode()).digest()
                        if key in seen:
                            why = "doublon_exact"
                    if not why and any(g in bench for g in grams(text)):
                        why = "benchmark"
                    if not why:
                        w = words(text)
                        mh = MinHash(num_perm=64)
                        mh.update_batch(list({" ".join(w[i:i + 5]).encode() for i in range(max(1, len(w) - 4))}))
                        if lsh.query(mh):
                            why = "quasi_doublon"
                        else:
                            seen.add(key)
                            lsh.insert(f"{name}:{len(seen)}", mh)
                    count[why or "garde"] += 1
                    bucket = audit["rejetes" if why else "gardes"]
                    if len(bucket) < 100 or rng.random() < 0.02:
                        item = f"===== {why or 'gardé'} =====\n{text[:3000]}\n"
                        if len(bucket) < 100:
                            bucket.append(item)
                        else:
                            bucket[rng.randrange(100)] = item
                    if not why:
                        out.write(json.dumps({"text": text}) + "\n")
                        kept_size += len(text)
                        tokens += len(tok.encode(text).ids)
                    if size >= mb * 1e6:
                        break
        except Exception as e:
            print(f"ÉCHEC {name} : {type(e).__name__}: {str(e)[:200]}")
        for label, items in audit.items():
            (OUT / "audit" / f"{name}_{label}.txt").write_text("".join(items), encoding="utf-8")
        docs = sum(count.values())
        if not docs:
            report.append(f"| {name} | échec | | | | |")
            continue
        reasons = ", ".join(f"{k} {100 * v / docs:.1f}%" for k, v in count.most_common() if k != "garde")
        report.append(f"| {name} | {docs} | {100 * count['garde'] / docs:.1f}% | {tokens / 1e6:.1f}M "
                      f"| {tokens / max(1, count['garde']):.0f} | {reasons} |")
        print(report[-1], flush=True)
    path = HERE / "docs" / "DATA_REPORT.md"
    if only and path.exists():      # ne remplace que la ligne de la source relancée
        old = [x for x in path.read_text(encoding="utf-8").splitlines() if x.startswith("| ") and not x.startswith("| Source")]
        new = {x.split("|")[1].strip(): x for x in report}
        report = [new.get(x.split("|")[1].strip(), x) for x in old]
    table = ("# Data filtering report (sample)\n\n| Source | Docs read | Kept | Tokens kept | "
             "Tokens/doc | Rejections |\n|---|---|---|---|---|---|\n" + "\n".join(report) + "\n")
    path.write_text(table, encoding="utf-8")
    print("écrit docs/DATA_REPORT.md ; relis data_sample/audit/")


def sizes():
    """Estime les tokens disponibles (après filtres) dans les sources .json.gz."""
    from huggingface_hub import HfFileSystem
    fs = HfFileSystem()
    # tokens gardés par caractère brut, mesurés sur l'échantillon de 50 Mo
    per_char = {"code": 5.3 / 50, "arxiv": 15.1 / 50, "books": 9.5 / 50}
    for name, repo, config, kind, target, passes in SOURCES:
        if name not in per_char:
            continue
        files = sorted(fs.glob(f"datasets/{repo}/**/*.json*.gz"))
        groups = {}
        for f in files:
            key = name
            if name == "code":
                with fs.open(f, "rb", block_size=2**16) as raw, gzip.open(raw, "rt", encoding="utf-8") as h:
                    key = json.loads(h.readline())["metadata"].get("language")
                if key not in CODE_LANGS:
                    continue
            groups.setdefault(key, []).append((f, fs.info(f)["size"]))
        total = 0
        for key, group in groups.items():
            with fs.open(group[0][0], "rb") as raw, gzip.open(raw, "rt", encoding="utf-8") as h:
                chars = 0
                for i, line in enumerate(h):
                    chars += len(json.loads(line)["text"])
                    if i >= 3000 or chars > 30e6:
                        break
                ratio = chars / raw.tell()
            tokens = sum(n for _, n in group) * ratio * per_char[name] / 1e9
            total += tokens
            print(f"{name:6} {key:12} {len(group):3} fichiers  ~{tokens:.1f} milliards de tokens", flush=True)
        print(f"{name:6} TOTAL ~{total:.1f} milliards (visé : {target})", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "probe":
        probe()
    elif sys.argv[1] == "sizes":
        sizes()
    else:
        sample(float(sys.argv[2]) if len(sys.argv) > 2 else 50, sys.argv[3] if len(sys.argv) > 3 else None)
