#!/usr/bin/env python3
"""
Silver readings: free text labelled where three independent systems agree, in place of CVTE-Poly.

A polyphone of a sentence gets a label when a trained own-g2p-fine pack (probability >= --min-p), pinyin-pro
(+ its "modern" dictionary, MIT/ISC) and pypinyin (MIT) give the same reading and the readings table has it.
Other polyphones of the sentence stay unlabelled. prepare.py --silver adds the rows to training, capped per
(character, reading) like CVTE-Poly was.

Texts: the sentences of own-ws-model's silver release (Chinese Wikipedia CC BY-SA 3.0, Common Voice zh-CN CC0,
Tatoeba CC BY 2.0 FR; its AISHELL-3 and CPP sentences are skipped: they are gold here). A sentence that shares
10 characters in a row with a dev or test sentence of build/data is left out.

  python -m g2p.silver --pack build/pack --texts silver.jsonl.gz [--node build/node] [--out build/silver.jsonl]

--hard adds labels where the model is wrong or unsure. A polyphone inside a word of two or more characters
(jieba's words) that CC-CEDICT reads one way only, and that is not in data/risky_words.tsv, gets that
reading when pinyin-pro and pypinyin give it too:
  hard       the model gives another reading (whatever its probability)
  unsure     the model gives the same reading, below --min-p
A sentence with such a label is written as "hard/..." (prepare.py keeps it whole, without the cap of the
silver sentences); the others stay "silver/...".

--eval runs the same rules on gold sentences (dev.jsonl and train.jsonl of --data) and writes how often
each kind of label is right, to decide before training whether the hard labels are good enough.
"""

import argparse
import gzip
import json
import re
import subprocess
import sys
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .audit import chunks, pypinyin_batch
from .common import CEDICT_URL, ROOT, canon, fetch, log, read_jsonl, write_jsonl
from .infer import G2P

NGRAM = 10
SKIP = ("aishell3/", "cpp/")


def held_grams(data):
    grams = set()
    for f in ("dev", "test_cpp", "test_everyday"):
        for r in read_jsonl(Path(data) / f"{f}.jsonl"):
            t = r["text"]
            grams.update(t[i:i + NGRAM] for i in range(max(1, len(t) - NGRAM + 1)))
    return grams


def load_words(cedict_zip):
    """CC-CEDICT words of 2+ characters (simplified) that have one reading only: {word: [reading per character]}."""
    entry = re.compile(r"^(\S+) (\S+) \[([^\]]+)\] /")
    z = zipfile.ZipFile(cedict_zip)
    seen = defaultdict(set)
    for line in z.read(z.namelist()[0]).decode("utf-8").splitlines():
        m = entry.match(line)
        if not m:
            continue
        w, syl = m.group(2), tuple(canon(x) for x in m.group(3).split())
        if len(w) >= 2 and len(syl) == len(w):
            seen[w].add(syl)
    return {w: list(r.pop()) for w, r in seen.items() if len(r) == 1}


def risky_words():
    path = ROOT / "data" / "risky_words.tsv"
    lines = [x for x in path.read_text(encoding="utf-8").splitlines() if x and not x.startswith("#")]
    return {x.split("\t")[0] for x in lines[1:]}


def dict_readings(texts, words, risky):
    """For each text, {position: reading} of the characters inside a jieba word that `words` reads one way."""
    import jieba
    jieba.setLogLevel(60)
    out = []
    for t in texts:
        d, at = {}, 0
        for w in jieba.lcut(t, HMM=False):
            r = words.get(w)
            if r and w not in risky:
                d.update({at + k: p for k, p in enumerate(r)})
            at += len(w)
        out.append(d)
    return out


def systems(texts, g2p, node, words, risky, workers=0):
    """The model's probabilities, pinyin-pro, pypinyin and the dictionary words, for every text."""
    probs = []
    for k in range(0, len(texts), 2048):
        probs += g2p.probabilities_of(texts[k:k + 2048])
        if k % (2048 * 20) == 0:
            log(f"model {k}/{len(texts)}")
    payload = "\n".join(json.dumps({"t": t, "i": sorted(p)}, ensure_ascii=False) for t, p in zip(texts, probs))
    res = subprocess.run(["node", str(ROOT / "scripts/node/pinyin_pro_positions.js"), node, "modern"],
                         input=payload, capture_output=True, text=True, encoding="utf-8", check=True)
    pp = [json.loads(x) for x in res.stdout.splitlines()]
    assert len(pp) == len(texts), (len(pp), len(texts))
    log("pinyin-pro done")
    if workers == 1:
        py = pypinyin_batch(texts)
    else:
        with ProcessPoolExecutor(workers or None) as ex:
            py = [x for part in ex.map(pypinyin_batch, chunks(texts, 5000)) for x in part]
    log("pypinyin done")
    dw = dict_readings(texts, words, risky) if words is not None else [{} for _ in texts]
    log("dictionary words done")
    return probs, pp, py, dw


def judge(d, p, q, w, min_p, hard):
    """[(position, reading, kind)] for one sentence; kind: agree, hard or unsure. Also every other position as
    (position, None, reason) so the counts add up."""
    out = []
    for i, a1 in zip(sorted(d), p["r"]):
        best, pb = max(d[i].items(), key=lambda x: x[1])
        a1 = canon(a1) if a1 else None
        a2 = q[i] if q else None
        a3 = w.get(i)
        if best == a1 == a2 and pb >= min_p:
            out.append((i, best, "agree"))
        elif hard and a3 is not None and a1 == a2 == a3 and a3 in d[i]:
            out.append((i, a3, "hard" if best != a3 else "unsure"))
        else:
            out.append((i, None, "model unsure" if pb < min_p else "systems disagree"))
    return out


def evaluate(a, g2p, words, risky):
    """How often each kind of label is right on gold sentences of --data."""
    L = ["# Silver rules on gold sentences", "",
         f"Pack {a.pack} {a.model}, min p {a.min_p}; dictionary words: CC-CEDICT one-reading words in jieba's words, "
         f"{len(risky)} risky words left out. Only positions that have a gold label count.", "",
         "| data | kind | labels | right | precision | the model was right |", "|---|---|---|---|---|---|"]
    for name in ("dev", "train"):
        rows = [r for r in read_jsonl(Path(a.data) / f"{name}.jsonl") if not r["id"].startswith(("silver", "hard", "names"))]
        if a.limit:
            rows = rows[:a.limit]
        texts = [r["text"] for r in rows]
        probs, pp, py, dw = systems(texts, g2p, a.node, words, risky, a.workers)
        n, right, model_right = Counter(), Counter(), Counter()
        examples = defaultdict(list)
        for r, d, p, q, w in zip(rows, probs, pp, py, dw):
            gold = {i: g.split("|") for i, g in r["labels"]}
            for i, lab, kind in judge(d, p, q, w, a.min_p, True):
                if i not in gold:
                    continue
                best = max(d[i].items(), key=lambda x: x[1])[0]
                n[kind] += 1
                model_right[kind] += best in gold[i]
                if lab is not None:
                    ok = lab in gold[i]
                    right[kind] += ok
                    if not ok and len(examples[kind]) < 15:
                        t = r["text"]
                        examples[kind].append(f"{t[:i]}[{t[i]}]{t[i + 1:]} gold {'/'.join(gold[i])}, label {lab}, model {best}")
        for kind in ("agree", "hard", "unsure", "model unsure", "systems disagree"):
            if n[kind]:
                prec = f"{100 * right[kind] / n[kind]:.2f}%" if kind in ("agree", "hard", "unsure") else "-"
                L.append(f"| {name} ({len(rows)} sentences) | {kind} | {n[kind]} | {right[kind]} | {prec} | "
                         f"{100 * model_right[kind] / n[kind]:.2f}% |")
        for kind, ex in examples.items():
            L += ["", f"Wrong {kind} labels in {name} (first {len(ex)}):", ""] + [f"- {x}" for x in ex]
        L.append("")
    md = "\n".join(L) + "\n"
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).with_suffix(".eval.md").write_text(md, encoding="utf-8")
    print(md)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pack", required=True, help="trained own-g2p-fine pack (model.onnx, vocab.txt, labels.txt, readings.json)")
    ap.add_argument("--model", default="model.onnx")
    ap.add_argument("--texts", required=True, help="own-ws-model silver.jsonl.gz (or any jsonl with id, text)")
    ap.add_argument("--data", default="build/data", help="its dev and test sentences are kept out")
    ap.add_argument("--node", default="build/node")
    ap.add_argument("--min-p", type=float, default=0.9)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="build/silver.jsonl")
    ap.add_argument("--hard", action="store_true", help="also label dictionary words the model gets wrong or is unsure of")
    ap.add_argument("--eval", action="store_true", help="score the rules on the gold sentences of --data instead")
    ap.add_argument("--workers", type=int, default=0, help="processes for pypinyin (0 = all CPUs, 1 = none)")
    ap.add_argument("--cedict", default="", help="CC-CEDICT zip (default: download the current one)")
    a = ap.parse_args()
    words = risky = None
    if a.hard or a.eval:
        z = Path(a.cedict) if a.cedict else fetch(CEDICT_URL, Path("build/sources/cedict.zip"))
        words, risky = load_words(z), risky_words()
        log(f"CC-CEDICT one-reading words: {len(words)}; risky words: {len(risky)}")
    if a.eval:
        evaluate(a, G2P(a.pack, a.model), words, risky)
        return

    grams = held_grams(a.data)
    opener = gzip.open if a.texts.endswith(".gz") else open
    rows, skipped = [], Counter()
    with opener(a.texts, "rt", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            t = r["text"]
            if r["id"].startswith(SKIP):
                skipped["gold source"] += 1
            elif any(t[i:i + NGRAM] in grams for i in range(max(1, len(t) - NGRAM + 1))):
                skipped["shares 10 characters with dev/test"] += 1
            else:
                rows.append({"id": "silver/" + r["id"], "text": t})
            if a.limit and len(rows) >= a.limit:
                break
    log(f"{len(rows)} sentences, skipped {dict(skipped)}")

    g2p = G2P(a.pack, a.model)
    texts = [r["text"] for r in rows]
    probs, pp, py, dw = systems(texts, g2p, a.node, words, risky, a.workers)

    out, stats = [], Counter()
    for r, p, q, d, w in zip(rows, pp, py, probs, dw):
        labels, kinds = [], set()
        for i, lab, kind in judge(d, p, q, w, a.min_p, a.hard):
            stats["polyphones"] += 1
            stats[kind] += 1
            if lab is not None:
                labels.append([i, lab])
                kinds.add(kind)
        if labels:
            rid = r["id"] if not kinds & {"hard", "unsure"} else "hard/" + r["id"][len("silver/"):]
            out.append({"id": rid, "text": r["text"], "labels": labels})
            stats["labels"] += len(labels)
    write_jsonl(a.out, out)
    by = Counter(r["id"].split("/")[0] for r in out)
    log(f"{len(out)} sentences with labels ({dict(by)}); {dict(stats)}")
    Path(a.out).with_suffix(".md").write_text(
        f"# Silver readings\n\n{len(out)} sentences ({dict(by)}), {stats['labels']} labels out of {stats['polyphones']} "
        f"polyphones: agree {stats['agree']}, hard {stats['hard']}, unsure {stats['unsure']} (model unsure: "
        f"{stats['model unsure']}, systems disagree: {stats['systems disagree']}). Skipped: {dict(skipped)}. "
        f"Pack: {a.pack} {a.model}, min p {a.min_p}, hard labels: {a.hard}.\n", encoding="utf-8")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
