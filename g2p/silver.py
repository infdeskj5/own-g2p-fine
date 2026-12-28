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
"""

import argparse
import gzip
import json
import subprocess
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .audit import chunks, pypinyin_batch
from .common import ROOT, canon, log, read_jsonl, write_jsonl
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
    a = ap.parse_args()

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
    probs = []
    for k in range(0, len(texts), 2048):
        probs += g2p.probabilities_of(texts[k:k + 2048])
        if k % (2048 * 20) == 0:
            log(f"model {k}/{len(texts)}")
    payload = "\n".join(json.dumps({"t": t, "i": sorted(p)}, ensure_ascii=False) for t, p in zip(texts, probs))
    res = subprocess.run(["node", str(ROOT / "scripts/node/pinyin_pro_positions.js"), a.node, "modern"],
                         input=payload, capture_output=True, text=True, encoding="utf-8", check=True)
    pp = [json.loads(x) for x in res.stdout.splitlines()]
    assert len(pp) == len(rows), (len(pp), len(rows))
    log("pinyin-pro done")
    with ProcessPoolExecutor() as ex:
        py = [x for part in ex.map(pypinyin_batch, chunks(texts, 5000)) for x in part]
    log("pypinyin done")

    out, stats = [], Counter()
    for r, p, q, d in zip(rows, pp, py, probs):
        labels = []
        for i, a1 in zip(sorted(d), p["r"]):
            best, pb = max(d[i].items(), key=lambda x: x[1])
            a1 = canon(a1) if a1 else None
            a2 = q[i] if q else None
            stats["polyphones"] += 1
            if pb < a.min_p:
                stats["model unsure"] += 1
            elif best != a1 or best != a2:
                stats["systems disagree"] += 1
            else:
                labels.append([i, best])
        if labels:
            out.append({"id": r["id"], "text": r["text"], "labels": labels})
            stats["labels"] += len(labels)
    write_jsonl(a.out, out)
    by = Counter(r["id"].split("/")[1] for r in out)
    log(f"{len(out)} sentences with labels ({dict(by)}); {dict(stats)}")
    Path(a.out).with_suffix(".md").write_text(
        f"# Silver readings\n\n{len(out)} sentences ({dict(by)}), {stats['labels']} labels out of {stats['polyphones']} "
        f"polyphones (model unsure: {stats['model unsure']}, systems disagree: {stats['systems disagree']}). "
        f"Skipped: {dict(skipped)}. Pack: {a.pack} {a.model}, min p {a.min_p}.\n", encoding="utf-8")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
