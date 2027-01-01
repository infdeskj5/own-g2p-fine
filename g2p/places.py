#!/usr/bin/env python3
"""
Synthetic sentences with place names whose characters are read differently from usual (六安 lu4, 台州 tai1,
成都 du1, 单县 shan4, 乐亭 lao4...).

data/places.tsv lists the places and the readings of their labelled characters; data/place_templates.tsv the
sentence templates ({P}: the place). Only the labelled characters of the place are labelled; the rest of the
sentence keeps no label.

Building data/places.tsv (--build, from CC-CEDICT, CC BY-SA 4.0): one-reading entries of 2-4 characters whose
pinyin is capitalised (a proper noun) and whose definition names a place (county, city, district, prefecture,
province, town, township, village, banner, river, lake, mountain, place name). A character of such a name is
labelled when it has 2+ readings in the readings table, the place gives it one of them, and that reading is rare
for the character: under 25% of its labels in own-g2p-fine's CPP + AISHELL-3 training sentences (--train). A place
with no such character is left out, and so are a place whose labelled characters the training sentences read
otherwise at least as often as the place's way (黄陂 bei1, 单县 dan1: the tests follow those transcripts) and the
Taiwan-only forms of CC-CEDICT ("(Tw)"). data/place_words.txt: the CC-CEDICT words (2-4 characters) that hold a labelled
character, for the clash test.

A sentence is dropped when a dictionary word that is not inside the place covers a labelled character (the place
would not be read as a word there).

g2p/prepare.py always writes the test templates' sentences to test_places.jsonl, and with --places adds the train
templates' sentences to the training data and a few more of them to the dev set.

  python -m g2p.places --build --cedict cedict_1_0_ts_utf-8_mdbg.zip --train build/data/train.jsonl
  python -m g2p.places                                           (prints a sample)
"""

import argparse
import json
import random
import re
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from .common import ROOT, canon

DATA = ROOT / "data"
PLACE = re.compile(r"\b(county|city|district|prefecture|province|town|township|village|banner|river|lake|mountain|"
                   r"place name)\b", re.I)
RARE = 0.25


def rows(path):
    lines = [x for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip() and not x.startswith("#")]
    head = lines[0].split("\t")
    return [dict(zip(head, x.split("\t"))) for x in lines[1:]]


def places(table):
    """[(place, {index: reading})] of data/places.tsv whose readings the table has."""
    out = []
    for r in rows(DATA / "places.tsv"):
        p, labels = r["place"], {}
        for x in r["labels"].split():
            i, py = x.split(":")
            i, py = int(i), canon(py)
            if py not in table.get(p[i], ()):
                raise ValueError(f"places.tsv: {p[i]} {py} is not in the readings table")
            labels[i] = py
        out.append((p, labels))
    return out


def words():
    path = DATA / "place_words.txt"
    if not path.exists():
        return set()
    return {x for x in path.read_text(encoding="utf-8").splitlines() if x and not x.startswith("#")}


def clash(text, at, n, labelled, dict_words):
    """A dictionary word that is not inside text[at:at+n] covers one of the labelled positions."""
    for k in range(2, 5):
        for j in range(max(0, min(labelled) - k + 1), min(len(text) - k, max(labelled)) + 1):
            if at <= j and j + k <= at + n:
                continue
            if any(j <= i < j + k for i in labelled) and text[j:j + k] in dict_words:
                return True
    return False


def generate(table, per=20, per_test=3, per_dev=1, seed=17):
    """(train rows, test rows, dev rows) in prepare.py's format. The dev sentences use the train templates; they
    are made last, so the train and test sentences do not depend on per_dev."""
    dict_words = words()
    temps = rows(DATA / "place_templates.tsv")
    out = {"train": [], "test": [], "dev": []}
    seen = set()
    rnd = random.Random(seed)
    plist = places(table)
    for split, count in (("train", per), ("test", per_test), ("dev", per_dev)):
        ts = [t["template"] for t in temps if t["split"] == ("train" if split == "dev" else split)]
        for p, labels in plist:
            made = 0
            for t in rnd.sample(ts, len(ts)):
                if made >= count:
                    break
                text = t.replace("{P}", p)
                at = t.index("{P}")
                pos = [at + i for i in labels]
                if text in seen or clash(text, at, len(p), pos, dict_words):
                    continue
                seen.add(text)
                out[split].append({"id": f"places/{split}/{len(out[split])}", "split": split, "text": text,
                                   "labels": [[at + i, py] for i, py in sorted(labels.items())]})
                made += 1
    return out["train"], out["test"], out["dev"]


def build(cedict_zip, train_jsonl):
    from .prepare import load_table
    table = load_table(None)
    freq, sents = defaultdict(Counter), []
    for line in open(train_jsonl, encoding="utf-8"):
        r = json.loads(line)
        if r["id"].startswith(("cpp", "aishell3")):
            sents.append((r["text"], dict((i, p) for i, p in r["labels"])))
            for i, p in r["labels"]:
                freq[r["text"][i]][p] += 1
    z = zipfile.ZipFile(cedict_zip)
    name = next(n for n in z.namelist() if n.endswith(".u8") or n.endswith(".txt"))
    entries = defaultdict(list)
    for line in z.read(name).decode("utf-8").splitlines():
        m = re.match(r"(\S+) (\S+) \[([^\]]+)\] /(.*)/$", line)
        if m and not line.startswith("#"):
            entries[m.group(2)].append((m.group(3), m.group(4)))
    found = []
    for w, es in sorted(entries.items()):
        if not 2 <= len(w) <= 4 or any(c.isascii() for c in w) or len({e[0] for e in es}) != 1:
            continue
        py, defs = es[0]
        if not py[:1].isupper() or not any(PLACE.search(d) for _, d in es) or "(Tw)" in defs:
            continue
        syl = [canon(x.lower()) for x in py.split()]
        if len(syl) != len(w):
            continue
        labels = []
        for i, (c, p) in enumerate(zip(w, syl)):
            n = sum(freq[c].values())
            if len(table.get(c, ())) > 1 and p in table[c] and n and freq[c][p] / n < RARE:
                labels.append(f"{i}:{p}")
        if labels:
            found.append((w, " ".join(syl), " ".join(labels), defs.split("/")[0][:80]))
    dropped = []
    for x in list(found):  # the training transcripts against the place's readings
        w, want = x[0], {int(l.split(":")[0]): l.split(":")[1] for l in x[2].split()}
        agree = against = 0
        for t, lab in sents:
            at = t.find(w)
            while at >= 0:
                for i, p in want.items():
                    if at + i in lab:
                        agree += lab[at + i] == p
                        against += lab[at + i] != p
                at = t.find(w, at + 1)
        if against and against >= agree:
            found.remove(x)
            dropped.append(f"{w} ({agree}/{against})")
    chars = {w[int(l.split(":")[0])] for w, _, ls, _ in found for l in ls.split()}
    head = ["# Place names of CC-CEDICT (CC BY-SA 4.0, https://cc-cedict.org) with a character read in a way that is rare",
            f"# for it (under {RARE:.0%} of its labels in own-g2p-fine's training sentences). labels: index:reading of the",
            "# labelled characters. Built by: python -m g2p.places --build --cedict <zip> --train build/data/train.jsonl",
            "place\treading\tlabels\tcc-cedict definition"]
    (DATA / "places.tsv").write_text("\n".join(head + ["\t".join(x) for x in found]) + "\n", encoding="utf-8", newline="\n")
    ws = sorted({w for w in entries if 2 <= len(w) <= 4 and any(c in chars for c in w) and not any(c.isascii() for c in w)})
    (DATA / "place_words.txt").write_text(
        "\n".join(["# CC-CEDICT words (2-4 characters, simplified) that hold a labelled character of data/places.tsv.",
                   "# CC-CEDICT: CC BY-SA 4.0, https://cc-cedict.org. Built by: python -m g2p.places --build"] + ws) + "\n",
        encoding="utf-8", newline="\n")
    print(f"{len(found)} places ({len(chars)} characters) -> data/places.tsv; {len(ws)} words -> data/place_words.txt")
    print("left out, the training transcripts reading them otherwise (agree/against):", ", ".join(dropped))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--cedict", default="")
    ap.add_argument("--train", default=str(ROOT / "build" / "data" / "train.jsonl"))
    a = ap.parse_args()
    if a.build:
        build(a.cedict, a.train)
        return
    from .prepare import load_table
    train, test, dev = generate(load_table(None))
    print(f"train {len(train)}, test {len(test)}, dev {len(dev)}")
    for r in train[:: max(1, len(train) // 25)] + test[:: max(1, len(test) // 10)]:
        print(r["id"], r["text"], r["labels"])


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
