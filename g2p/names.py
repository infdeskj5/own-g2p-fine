#!/usr/bin/env python3
"""
Synthetic sentences with surnames read differently from their character (纪 ji3, 任 ren2, 曾 zeng1, 单 shan4...).

data/surnames.tsv gives the surnames and their readings, data/name_templates.tsv the sentence templates
and data/given_chars.txt the characters of given names (only one-reading ones are used, so the surname is the
only polyphone of the name). Only the surname is labelled.

A sentence is dropped when a dictionary word other than the surname covers a character of the surname
(华丽, 小便, 都明白...): there the everyday reading may be the right one. The words are
data/surname_words.txt, CC-CEDICT words that hold a surname character (build it with --build-words).

g2p/prepare.py always writes the test templates' sentences to test_names.jsonl (scored like the other tests)
and with --names adds the train templates' sentences to the training data, and a few more of them, with other
names, to the dev set: so the checkpoint chosen by the dev score is one that reads the surnames (the dev set of
CPP and AISHELL-3 alone cannot see them, and a fine-tuning on names had its best dev score at step 0).

  python -m g2p.names --build-words --cedict cedict_1_0_ts_utf-8_mdbg.zip   (rewrites data/surname_words.txt)
  python -m g2p.names [--per 120] [--per-test 12]                           (prints a sample)
"""

import argparse
import random
import sys
import zipfile
from pathlib import Path

from .common import ROOT, canon

DATA = ROOT / "data"


def rows(path):
    lines = [x for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip() and not x.startswith("#")]
    head = lines[0].split("\t")
    return [dict(zip(head, x.split("\t"))) for x in lines[1:]]


def surnames(table):
    """[(surname, readings)] whose readings the table has; one-reading characters keep no label."""
    out = []
    for r in rows(DATA / "surnames.tsv"):
        s, ps = r["surname"], [canon(p) for p in r["reading"].split()]
        if len(s) != len(ps):
            raise ValueError(f"surnames.tsv: {s} has {len(ps)} readings")
        for c, p in zip(s, ps):
            if p not in table.get(c, ()):
                raise ValueError(f"surnames.tsv: {c} {p} is not in the readings table")
        out.append((s, ps))
    return out


def given_chars(table):
    text = "".join(x for x in (DATA / "given_chars.txt").read_text(encoding="utf-8").splitlines() if not x.startswith("#"))
    return sorted({c for c in text if len(table.get(c, ())) == 1})


def words():
    path = DATA / "surname_words.txt"
    if not path.exists():
        return set()
    return {x for x in path.read_text(encoding="utf-8").splitlines() if x and not x.startswith("#")}


def clash(text, at, n, dict_words):
    """A dictionary word other than the surname itself covers a character of text[at:at+n]."""
    for k in range(2, 5):
        for j in range(max(0, at - k + 1), min(len(text) - k, at + n - 1) + 1):
            if (j, k) != (at, n) and text[j:j + k] in dict_words:
                return True
    return False


def generate(table, per=120, per_test=12, per_dev=6, seed=13):
    """(train rows, test rows, dev rows) in prepare.py's format: {"id", "split", "text", "labels"}.
    The dev sentences use the train templates with other names; they are made last, so the train and test
    sentences do not depend on per_dev."""
    given, dict_words = given_chars(table), words()
    temps = rows(DATA / "name_templates.tsv")
    out = {"train": [], "test": [], "dev": []}
    seen = set()
    rnd = random.Random(seed)
    for split, count in (("train", per), ("test", per_test), ("dev", per_dev)):
        ts = [t["template"] for t in temps if t["split"] == ("train" if split == "dev" else split)]
        for s, ps in surnames(table):
            made = tries = 0
            while made < count and tries < count * 30:
                tries += 1
                t = rnd.choice(ts)
                name = s if "{S}" in t else s + "".join(rnd.choice(given) for _ in range(rnd.choice((1, 2, 2))))
                text = t.replace("{S}", name).replace("{N}", name)
                at = t.index("{")
                if text in seen or clash(text, at, len(s), dict_words):
                    continue
                labels = [[at + k, p] for k, (c, p) in enumerate(zip(s, ps)) if len(table.get(c, ())) > 1]
                if not labels:
                    continue
                seen.add(text)
                out[split].append({"id": f"names/{split}/{len(out[split])}", "split": split, "text": text, "labels": labels})
                made += 1
    return out["train"], out["test"], out["dev"]


def build_words(cedict_zip):
    chars = {c for r in rows(DATA / "surnames.tsv") for c in r["surname"]}
    z = zipfile.ZipFile(cedict_zip)
    name = next(n for n in z.namelist() if n.endswith(".u8") or n.endswith(".txt"))
    found = set()
    for line in z.read(name).decode("utf-8").splitlines():
        if line.startswith("#") or " " not in line:
            continue
        simp = line.split(" ")[1]
        if 2 <= len(simp) <= 4 and any(c in chars for c in simp) and not any(c.isascii() for c in simp):
            found.add(simp)
    head = ["# CC-CEDICT words (2-4 characters, simplified) that hold a character of data/surnames.tsv.",
            "# CC-CEDICT: CC BY-SA 4.0, https://cc-cedict.org. Built by: python -m g2p.names --build-words --cedict <zip>"]
    (DATA / "surname_words.txt").write_text("\n".join(head + sorted(found)) + "\n", encoding="utf-8", newline="\n")
    print(f"{len(found)} words -> data/surname_words.txt")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--build-words", action="store_true")
    ap.add_argument("--cedict", default="")
    ap.add_argument("--per", type=int, default=120)
    ap.add_argument("--per-test", type=int, default=12)
    a = ap.parse_args()
    if a.build_words:
        build_words(a.cedict)
        return
    from .prepare import load_table
    table = load_table(None)
    train, test, dev = generate(table, a.per, a.per_test)
    print(f"train {len(train)}, test {len(test)}, dev {len(dev)}")
    for r in train[:: max(1, len(train) // 30)] + test[:: max(1, len(test) // 10)]:
        print(r["id"], r["text"], r["labels"])


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
