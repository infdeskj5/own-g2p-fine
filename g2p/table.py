#!/usr/bin/env python3
"""
Builds data/readings_table.tsv: the readings each character may take, from CC-CEDICT (CC BY-SA 4.0) and
CPP's POLYPHONIC_CHARS.txt (g2pW, Apache-2.0). data/candidates.tsv still replaces an entry at prepare time.

A CC-CEDICT reading of a one-character headword (simplified form, lower-cased, numbered tones) is kept unless
all its definitions are "variant of ..." or it is only a Taiwan pronunciation ("Taiwan pr."). The table is
committed so that every build uses the same one; run again to update it from a newer CC-CEDICT:

  python -m g2p.table [--cedict path/to/cedict_1_0_ts_utf-8_mdbg.zip]
"""

import argparse
import re
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

from .common import CEDICT_URL, CPP_CHARS, ROOT, canon, fetch, is_hanzi, read_lines, sha256

OUT = ROOT / "data" / "readings_table.tsv"
ENTRY = re.compile(r"^(\S+) (\S+) \[([^\]]+)\] /(.*)/$")
VARIANT = re.compile(r"^(old |archaic |Japanese |ancient )?variant of")


def kind(defs):
    if all(VARIANT.match(d) for d in defs):
        return "variant"
    if any("Taiwan pr." in d for d in defs) and all("Taiwan pr." in d or d.startswith(("used in", "see ")) for d in defs):
        return "taiwan"
    return "ok"


def build(cedict_zip, cpp_chars):
    z = zipfile.ZipFile(cedict_zip)
    text = z.read(z.namelist()[0]).decode("utf-8")
    date = re.search(r"^#! date=(\S+)", text, re.M)
    readings = defaultdict(lambda: defaultdict(list))
    for line in text.splitlines():
        m = ENTRY.match(line)
        if not m or line.startswith("#"):
            continue
        _, simp, py, defs = m.groups()
        if len(simp) == 1 and is_hanzi(simp) and " " not in py.strip():
            p = canon(py)
            if p and re.fullmatch(r"[a-z]+[1-5]", p):
                readings[simp][p].extend(defs.split("/"))
    table = defaultdict(set)
    for c, rd in readings.items():
        for p, defs in rd.items():
            if kind(defs) == "ok":
                table[c].add(p)
    for line in read_lines(cpp_chars):
        parts = line.split("\t")
        if len(parts) >= 2 and len(parts[0]) == 1:
            table[parts[0]].add(canon(parts[1]))
    return {c: sorted(r) for c, r in table.items() if r}, (date.group(1) if date else "?")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cedict", help="CC-CEDICT zip (default: download the current one)")
    ap.add_argument("--work", default="build/sources")
    a = ap.parse_args()
    work = Path(a.work)
    cedict = Path(a.cedict) if a.cedict else fetch(CEDICT_URL, work / "cedict.zip")
    cpp = fetch(CPP_CHARS, work / "cpp_chars.txt")
    table, date = build(cedict, cpp)
    poly = sum(len(r) > 1 for r in table.values())
    head = [f"# Readings per character. From CC-CEDICT (published {date}, zip sha256 {sha256(cedict)[:16]}; "
            "CC BY-SA 4.0, https://cc-cedict.org) and CPP's POLYPHONIC_CHARS.txt (g2pW, Apache-2.0).",
            "# Built by g2p/table.py: variant-only and Taiwan-only readings left out. data/candidates.tsv overrides entries.",
            f"# {len(table)} characters, {poly} with 2+ readings.",
            "char\treadings"]
    OUT.write_text("\n".join(head + [f"{c}\t{' '.join(r)}" for c, r in sorted(table.items())]) + "\n",
                   encoding="utf-8", newline="\n")
    print(f"{OUT}: {len(table)} characters, {poly} with 2+ readings")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
