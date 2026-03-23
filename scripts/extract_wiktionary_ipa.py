#!/usr/bin/env python3
"""
Stream kaikki.org English JSONL and extract IPA entries for OOV words.
Reads from stdin so it can be piped directly from curl.

Usage:
    curl -sL --compressed <url> | python3 extract_wiktionary_ipa.py
"""

import json
import os
import sys

OOV_PATH = os.path.join(os.path.dirname(__file__), "../data/oov.txt")
OUT_PATH  = os.path.join(os.path.dirname(__file__), "../data/wiktionary_ipa.tsv")

# Load OOV words into a set for O(1) lookup
with open(OOV_PATH) as f:
    oov = {line.strip().upper() for line in f if line.strip()}

print(f"Loaded {len(oov):,} OOV words to match", file=sys.stderr)

hits = 0
lines_read = 0

with open(OUT_PATH, "w") as out:
    for raw in sys.stdin:
        lines_read += 1
        if lines_read % 100_000 == 0:
            print(f"  {lines_read:,} lines read, {hits:,} hits so far...", file=sys.stderr)

        try:
            entry = json.loads(raw)
        except json.JSONDecodeError:
            continue

        word = entry.get("word", "").upper()
        if word not in oov:
            continue

        sounds = entry.get("sounds", [])
        ipas = [s["ipa"] for s in sounds if "ipa" in s]
        if not ipas:
            continue

        # Write one line per IPA variant: WORD\tIPA
        for ipa in ipas:
            out.write(f"{word}\t{ipa}\n")
        hits += 1

print(f"Done. {lines_read:,} lines read, {hits:,} OOV words with IPA written to {OUT_PATH}",
      file=sys.stderr)
