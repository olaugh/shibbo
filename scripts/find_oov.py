#!/usr/bin/env python3
"""Cross-reference the union Scrabble word list against CMU dict, emit OOV words."""

import glob
import os

LEXICA_DIR = os.path.join(os.path.dirname(__file__), "../data/lexica")
CMUDICT    = os.path.join(os.path.dirname(__file__), "../data/cmudict/cmudict.dict")
OOV_OUT    = os.path.join(os.path.dirname(__file__), "../data/oov.txt")

# Load union of all Scrabble words (uppercase)
scrabble = set()
for path in glob.glob(os.path.join(LEXICA_DIR, "*.txt")):
    with open(path) as f:
        for line in f:
            w = line.strip()
            if w:
                scrabble.add(w.upper())

print(f"Scrabble union: {len(scrabble):,} words")

# Load CMU dict headwords.
# Some entries have alternate pronunciations marked with (2), (3), etc. — strip those.
cmu = set()
with open(CMUDICT) as f:
    for line in f:
        if line.startswith(";"):
            continue
        word = line.split()[0].upper()
        # Strip alternate-pronunciation suffix like (2)
        if word.endswith(")") and "(" in word:
            word = word[:word.index("(")]
        cmu.add(word)

print(f"CMU dict:       {len(cmu):,} unique headwords")

# OOV = words in Scrabble union that have no CMU entry
oov = sorted(scrabble - cmu)
print(f"OOV words:      {len(oov):,}")

with open(OOV_OUT, "w") as f:
    for w in oov:
        f.write(w + "\n")

print(f"Written to {OOV_OUT}")
