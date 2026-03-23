#!/usr/bin/env python3
"""
Build a stratified eval word list from the Scrabble union lexicon.

Strata:
  - All 2-letter words (complete)
  - Random sample of 3-letter words
  - Random sample of 6-8 letter words
  - Words heavy in Q/Z/X/J/V (pronunciation stress-tests)

Output: eval/wordlist.txt
"""

import glob, os, random

random.seed(42)

LEXICA_DIR = os.path.join(os.path.dirname(__file__), "../data/lexica")
OUT        = os.path.join(os.path.dirname(__file__), "../eval/wordlist.txt")

scrabble = set()
for path in glob.glob(os.path.join(LEXICA_DIR, "*.txt")):
    with open(path) as f:
        for line in f:
            w = line.strip()
            if w: scrabble.add(w.upper())

two    = sorted(w for w in scrabble if len(w) == 2)
three  = sorted(w for w in scrabble if len(w) == 3)
medium = sorted(w for w in scrabble if 6 <= len(w) <= 8)
hard   = sorted(w for w in scrabble if len(w) >= 5 and
                sum(1 for c in w if c in 'QZXJV') >= 2)

sample = set(
    two +
    random.sample(three,  min(50,  len(three))) +
    random.sample(medium, min(150, len(medium))) +
    random.sample(hard,   min(50,  len(hard)))
)

with open(OUT, 'w') as f:
    for w in sorted(sample):
        f.write(w + '\n')

print(f"Wrote {len(sample)} words to {OUT}")
