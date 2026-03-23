#!/usr/bin/env python3
"""
Run g2p-en on all OOV words not yet covered by curated sources.

Reads already-covered words from:
  data/wiktionary_arpabet.tsv
  data/danielswolf_arpabet.tsv
  data/oald_arpabet.tsv

Writes g2p predictions for the remainder to:
  data/g2p_arpabet.tsv   (WORD\tARPABET... — flagged as machine-generated)

Progress is checkpointed to data/g2p_arpabet.tsv so the run can be resumed.
"""

import os, sys
from g2p_en import G2p

OOV_IN   = os.path.join(os.path.dirname(__file__), "../data/oov.txt")
CURATED  = [
    os.path.join(os.path.dirname(__file__), "../data/wiktionary_arpabet.tsv"),
    os.path.join(os.path.dirname(__file__), "../data/danielswolf_arpabet.tsv"),
    os.path.join(os.path.dirname(__file__), "../data/oald_arpabet.tsv"),
]
TSV_OUT  = os.path.join(os.path.dirname(__file__), "../data/g2p_arpabet.tsv")

# Load words already covered by curated sources
covered = set()
for path in CURATED:
    with open(path) as f:
        for line in f:
            covered.add(line.split('\t')[0].strip())

# Load full OOV list
with open(OOV_IN) as f:
    oov = [l.strip() for l in f if l.strip()]

# Find words still needing G2P, minus any already in the checkpoint file
already_done = set()
if os.path.exists(TSV_OUT):
    with open(TSV_OUT) as f:
        for line in f:
            already_done.add(line.split('\t')[0].strip())

todo = [w for w in oov if w not in covered and w not in already_done]

print(f"OOV total:       {len(oov):,}")
print(f"Curated sources: {len(covered):,}")
print(f"Already G2P'd:   {len(already_done):,}")
print(f"To process:      {len(todo):,}")

if not todo:
    print("Nothing to do.")
    sys.exit(0)

g2p = G2p()

BATCH = 500
done = 0

with open(TSV_OUT, 'a') as out:
    for i, word in enumerate(todo):
        phones = g2p(word.lower())
        # g2p returns a flat list of phones and spaces; filter to phones only
        phones = [p for p in phones if p != ' ']
        if phones:
            out.write(f"{word}\t{' '.join(phones)}\n")
        done += 1

        if done % BATCH == 0:
            out.flush()
            pct = 100 * done / len(todo)
            print(f"  {done:,}/{len(todo):,}  ({pct:.1f}%)", flush=True)

print(f"Done. Wrote {done:,} G2P entries to {TSV_OUT}")
