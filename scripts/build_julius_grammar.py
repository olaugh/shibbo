#!/usr/bin/env python3
"""
Build a Julius grammar + dictionary for constrained Scrabble word recognition.

Reads all curated and G2P Arpabet TSVs and emits:
  julius/scrabble.voca   — word pronunciations in Julius format
  julius/scrabble.grammar — single-word grammar

Then compiles to julius/scrabble.dfa + julius/scrabble.dict via mkdfa.pl.

The phoneme set is lowercased Arpabet without stress digits (e.g. AH1 → ah),
matching the ENVR-v5.4 acoustic model conventions.

Usage:
  python3 scripts/build_julius_grammar.py [--lexicon NWL23|CSW24|all]
  # Then compile:
  cd julius && mkdfa.pl scrabble
"""

import glob, os, re, subprocess, sys, argparse

LEXICA_DIR = os.path.join(os.path.dirname(__file__), "../data/lexica")
JULIUS_DIR = os.path.join(os.path.dirname(__file__), "../julius")
os.makedirs(JULIUS_DIR, exist_ok=True)

# Priority-ordered pronunciation sources (first hit wins)
PRON_SOURCES = [
    os.path.join(os.path.dirname(__file__), "../data/wiktionary_arpabet.tsv"),
    os.path.join(os.path.dirname(__file__), "../data/danielswolf_arpabet.tsv"),
    os.path.join(os.path.dirname(__file__), "../data/oald_arpabet.tsv"),
    os.path.join(os.path.dirname(__file__), "../data/cmudict/cmudict.dict"),
    os.path.join(os.path.dirname(__file__), "../data/cambridge_arpabet.tsv"),
    os.path.join(os.path.dirname(__file__), "../data/espeak_arpabet.tsv"),
    os.path.join(os.path.dirname(__file__), "../data/g2p_arpabet.tsv"),
]


def strip_stress(phone: str) -> str:
    """AH1 → ah, R → r"""
    return re.sub(r'\d$', '', phone).lower()


def load_pronunciations() -> dict[str, list[str]]:
    """Return {WORD: [phone, phone, ...]} from all sources, first-hit wins."""
    pron: dict[str, list[str]] = {}

    for path in PRON_SOURCES:
        if not os.path.exists(path):
            continue
        is_cmudict = 'cmudict' in path
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith(';'):
                    continue
                parts = line.split()
                if len(parts) < 2:
                    continue

                if is_cmudict:
                    # cmudict format: WORD(2) P1 P2 ...  — strip alternate marker
                    word = parts[0].upper()
                    if word.endswith(')') and '(' in word:
                        word = word[:word.index('(')]
                    phones = parts[1:]
                else:
                    word = parts[0].upper()
                    phones = parts[1:]

                if word not in pron:
                    pron[word] = [strip_stress(p) for p in phones]

    return pron


def load_lexicon(name: str) -> set[str]:
    if name == 'all':
        words = set()
        for path in glob.glob(os.path.join(LEXICA_DIR, '*.txt')):
            with open(path) as f:
                for line in f:
                    w = line.strip()
                    if w: words.add(w.upper())
        return words
    path = os.path.join(LEXICA_DIR, f'{name}.txt')
    if not os.path.exists(path):
        sys.exit(f"Lexicon not found: {path}")
    with open(path) as f:
        return {line.strip().upper() for line in f if line.strip()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--lexicon', default='NWL23',
                        help='Lexicon name (NWL23, CSW24, all, ...)')
    args = parser.parse_args()

    print(f"Loading pronunciations...")
    pron = load_pronunciations()
    print(f"  {len(pron):,} words with pronunciations")

    print(f"Loading lexicon '{args.lexicon}'...")
    words = load_lexicon(args.lexicon)
    print(f"  {len(words):,} words in lexicon")

    covered = {w for w in words if w in pron}
    missing = words - covered
    print(f"  {len(covered):,} covered, {len(missing):,} missing pronunciations")

    # Write .voca
    voca_path = os.path.join(JULIUS_DIR, 'scrabble.voca')
    with open(voca_path, 'w') as f:
        # Silence markers required by Julius
        f.write('% NS_B\n<s>\tsil\n\n')
        f.write('% NS_E\n</s>\tsil\n\n')
        f.write('% WORD\n')
        for word in sorted(covered):
            phones = ' '.join(pron[word])
            f.write(f'{word}\t{phones}\n')

    print(f"Wrote {voca_path}  ({len(covered):,} entries)")

    # Write .grammar  — one WORD per utterance
    grammar_path = os.path.join(JULIUS_DIR, 'scrabble.grammar')
    with open(grammar_path, 'w') as f:
        f.write('S: NS_B WORD NS_E\n')

    print(f"Wrote {grammar_path}")

    # Write missing words list for reference
    missing_path = os.path.join(JULIUS_DIR, 'missing_pronunciations.txt')
    with open(missing_path, 'w') as f:
        for w in sorted(missing):
            f.write(w + '\n')
    print(f"Wrote {missing_path}  ({len(missing):,} words without pronunciation)")

    # Compile if mkdfa.pl is available
    mkdfa = subprocess.run(['which', 'mkdfa.pl'], capture_output=True, text=True)
    if mkdfa.returncode == 0:
        print("\nCompiling grammar with mkdfa.pl ...")
        result = subprocess.run(
            ['mkdfa.pl', 'scrabble'],
            cwd=JULIUS_DIR, capture_output=True, text=True
        )
        print(result.stdout)
        if result.returncode != 0:
            print("mkdfa.pl error:", result.stderr, file=sys.stderr)
        else:
            print("Compiled: scrabble.dfa + scrabble.dict")
    else:
        print("\nmkdfa.pl not found — run manually:")
        print(f"  cd julius && mkdfa.pl scrabble")


if __name__ == '__main__':
    main()
