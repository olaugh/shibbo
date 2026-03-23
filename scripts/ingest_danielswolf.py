#!/usr/bin/env python3
"""
Download and convert DanielSWolf/wiki-pronunciation-dict English entries
for OOV words into Arpabet.

Output: data/danielswolf_arpabet.tsv  (WORD\tARPABET...)
"""

import json, os, sys, urllib.request

URL     = "https://raw.githubusercontent.com/DanielSWolf/wiki-pronunciation-dict/master/dictionaries/en.json"
OOV_IN  = os.path.join(os.path.dirname(__file__), "../data/oov.txt")
TSV_OUT = os.path.join(os.path.dirname(__file__), "../data/danielswolf_arpabet.tsv")

# ---------------------------------------------------------------------------
# Token-level IPA → Arpabet maps
# ---------------------------------------------------------------------------

# Diphthong bigrams (checked first, consume two tokens → one or two Arpabet phones)
BIGRAMS: dict[tuple, list[str]] = {
    # Affricates
    ('d',  'ʒ'): ['JH'],
    ('t',  'ʃ'): ['CH'],
    ('t',  's'): ['T', 'S'],
    ('d',  'z'): ['D', 'Z'],
    ('t',  'ɹ'): ['T', 'R'],
    ('d',  'ɹ'): ['D', 'R'],
    # Diphthongs
    ('e',  'ɪ'): ['EY'],
    ('ə',  'ʊ'): ['OW'],
    ('a',  'ɪ'): ['AY'],
    ('a',  'ʊ'): ['AW'],
    ('ɔ',  'ɪ'): ['OY'],
    # Rhotic pairs → keep both phones
    ('ə',  'ɹ'): ['ER'],
    ('ɜ',  'ɹ'): ['ER'],
    ('ɪ',  'ə'): ['IH', 'AH'],
    ('i',  'ə'): ['IY', 'AH'],
    ('ɪ',  'ɹ'): ['IH', 'R'],
    ('ɔ',  'ɹ'): ['AO', 'R'],
    ('ɛ',  'ɹ'): ['EH', 'R'],
    ('ɑ',  'ɹ'): ['AA', 'R'],
    ('æ',  'ɹ'): ['AE', 'R'],
    ('ʊ',  'ə'): ['UH', 'AH'],
    ('ʊ',  'ɹ'): ['UH', 'R'],
    ('u',  'ə'): ['UW', 'AH'],
    ('ɒ',  'ɹ'): ['AO', 'R'],
    ('ɛ',  'ə'): ['EH', 'AH'],
    ('i',  'ɪ'): ['IY'],   # /iː/ split as two tokens
}

# Single-token IPA → Arpabet
UNIGRAMS: dict[str, str] = {
    # Vowels
    'i':  'IY',
    'ɪ':  'IH',
    'e':  'EY',   # bare 'e' (outside a bigram) → EY
    'ɛ':  'EH',
    'æ':  'AE',
    'ɑ':  'AA',
    'ɒ':  'AA',   # British rounded low-back
    'ɔ':  'AO',
    'ə':  'AH',
    'ɜ':  'ER',
    'ʊ':  'UH',
    'u':  'UW',
    'a':  'AY',   # bare 'a' outside bigram is rare; treat as AY nucleus
    # Consonants
    'p':  'P',  'b':  'B',
    't':  'T',  'd':  'D',
    'k':  'K',  'ɡ':  'G',  'g': 'G',
    'f':  'F',  'v':  'V',
    'θ':  'TH', 'ð':  'DH',
    's':  'S',  'z':  'Z',
    'ʃ':  'SH', 'ʒ':  'ZH',
    'h':  'HH',
    'm':  'M',
    'n':  'N',
    'ŋ':  'NG',
    'l':  'L',
    'ɹ':  'R',  'r':  'R',
    'w':  'W',
    'j':  'Y',
}

VOWELS = {'IY','IH','EY','EH','AE','AA','AO','OW','UH','UW','AH','ER','AY','AW','OY'}


def tokens_to_arpabet(tokens: list[str]) -> list[str]:
    """Convert a list of IPA tokens to Arpabet phones."""
    result = []
    i = 0
    while i < len(tokens):
        # Try bigram first
        if i + 1 < len(tokens):
            bigram = (tokens[i], tokens[i + 1])
            if bigram in BIGRAMS:
                result.extend(BIGRAMS[bigram])
                i += 2
                continue
        # Single token
        tok = tokens[i]
        arpa = UNIGRAMS.get(tok)
        if arpa:
            result.append(arpa)
        # else: unknown token, skip
        i += 1

    # Assign stress: mark the first vowel as primary (1), rest as 0
    # (DanielSWolf has no stress markers — this is a reasonable default)
    first_vowel_done = False
    stressed = []
    for phone in result:
        if phone in VOWELS:
            if not first_vowel_done:
                stressed.append(phone + '1')
                first_vowel_done = True
            else:
                stressed.append(phone + '0')
        else:
            stressed.append(phone)
    return stressed


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

with open(OOV_IN) as f:
    oov = {l.strip().upper() for l in f if l.strip()}

print(f"Loading DanielSWolf en.json ...", file=sys.stderr)
with urllib.request.urlopen(URL) as resp:
    data = json.load(resp)

hits = 0
with open(TSV_OUT, 'w') as out:
    for word_raw, variants in data.items():
        word = word_raw.upper()
        if word not in oov:
            continue
        # Use the first variant
        tokens = variants[0].split()
        phones = tokens_to_arpabet(tokens)
        if phones:
            out.write(f"{word}\t{' '.join(phones)}\n")
            hits += 1

print(f"Wrote {hits:,} entries to {TSV_OUT}")
