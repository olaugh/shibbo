#!/usr/bin/env python3
"""
Download and convert the Oxford OALD English phonetic transcription
(alanackart/English-phonetic-transcription) for OOV words into Arpabet.

The notation is British SAMPA:
  Stress: ' = primary, . = syllable boundary (skip), + = linking (skip)
  Vowels: I=IH @=AH e=EH &=AE U=UH 0=AO V=AH i=IY u=UW O=AO A=AA 3=ER
  Diphthongs (bigrams): eI=EY @U=OW aI=AY aU=AW OI/oI=OY e@=EH+R
  Affricates (bigrams): tS=CH dZ=JH
  Consonants: p b t d k g f v T=TH D=DH s z S=SH Z=ZH h m n N=NG l R=R w j=Y

Output: data/oald_arpabet.tsv  (WORD\tARPABET...)
"""

import json, os, sys, urllib.request

URL     = "https://raw.githubusercontent.com/alanackart/English-phonetic-transcription/master/English-phonetic-transcription.json"
OOV_IN  = os.path.join(os.path.dirname(__file__), "../data/oov.txt")
TSV_OUT = os.path.join(os.path.dirname(__file__), "../data/oald_arpabet.tsv")

# ---------------------------------------------------------------------------
# Mapping tables (char-by-char, so bigrams must be checked first)
# ---------------------------------------------------------------------------

# Bigrams → one or two Arpabet phones
BIGRAMS: dict[tuple, list[str]] = {
    # Affricates
    ('t', 'S'): ['CH'],
    ('d', 'Z'): ['JH'],
    # Diphthongs
    ('e', 'I'): ['EY'],
    ('@', 'U'): ['OW'],
    ('a', 'I'): ['AY'],
    ('a', 'U'): ['AW'],
    ('O', 'I'): ['OY'],
    ('o', 'I'): ['OY'],
    # SQUARE vowel /ɛə/ → American EH R
    ('e', '@'): ['EH', 'R'],
}

# Single characters → Arpabet phone
UNIGRAMS: dict[str, str] = {
    # Vowels
    'I': 'IH',   # /ɪ/
    '@': 'AH',   # /ə/
    'e': 'EH',   # /ɛ/
    '&': 'AE',   # /æ/
    'U': 'UH',   # /ʊ/
    '0': 'AO',   # /ɒ/
    'V': 'AH',   # /ʌ/
    'i': 'IY',   # /iː/
    'u': 'UW',   # /uː/
    'O': 'AO',   # /ɔː/
    'A': 'AA',   # /ɑː/
    '3': 'ER',   # /ɜː/
    'a': 'AE',   # bare /a/ (rare outside bigrams)
    'o': 'AO',   # bare /ɒ/ (rare outside bigrams)
    # Consonants
    'p': 'P',  'b': 'B',
    't': 'T',  'd': 'D',
    'k': 'K',  'g': 'G',
    'f': 'F',  'v': 'V',
    'T': 'TH', 'D': 'DH',
    's': 'S',  'z': 'Z',
    'S': 'SH', 'Z': 'ZH',
    'h': 'HH',
    'm': 'M',  'n': 'N',  'N': 'NG',
    'l': 'L',  'R': 'R',
    'w': 'W',  'j': 'Y',
}

SKIP = set(".'+-")

VOWELS = {'IY','IH','EY','EH','AE','AA','AO','OW','UH','UW','AH','ER','AY','AW','OY'}


def sampa_to_arpabet(s: str) -> list[str]:
    """Convert an OALD SAMPA string to a list of Arpabet phones."""
    result = []
    pending_stress = False
    has_stress = "'" in s

    i = 0
    while i < len(s):
        c = s[i]

        if c == "'":
            pending_stress = True
            i += 1
            continue

        if c in SKIP:
            i += 1
            continue

        # Try bigram
        if i + 1 < len(s):
            bigram = (c, s[i + 1])
            if bigram in BIGRAMS:
                phones = BIGRAMS[bigram]
                for phone in phones:
                    if phone in VOWELS:
                        stress = 1 if pending_stress else 0
                        result.append(phone + str(stress))
                        pending_stress = False
                    else:
                        result.append(phone)
                i += 2
                continue

        # Single character
        phone = UNIGRAMS.get(c)
        if phone:
            if phone in VOWELS:
                stress = 1 if pending_stress else 0
                result.append(phone + str(stress))
                pending_stress = False
            else:
                result.append(phone)
        # else: unknown char, skip

        i += 1

    # No stress markers: assign 1 to the first vowel
    if not has_stress:
        for j, p in enumerate(result):
            if p[:-1] in VOWELS:
                result[j] = p[:-1] + '1'
                break

    return result


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

with open(OOV_IN) as f:
    oov = {l.strip().upper() for l in f if l.strip()}

print("Loading OALD JSON ...", file=sys.stderr)
with urllib.request.urlopen(URL) as resp:
    data = json.load(resp)

hits = 0
with open(TSV_OUT, 'w') as out:
    for word_raw, sampa in data.items():
        word = word_raw.upper().lstrip("'")
        if word not in oov:
            continue
        phones = sampa_to_arpabet(sampa)
        if phones:
            out.write(f"{word}\t{' '.join(phones)}\n")
            hits += 1

print(f"Wrote {hits:,} entries to {TSV_OUT}")
