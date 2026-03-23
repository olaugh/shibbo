#!/usr/bin/env python3
"""
Convert IPA transcriptions (Wiktionary style) to Arpabet.

Input:  data/wiktionary_ipa.tsv   (WORD\tIPA)
Output: data/wiktionary_arpabet.tsv (WORD\tARPABET...)
        data/wiktionary_arpabet_failures.txt (lines that produced no phones)
"""

import os
import re

TSV_IN   = os.path.join(os.path.dirname(__file__), "../data/wiktionary_ipa.tsv")
TSV_OUT  = os.path.join(os.path.dirname(__file__), "../data/wiktionary_arpabet.tsv")
FAIL_OUT = os.path.join(os.path.dirname(__file__), "../data/wiktionary_arpabet_failures.txt")

# ---------------------------------------------------------------------------
# IPA → Arpabet lookup table (greedy longest-match, so longer entries first)
# ---------------------------------------------------------------------------

# Vowel set for stress-digit application
VOWELS = {
    'IY', 'IH', 'EY', 'EH', 'AE', 'AA', 'AO', 'OW',
    'UH', 'UW', 'AH', 'ER', 'AY', 'AW', 'OY',
}

# Each entry: (ipa_string, arpabet_phone_or_empty)
# Longer strings must come before their prefixes.
MAPPINGS = [
    # --- Tie-bar affricates (U+0361 ͡ between letters) ---
    ('t͡ʃ', 'CH'), ('d͡ʒ', 'JH'),
    ('t͡s', 'T S'), ('d͡z', 'D Z'),

    # --- Plain affricates ---
    ('tʃ', 'CH'), ('dʒ', 'JH'),
    ('ts', 'T S'), ('dz', 'D Z'),

    # --- Diphthongs (must precede component vowels) ---
    ('eɪ', 'EY'), ('ɛɪ', 'EY'),
    ('oʊ', 'OW'), ('əʊ', 'OW'),
    ('aɪ', 'AY'), ('ʌɪ', 'AY'), ('ɑɪ', 'AY'),
    ('aʊ', 'AW'), ('æʊ', 'AW'),
    ('ɔɪ', 'OY'),
    ('ɪə', 'IH AH'), ('eə', 'EH AH'), ('ʊə', 'UH AH'),

    # --- Long vowels with ː ---
    ('iː', 'IY'), ('ɪː', 'IY'),
    ('uː', 'UW'), ('ʉː', 'UW'),
    ('ɑː', 'AA'), ('aː', 'AA'),
    ('ɔː', 'AO'),
    ('ɛː', 'EH'), ('eː', 'EY'),
    ('æː', 'AE'),
    ('øː', 'EH'),  # front rounded – approximate
    ('ɜː', 'ER'),

    # --- Rhotic/schwa-r ---
    ('ɝ', 'ER'), ('ɚ', 'ER'),
    ('ɜ', 'ER'),

    # --- Short vowels ---
    ('i',  'IY'),
    ('ɪ',  'IH'),
    ('e',  'EY'),   # in most Wiktionary en transcriptions this is /eɪ/ nucleus
    ('ɛ',  'EH'),
    ('æ',  'AE'),
    ('ɑ',  'AA'),
    ('ɒ',  'AA'),   # British rounded low-back → AA (closest Arpabet)
    ('ɔ',  'AO'),
    ('ɐ',  'AH'),
    ('ʌ',  'AH'),
    ('ə',  'AH'),
    ('ɘ',  'AH'),   # mid central unrounded
    ('ʊ',  'UH'),
    ('u',  'UW'),
    ('ʉ',  'UW'),   # close central rounded (Australian)
    ('o',  'OW'),
    ('ɨ',  'IH'),   # close central unrounded
    ('ɵ',  'AH'),   # close-mid central rounded
    ('ø',  'EH'),   # front rounded – approximate
    ('a',  'AE'),   # low front (catch-all; most 'a' in our data is in diphthongs)
    ('ä',  'AE'),

    # --- Consonants ---
    ('p',  'P'),  ('b',  'B'),
    ('t',  'T'),  ('d',  'D'),
    ('k',  'K'),  ('ɡ',  'G'),  ('g',  'G'),
    ('f',  'F'),  ('v',  'V'),
    ('θ',  'TH'), ('ð',  'DH'),
    ('s',  'S'),  ('z',  'Z'),
    ('ʃ',  'SH'), ('ʒ',  'ZH'),
    ('h',  'HH'), ('ɦ',  'HH'),
    ('m',  'M'),
    ('n',  'N'),
    ('ŋ',  'NG'),
    ('l',  'L'),  ('ɫ',  'L'),
    ('ɹ',  'R'),  ('r',  'R'),  ('ɾ',  'T'),  # flap → T (closest)
    ('ɽ',  'R'),  ('ɖ',  'D'),  ('ʈ',  'T'),  # retroflex
    ('w',  'W'),  ('ʍ',  'W'),
    ('j',  'Y'),
    ('x',  'K'),  ('ç',  'HH'),  # velar/palatal fricatives – approximate
    ('ʋ',  'V'),
    ('ʔ',  ''),   # glottal stop – drop
]

# Pre-sort by descending key length so greedy match works correctly
MAPPINGS.sort(key=lambda x: -len(x[0]))

# Characters to silently skip
SKIP = set('.ː\u032F\u0329\u0303\u02B0\u0325\u032A\u031A\u031D\u031E\u031F'
           '\u0320\u0308\u02B3\u02B7\u02E7\u0361')
# U+0361 ͡  - tie bar (we handle t͡ʃ etc. above, so bare ͡ is just noise)


def normalize(ipa: str) -> str:
    """Strip boundary markers and optional-sound parens."""
    ipa = ipa.strip()
    # Remove /.../ or [...]
    ipa = re.sub(r'^[/\[]|[/\]]$', '', ipa)
    # Remove parenthesised optional sounds entirely (conservative)
    ipa = re.sub(r'\([^)]*\)', '', ipa)
    return ipa


def ipa_to_arpabet(ipa_raw: str) -> list[str]:
    """Return a list of Arpabet phones, or [] on complete failure."""
    s = normalize(ipa_raw)
    tokens: list[str] = []
    pending_stress: int | None = None
    has_stress = 'ˈ' in s or 'ˌ' in s

    i = 0
    while i < len(s):
        c = s[i]

        # Stress markers
        if c == 'ˈ':
            pending_stress = 1
            i += 1
            continue
        if c == 'ˌ':
            pending_stress = 2
            i += 1
            continue

        # Skip markers
        if c in SKIP:
            i += 1
            continue

        # ASCII space (e.g. from multi-phone mappings)
        if c == ' ':
            i += 1
            continue

        # Greedy longest match
        matched = False
        for ipa_seq, arpa in MAPPINGS:
            slen = len(ipa_seq)
            if s[i:i + slen] == ipa_seq:
                if arpa:  # non-empty mapping
                    for phone in arpa.split():
                        if phone in VOWELS:
                            stress = pending_stress if pending_stress is not None else 0
                            tokens.append(phone + str(stress))
                            pending_stress = None  # consume marker
                        else:
                            tokens.append(phone)
                i += slen
                matched = True
                break

        if not matched:
            # Unknown character – skip silently
            i += 1

    # If no stress markers present, assign stress 1 to the first vowel
    if not has_stress:
        for j, t in enumerate(tokens):
            if t[:-1] in VOWELS:
                tokens[j] = t[:-1] + '1'
                break

    return tokens


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

seen: dict[str, list[str]] = {}   # word → best Arpabet (first clean result)
failures: list[str] = []
seen_failures: set[str] = set()

with open(TSV_IN) as f:
    for line in f:
        parts = line.rstrip('\n').split('\t')
        if len(parts) != 2:
            continue
        word, ipa = parts
        phones = ipa_to_arpabet(ipa)
        if not phones:
            key = f"{word}\t{ipa}"
            if key not in seen_failures:
                failures.append(key)
                seen_failures.add(key)
            continue
        # Keep first result per word (Wiktionary lists GA before RP usually)
        if word not in seen:
            seen[word] = phones

with open(TSV_OUT, 'w') as f:
    for word, phones in sorted(seen.items()):
        f.write(f"{word}\t{' '.join(phones)}\n")

with open(FAIL_OUT, 'w') as f:
    for line in failures:
        f.write(line + '\n')

total = len(seen) + len(failures)
print(f"Input entries:    {total:,}")
print(f"Converted:        {len(seen):,}  ({100*len(seen)/total:.1f}%)")
print(f"Failed (no phones): {len(failures):,}")
print(f"Written to {TSV_OUT}")
