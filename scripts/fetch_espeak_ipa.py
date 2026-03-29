#!/usr/bin/env python3
"""
Generate Arpabet pronunciations for eval words missing from all other sources,
using eSpeak-ng (via phonemizer) as a TTS-derived fallback.

Output: data/espeak_arpabet.tsv  (WORD<TAB>phone1 phone2 ...)

Usage:
    .venv/bin/python3 scripts/fetch_espeak_ipa.py
    .venv/bin/python3 scripts/fetch_espeak_ipa.py --words CEPE CHOUX VIVRES
    .venv/bin/python3 scripts/fetch_espeak_ipa.py --all-g2p   # default
"""
import argparse, os, re, sys

SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
REPO_DIR    = os.path.dirname(SCRIPT_DIR)
OUT_TSV     = os.path.join(REPO_DIR, 'data', 'espeak_arpabet.tsv')
AUDIO_INDEX = os.path.join(REPO_DIR, 'eval', 'audio_index.tsv')
G2P_TSV     = os.path.join(REPO_DIR, 'data', 'g2p_arpabet.tsv')
PRON_SOURCES = [
    os.path.join(REPO_DIR, 'data', 'wiktionary_arpabet.tsv'),
    os.path.join(REPO_DIR, 'data', 'danielswolf_arpabet.tsv'),
    os.path.join(REPO_DIR, 'data', 'oald_arpabet.tsv'),
    os.path.join(REPO_DIR, 'data', 'mw_arpabet.tsv'),
    os.path.join(REPO_DIR, 'data', 'cmudict', 'cmudict.dict'),
]

# ---------------------------------------------------------------------------
# IPA → Arpabet  (shared with fetch_wiktionary_ipa.py)
# ---------------------------------------------------------------------------

VOWELS = {'IY','IH','EY','EH','AE','AA','AO','OW','UH','UW','AH','ER','AY','AW','OY'}

MAPPINGS = [
    ('t͡ʃ','CH'), ('d͡ʒ','JH'), ('t͡s','T S'), ('d͡z','D Z'),
    ('tʃ','CH'),  ('dʒ','JH'),  ('ts','T S'),  ('dz','D Z'),
    ('eɪ','EY'),  ('ɛɪ','EY'),
    ('oʊ','OW'),  ('əʊ','OW'),
    ('aɪ','AY'),  ('ʌɪ','AY'), ('ɑɪ','AY'),
    ('aʊ','AW'),  ('æʊ','AW'),
    ('ɔɪ','OY'),
    ('ɪə','IH AH'), ('eə','EH AH'), ('ʊə','UH AH'),
    ('iː','IY'),  ('ɪː','IY'),
    ('uː','UW'),  ('ʉː','UW'),
    ('ɑː','AA'),  ('aː','AA'),
    ('ɔː','AO'),
    ('ɛː','EH'),  ('eː','EY'),
    ('æː','AE'),  ('øː','EH'),  ('ɜː','ER'),
    ('ɝ','ER'),   ('ɚ','ER'),   ('ɜ','ER'),
    ('i','IY'),   ('ɪ','IH'),   ('e','EY'),   ('ɛ','EH'),
    ('æ','AE'),   ('ɑ','AA'),   ('ɒ','AA'),   ('ɔ','AO'),
    ('ɐ','AH'),   ('ʌ','AH'),   ('ə','AH'),   ('ɘ','AH'),
    ('ʊ','UH'),   ('u','UW'),   ('ʉ','UW'),   ('o','OW'),
    ('ɨ','IH'),   ('ɵ','AH'),   ('ø','EH'),   ('œ','EH'),   ('ʏ','IH'),
    ('a','AE'),   ('ä','AE'),
    ('p','P'),  ('b','B'),  ('t','T'),  ('d','D'),
    ('k','K'),  ('ɡ','G'),  ('g','G'),
    ('f','F'),  ('v','V'),
    ('θ','TH'), ('ð','DH'),
    ('s','S'),  ('z','Z'),
    ('ʃ','SH'), ('ʒ','ZH'),
    ('h','HH'), ('ɦ','HH'),
    ('m','M'),  ('n','N'),  ('ŋ','NG'),
    ('l','L'),  ('ɫ','L'),
    ('ɹ','R'),  ('r','R'),  ('ɾ','T'),
    ('ɽ','R'),  ('ɖ','D'),  ('ʈ','T'),
    ('w','W'),  ('ʍ','W'),
    ('j','Y'),
    ('x','K'),  ('ç','HH'),  ('ʋ','V'),  ('ʔ',''),
]
MAPPINGS.sort(key=lambda x: -len(x[0]))

SKIP = set('.ː\u032F\u0329\u0303\u02B0\u0325\u032A\u031A\u031D\u031E\u031F'
           '\u0320\u0308\u02B3\u02B7\u02E7\u0361')


def _ipa_to_arpabet(ipa_raw: str) -> list[str]:
    s = ipa_raw.strip()
    s = re.sub(r'^[/\[]|[/\]]$', '', s)
    s = re.sub(r'\([^)]*\)', '', s)
    tokens: list[str] = []
    pending_stress: int | None = None
    has_stress = 'ˈ' in s or 'ˌ' in s
    i = 0
    while i < len(s):
        c = s[i]
        if c == 'ˈ':
            pending_stress = 1; i += 1; continue
        if c == 'ˌ':
            pending_stress = 2; i += 1; continue
        if c in SKIP or c == ' ':
            i += 1; continue
        matched = False
        for ipa_seq, arpa in MAPPINGS:
            if s[i:i+len(ipa_seq)] == ipa_seq:
                if arpa:
                    for phone in arpa.split():
                        if phone in VOWELS:
                            stress = pending_stress if pending_stress is not None else 0
                            tokens.append(phone + str(stress))
                            pending_stress = None
                        else:
                            tokens.append(phone)
                i += len(ipa_seq); matched = True; break
        if not matched:
            i += 1
    if not has_stress:
        for j, t in enumerate(tokens):
            if t[:-1] in VOWELS:
                tokens[j] = t[:-1] + '1'; break
    return tokens


# ---------------------------------------------------------------------------
# eSpeak-ng via phonemizer
# ---------------------------------------------------------------------------

def _espeak_ipa(word: str) -> str:
    """Return IPA string from eSpeak-ng for a single word (en-us accent)."""
    from phonemizer import phonemize
    result = phonemize(
        word.lower(),
        backend='espeak',
        language='en-us',
        with_stress=True,
        language_switch='remove-flags',
        njobs=1,
    )
    return result.strip()


# ---------------------------------------------------------------------------
# G2P-only word detection
# ---------------------------------------------------------------------------

def _g2p_only_eval_words() -> list[str]:
    covered: set[str] = set()
    for path in PRON_SOURCES:
        if not os.path.exists(path):
            continue
        is_cmu = 'cmudict' in path
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith(';'):
                    continue
                parts = line.split()
                if len(parts) < 2:
                    continue
                word = parts[0].upper()
                if is_cmu and word.endswith(')') and '(' in word:
                    word = word[:word.index('(')]
                covered.add(word)

    audio_words: set[str] = set()
    with open(AUDIO_INDEX) as f:
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) >= 2:
                audio_words.add(parts[0].upper())

    g2p_words: set[str] = set()
    with open(G2P_TSV) as f:
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) >= 2:
                g2p_words.add(parts[0].upper())

    return sorted(audio_words & g2p_words - covered)


# ---------------------------------------------------------------------------
# TSV helpers
# ---------------------------------------------------------------------------

def _load_tsv(path: str) -> dict[str, list[str]]:
    entries: dict[str, list[str]] = {}
    if not os.path.exists(path):
        return entries
    with open(path) as f:
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) == 2:
                entries[parts[0].upper()] = parts[1].split()
    return entries


def _save_tsv(path: str, entries: dict[str, list[str]]) -> None:
    with open(path, 'w') as f:
        for word in sorted(entries):
            f.write(f'{word}\t{" ".join(entries[word])}\n')


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--words', nargs='*', metavar='WORD')
    parser.add_argument('--all-g2p', action='store_true', default=True,
                        help='Process all G2P-only eval words (default)')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()

    if args.words:
        words = [w.upper() for w in args.words]
    else:
        words = _g2p_only_eval_words()
        print(f'G2P-only eval words needing eSpeak: {len(words)}', flush=True)

    existing = _load_tsv(OUT_TSV)
    added = 0

    for word in words:
        if word in existing:
            print(f'  {word}: already in espeak_arpabet.tsv, skipping')
            continue

        try:
            ipa = _espeak_ipa(word)
        except Exception as e:
            print(f'  {word}: ERROR — {e}', file=sys.stderr)
            continue

        phones = _ipa_to_arpabet(ipa)
        if not phones:
            print(f'  {word}: empty phones from IPA {ipa!r}')
            continue

        phones_lc = [p.lower() for p in phones]
        print(f'  {word:20} {ipa!r:30} → {" ".join(p.upper() for p in phones_lc)}')
        existing[word] = phones_lc
        added += 1

        if not args.dry_run and added % 50 == 0:
            _save_tsv(OUT_TSV, existing)
            print(f'  [checkpoint: {added} added so far]')

    if not args.dry_run:
        _save_tsv(OUT_TSV, existing)
        print(f'\nWrote {len(existing)} entries ({added} new) to {OUT_TSV}')
    else:
        print(f'\n(dry-run — {added} entries would be added)')


if __name__ == '__main__':
    main()
