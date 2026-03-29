#!/usr/bin/env python3
"""
Scrape IPA pronunciations from Cambridge Dictionary for eval words.
Useful for loanwords and rare words that Wiktionary lacks.

Cambridge uses span.ipa.dipa (selector) for IPA text, preferring US ("dUS")
pronunciation over UK when available.

Usage:
    .venv/bin/python3 scripts/fetch_cambridge_ipa.py WORD1 WORD2 ...
    .venv/bin/python3 scripts/fetch_cambridge_ipa.py --all-g2p
    .venv/bin/python3 scripts/fetch_cambridge_ipa.py --dry-run CEPE CHOUX

Output: data/cambridge_arpabet.tsv
"""
import argparse, os, re, sys, time, urllib.parse, urllib.request

SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
REPO_DIR    = os.path.dirname(SCRIPT_DIR)
OUT_TSV     = os.path.join(REPO_DIR, 'data', 'cambridge_arpabet.tsv')
AUDIO_INDEX = os.path.join(REPO_DIR, 'eval', 'audio_index.tsv')
G2P_TSV     = os.path.join(REPO_DIR, 'data', 'g2p_arpabet.tsv')
PRON_SOURCES = [
    os.path.join(REPO_DIR, 'data', 'wiktionary_arpabet.tsv'),
    os.path.join(REPO_DIR, 'data', 'danielswolf_arpabet.tsv'),
    os.path.join(REPO_DIR, 'data', 'oald_arpabet.tsv'),
    os.path.join(REPO_DIR, 'data', 'mw_arpabet.tsv'),
    os.path.join(REPO_DIR, 'data', 'cmudict', 'cmudict.dict'),
    os.path.join(REPO_DIR, 'data', 'espeak_arpabet.tsv'),
]

CAMBRIDGE_BASE = 'https://dictionary.cambridge.org/dictionary/english/'

# ---------------------------------------------------------------------------
# IPA → Arpabet  (shared with other fetch scripts)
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
# Cambridge scraper
# ---------------------------------------------------------------------------

# IPA blocks: Cambridge wraps each word's pron block in a div that contains
# optional region marker + span.ipa.dipa
_IPA_BLOCK  = re.compile(
    r'<div[^>]*class="[^"]*hdib[^"]*"[^>]*>(.*?)</div>',
    re.DOTALL,
)
_REGION     = re.compile(r'class="[^"]*dreg[^"]*"[^>]*>\s*(US|UK)\s*<')
_IPA_SPAN   = re.compile(r'<span[^>]*class="[^"]*ipa[^"]*"[^>]*>(.*?)</span>')
_STRIP_TAGS = re.compile(r'<[^>]+>')


def _fetch_cambridge(word: str) -> str | None:
    """Return HTML only when Cambridge has an actual entry for word."""
    url = CAMBRIDGE_BASE + urllib.parse.quote(word.lower())
    try:
        req = urllib.request.Request(
            url,
            headers={
                'User-Agent': (
                    'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) '
                    'AppleWebKit/537.36 (KHTML, like Gecko) '
                    'Chrome/120.0.0.0 Safari/537.36'
                ),
                'Accept-Language': 'en-US,en;q=0.9',
            },
        )
        with urllib.request.urlopen(req, timeout=15) as resp:
            final_url = str(resp.url)
            html = resp.read().decode('utf-8', errors='replace')
        # Cambridge redirects to root when word is not found
        if not final_url.rstrip('/').endswith(urllib.parse.quote(word.lower())):
            return None
        return html
    except Exception as e:
        print(f'  fetch error for {word}: {e}', file=sys.stderr)
        return None


def _extract_ipa(html: str) -> str | None:
    """Return US IPA string from Cambridge HTML, falling back to UK, or None."""
    # Try to find US-tagged IPA first
    for block in _IPA_BLOCK.finditer(html):
        content = block.group(1)
        region_m = _REGION.search(content)
        region = region_m.group(1) if region_m else None
        ipa_m = _IPA_SPAN.search(content)
        if ipa_m and region == 'US':
            raw = _STRIP_TAGS.sub('', ipa_m.group(1))
            return raw.strip()

    # Fallback: first IPA found anywhere
    for block in _IPA_BLOCK.finditer(html):
        content = block.group(1)
        ipa_m = _IPA_SPAN.search(content)
        if ipa_m:
            raw = _STRIP_TAGS.sub('', ipa_m.group(1))
            return raw.strip()

    # Last resort: any span.ipa in the page
    m = _IPA_SPAN.search(html)
    if m:
        raw = _STRIP_TAGS.sub('', m.group(1))
        return raw.strip()

    return None


def lookup_cambridge(word: str) -> list[str] | None:
    html = _fetch_cambridge(word)
    if not html:
        return None
    ipa = _extract_ipa(html)
    if not ipa:
        return None
    phones = _ipa_to_arpabet(ipa)
    return phones if phones else None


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
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('words', nargs='*', metavar='WORD')
    parser.add_argument('--all-g2p', action='store_true',
                        help='Process all G2P-only eval words remaining after espeak')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--delay', type=float, default=1.0)
    args = parser.parse_args()

    words: list[str] = [w.upper() for w in args.words]
    if args.all_g2p or not words:
        words = _g2p_only_eval_words()
        print(f'G2P-only eval words: {len(words)}', flush=True)

    if not words:
        parser.print_help()
        sys.exit(0)

    existing = _load_tsv(OUT_TSV)
    added = 0

    for word in words:
        if word in existing:
            print(f'  {word}: already in cambridge_arpabet.tsv, skipping')
            continue

        phones = lookup_cambridge(word)
        time.sleep(args.delay)

        if phones is None:
            print(f'  {word}: not found')
            continue

        phones_lc = [p.lower() for p in phones]
        print(f'  {word:20} → {" ".join(p.upper() for p in phones_lc)}')
        existing[word] = phones_lc
        added += 1

        if not args.dry_run and added % 20 == 0:
            _save_tsv(OUT_TSV, existing)
            print(f'  [checkpoint: {added} added so far]')

    if not args.dry_run:
        _save_tsv(OUT_TSV, existing)
        print(f'\nWrote {len(existing)} entries ({added} new) to {OUT_TSV}')
    else:
        print(f'\n(dry-run — {added} entries would be added)')


if __name__ == '__main__':
    main()
