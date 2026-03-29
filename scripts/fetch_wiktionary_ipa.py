#!/usr/bin/env python3
"""
Fetch IPA pronunciations from the Wiktionary MediaWiki API, convert to
Arpabet, and write to data/wiktionary_arpabet.tsv.

Usage:
    .venv/bin/python3 scripts/fetch_wiktionary_ipa.py WORD1 WORD2 ...
    .venv/bin/python3 scripts/fetch_wiktionary_ipa.py --all-g2p   # all G2P-only eval words
    .venv/bin/python3 scripts/fetch_wiktionary_ipa.py --dry-run WORD1
"""
import argparse, json, os, re, sys, time, urllib.parse, urllib.request

SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
REPO_DIR    = os.path.dirname(SCRIPT_DIR)
OUT_TSV     = os.path.join(REPO_DIR, "data", "wiktionary_arpabet.tsv")
AUDIO_INDEX = os.path.join(REPO_DIR, "eval", "audio_index.tsv")
G2P_TSV     = os.path.join(REPO_DIR, "data", "g2p_arpabet.tsv")
PRON_SOURCES = [
    OUT_TSV,
    os.path.join(REPO_DIR, "data", "danielswolf_arpabet.tsv"),
    os.path.join(REPO_DIR, "data", "oald_arpabet.tsv"),
    os.path.join(REPO_DIR, "data", "mw_arpabet.tsv"),
    os.path.join(REPO_DIR, "data", "cmudict", "cmudict.dict"),
    os.path.join(REPO_DIR, "data", "espeak_arpabet.tsv"),
]

MW_API = "https://en.wiktionary.org/w/api.php"

# ---------------------------------------------------------------------------
# IPA → Arpabet  (inlined from ipa_to_arpabet.py)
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
# Wiktionary API
# ---------------------------------------------------------------------------

def _fetch_wikitext(word: str) -> str | None:
    params = urllib.parse.urlencode({
        'action': 'query', 'titles': word.lower(),   # Wiktionary entries are lowercase
        'prop': 'revisions', 'rvprop': 'content',
        'rvslots': 'main', 'format': 'json', 'formatversion': '2',
    })
    try:
        req = urllib.request.Request(
            f"{MW_API}?{params}",
            headers={'User-Agent': 'shibbo-pron-fetcher/1.0'},
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read())
        pages = data.get('query', {}).get('pages', [])
        if not pages or pages[0].get('missing'):
            return None
        return (pages[0].get('revisions') or [{}])[0] \
                .get('slots', {}).get('main', {}).get('content', '')
    except Exception as e:
        print(f"  fetch error for {word}: {e}", file=sys.stderr)
        return None


_IPA_TMPL    = re.compile(r'\{\{IPA\|(\w+)\|([^}]+)\}\}', re.IGNORECASE)
_SECTION_HDR = re.compile(r'\n==\s*([^=\n][^\n]*?)\s*==')


def _isolate_section(wikitext: str, lang_header: str) -> str | None:
    """Return the chunk of wikitext for the named language section, or None."""
    pat = re.compile(r'==\s*' + re.escape(lang_header) + r'\s*==')
    m = pat.search(wikitext)
    if not m:
        return None
    chunk = wikitext[m.start():]
    nxt = re.search(r'\n==\s*[^=\n]', chunk[3:])
    if nxt:
        chunk = chunk[:nxt.start() + 3]
    return chunk


def _ipa_from_chunk(chunk: str, lang_code: str) -> list[str]:
    """Extract IPA strings from a wikitext chunk for the given language code."""
    buckets: list[tuple[bool, list[str]]] = []
    for m in _IPA_TMPL.finditer(chunk):
        if m.group(1).lower() != lang_code.lower():
            continue
        args = m.group(2).split('|')
        is_american = any(
            re.match(r'a\s*=\s*(GA|US|GenAm)', a, re.IGNORECASE)
            for a in args
        )
        ipas = [a.strip() for a in args if a.strip().startswith(('/', '['))]
        if ipas:
            buckets.append((is_american, ipas))
    if not buckets:
        return []
    for is_american, ipas in buckets:
        if is_american:
            return ipas
    return buckets[0][1]


# Language sections to try (in order) when English IPA is absent.
# Maps Wiktionary section header → IPA language code.
_FALLBACK_LANGS = [
    ('Spanish',    'es'),
    ('French',     'fr'),
    ('Latin',      'la'),
    ('Hebrew',     'he'),
    ('Yiddish',    'yi'),
    ('Portuguese', 'pt'),
    ('Italian',    'it'),
    ('German',     'de'),
    ('Dutch',      'nl'),
    ('Afrikaans',  'af'),
    ('Indonesian', 'id'),
    ('Arabic',     'ar'),
]


def _extract_ipa(wikitext: str) -> list[str]:
    """Return IPA strings, preferring English GA then other language fallbacks."""
    en_chunk = _isolate_section(wikitext, 'English') or wikitext
    ipas = _ipa_from_chunk(en_chunk, 'en')
    if ipas:
        return ipas
    # Fall back to other language sections
    for header, code in _FALLBACK_LANGS:
        chunk = _isolate_section(wikitext, header)
        if chunk:
            ipas = _ipa_from_chunk(chunk, code)
            if ipas:
                return ipas
    return []


def lookup_wiktionary(word: str) -> list[str] | None:
    """Return Arpabet phones for word from Wiktionary, or None if not found."""
    text = _fetch_wikitext(word)
    if not text:
        return None
    ipas = _extract_ipa(text)
    if not ipas:
        return None
    phones = _ipa_to_arpabet(ipas[0])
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
            f.write(f"{word}\t{' '.join(entries[word])}\n")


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
                        help='Process all G2P-only eval words')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--delay', type=float, default=0.15)
    args = parser.parse_args()

    words: list[str] = [w.upper() for w in args.words]
    if args.all_g2p:
        words = _g2p_only_eval_words()
        print(f"G2P-only eval words: {len(words)}", flush=True)

    if not words:
        parser.print_help()
        sys.exit(0)

    existing = _load_tsv(OUT_TSV)
    added = 0

    for word in words:
        if word in existing:
            print(f"  {word}: already in wiktionary_arpabet.tsv, skipping")
            continue

        phones = lookup_wiktionary(word)
        time.sleep(args.delay)

        if phones is None:
            print(f"  {word}: not found")
            continue

        print(f"  {word}: {' '.join(p.upper() for p in phones)}")
        existing[word] = [p.lower() for p in phones]
        added += 1

        if not args.dry_run and added % 50 == 0:
            _save_tsv(OUT_TSV, existing)
            print(f"  [checkpoint: {added} added so far]")

    if not args.dry_run:
        _save_tsv(OUT_TSV, existing)
        print(f"\nWrote {len(existing)} entries ({added} new) to {OUT_TSV}")
    else:
        print(f"\n(dry-run — {added} entries would be added)")


if __name__ == '__main__':
    main()
