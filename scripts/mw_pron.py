#!/usr/bin/env python3
"""
Fetch pronunciations from the Merriam-Webster Collegiate API and convert
to Arpabet, appending results to data/mw_arpabet.tsv.

Setup:
  export MW_API_KEY=<your-key>          # never hard-code

Usage:
  .venv/bin/python3 scripts/mw_pron.py ARENITE TSUBA ZOEAE
  .venv/bin/python3 scripts/mw_pron.py --file data/oov.txt
  .venv/bin/python3 scripts/mw_pron.py ARENITE --dry-run    # print, don't save
"""
import argparse
import json
import os
import re
import sys
import time
import urllib.request

SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
REPO_DIR     = os.path.dirname(SCRIPT_DIR)
OUT_TSV      = os.path.join(REPO_DIR, "data", "mw_arpabet.tsv")
MW_API_BASE  = "https://www.dictionaryapi.com/api/v3/references/collegiate/json"

# ─────────────────────────────────────────────────────────────
# M-W notation → Arpabet
#
# M-W uses their own Unicode symbols; we match longest patterns first.
# Reference: https://www.merriam-webster.com/help/pronunciation-key
# ─────────────────────────────────────────────────────────────

# (regex_pattern, arpabet_string_or_empty)
# Processed left-to-right, first match wins — keep multi-char BEFORE single-char.
_RULES: list[tuple[str, str]] = [
    # Voiced th  (t + combining double macron below U+035F + h)
    (r"t\u035fh",   "DH"),
    # Diphthongs / digraphs
    (r"au\u0307",   "AW"),   # au̇  (out)
    (r"\u022fi",    "OY"),   # ȯi  (coin variant)
    (r"oi",         "OY"),   # oi  (coin)
    (r"y\u00fc",    "Y UW"), # yü  (cute)
    (r"sh",         "SH"),
    (r"ch",         "CH"),
    (r"zh",         "ZH"),
    (r"hw",         "W"),    # wh-words (most American accents merge w/wh)
    (r"th",         "TH"),   # voiceless th (default)
    # ŋ
    (r"\u014b",     "NG"),
    # r-colored schwa must come before plain schwa
    (r"\u0259r",    "ER"),   # ər
    # Vowels (diacritical → long/checked)
    (r"\u0259",     "AH"),   # ə  schwa
    (r"\u0101",     "EY"),   # ā  (day)
    (r"\u00e4",     "AA"),   # ä  (bother/father)
    (r"\u0113",     "IY"),   # ē  (easy)
    (r"\u012b",     "AY"),   # ī  (ice)
    (r"\u014d",     "OW"),   # ō  (go)
    (r"\u022f",     "AO"),   # ȯ  (law)
    (r"\u00fc",     "UW"),   # ü  (rule)
    (r"u\u0307",    "UH"),   # u̇  (put)
    # Plain ASCII vowels
    (r"a",          "AE"),   # a  (cat)
    (r"e",          "EH"),   # e  (bet)
    (r"i",          "IH"),   # i  (tip)
    (r"o",          "AO"),   # o  (hot — closest Arpabet match)
    (r"u",          "AH"),   # u  (unstressed, treat as schwa)
    # Consonants
    (r"b",  "B"),  (r"d",  "D"),  (r"f",  "F"),  (r"g",  "G"),
    (r"h",  "HH"), (r"j",  "JH"), (r"k",  "K"),  (r"l",  "L"),
    (r"m",  "M"),  (r"n",  "N"),  (r"p",  "P"),  (r"r",  "R"),
    (r"s",  "S"),  (r"t",  "T"),  (r"v",  "V"),  (r"w",  "W"),
    (r"y",  "Y"),  (r"z",  "Z"),
    # Discard: stress markers, syllable hyphens, spaces, parens, digits
    (r"[\u02c8\u02cc\-\s()\d']", ""),
]

# Pre-compile for speed
_COMPILED = [(re.compile(p), a) for p, a in _RULES]


def mw_to_arpabet(mw: str) -> list[str]:
    """
    Convert one M-W `mw` pronunciation string to a list of lowercase
    Arpabet phonemes (no stress digits — matches our .voca format).

    Example:
      mw_to_arpabet("ˈar-ə-ˌnīt")  →  ['ae', 'r', 'ah', 'n', 'ay', 't']
    """
    phones: list[str] = []
    i = 0
    while i < len(mw):
        matched = False
        for pat, arpa in _COMPILED:
            m = pat.match(mw, i)
            if m:
                if arpa:
                    phones.extend(arpa.lower().split())
                i = m.end()
                matched = True
                break
        if not matched:
            i += 1  # skip unknown character silently
    return phones


# ─────────────────────────────────────────────────────────────
# M-W API
# ─────────────────────────────────────────────────────────────

def fetch_mw(word: str, api_key: str) -> list[dict]:
    """Return the raw JSON array from the M-W Collegiate API."""
    url = f"{MW_API_BASE}/{word.lower()}?key={api_key}"
    with urllib.request.urlopen(url, timeout=10) as resp:
        return json.loads(resp.read())


def _expand_abbreviated(mw: str, first_mw: str) -> str:
    """
    M-W sometimes abbreviates a variant pronunciation ending with '-',
    e.g. 'ə-ˈrē-' means 'ə-ˈrē-' + rest of 'ˈar-ə-ˌnīt' after last '-'.
    Expand by appending the tail of the first pronunciation.
    """
    if not mw.endswith("-"):
        return mw
    # Find the tail of first_mw that starts at the same syllable count
    # Simple heuristic: append everything after the last '-' of the prefix
    prefix_syllables = mw.rstrip("-").count("-")
    parts = first_mw.split("-")
    tail = "-".join(parts[prefix_syllables + 1:]) if prefix_syllables < len(parts) else ""
    return mw.rstrip("-") + ("-" + tail if tail else "")


_SIBILANTS  = {'s', 'z', 'sh', 'zh', 'ch', 'jh'}
_VOICELESS  = {'p', 't', 'k', 'f', 'th', 's', 'sh', 'ch'}

def _plural_suffix(phones: list[str]) -> list[str]:
    """Return phonemes to append for a regular -S/-ES plural."""
    last = phones[-1] if phones else ''
    if last in _SIBILANTS:
        return ['ih', 'z']
    elif last in _VOICELESS:
        return ['s']
    else:
        return ['z']

def _ed_suffix(phones: list[str]) -> list[str]:
    """Return phonemes to append for a regular -ED past tense."""
    last = phones[-1] if phones else ''
    if last in ('t', 'd'):
        return ['ih', 'd']
    elif last in _VOICELESS:
        return ['t']
    else:
        return ['d']

def _derive_inflection(word: str, hw: str, phones: list[str]) -> list[str] | None:
    """
    If `word` is a regular inflection of `hw`, return the derived phones.
    Returns None if no known inflection pattern matches.
    """
    wu, hu = word.upper(), hw.upper()
    if wu == hu + 'S':
        return phones + _plural_suffix(phones)
    if wu == hu + 'ES':
        return phones + _plural_suffix(phones)
    if wu == hu[:-1] + 'IES' and hu.endswith('Y'):   # fly → flies
        return phones + _plural_suffix(phones)
    if wu == hu + 'ED':
        return phones + _ed_suffix(phones)
    if wu == hu[:-1] + 'ED' and hu.endswith('E'):     # faze → fazed
        return phones + _ed_suffix(phones)
    if wu == hu + 'ING':
        return phones + ['ih', 'ng']
    if wu == hu[:-1] + 'ING' and hu.endswith('E'):    # faze → fazing
        return phones + ['ih', 'ng']
    if wu == hu + 'ER':
        return phones + ['er']
    if wu == hu + 'EST':
        return phones + ['ah', 's', 't']
    if wu == hu + 'LY':
        return phones + ['l', 'iy']
    if wu == hu + 'NESS':
        return phones + ['n', 'ah', 's']
    return None


def lookup(word: str, api_key: str) -> list[tuple[str, list[str]]]:
    """
    Fetch M-W entry for `word`.
    Returns list of (mw_notation, arpabet_phones) for each pronunciation variant.
    Falls back to inflection derivation when MW returns only the base form.
    Returns [] if no entry or pronunciation can be determined.
    """
    data = fetch_mw(word, api_key)
    results: list[tuple[str, list[str]]] = []

    first_mw = None
    base_hw = None
    base_phones = None

    for entry in data:
        if not isinstance(entry, dict):
            continue
        hwi = entry.get("hwi", {})
        hw = hwi.get("hw", "").replace("*", "").upper()
        prs = hwi.get("prs", [])

        # Collect base form pronunciation for potential inflection derivation
        if prs:
            mw_first = prs[0].get("mw", "")
            if mw_first and base_phones is None:
                base_hw = hw
                base_phones = mw_to_arpabet(mw_first)

        # Check inflections (ins) — covers irregular plurals, verb forms, etc.
        # e.g. KNIFE → ins contains "knives" with prs=['ˈnīvz']
        for inf in entry.get("ins", []):
            inf_word = inf.get("if", "").replace("*", "").upper()
            if inf_word != word.upper():
                continue
            for pr in inf.get("prs", []):
                mw_raw = pr.get("mw", "")
                if not mw_raw:
                    continue
                phones = mw_to_arpabet(mw_raw)
                if phones:
                    results.append((mw_raw, phones))

        # Check undefined run-ons (uros) — derived words with their own entries
        for uro in entry.get("uros", []):
            uro_word = uro.get("ure", "").replace("*", "").upper()
            if uro_word != word.upper():
                continue
            for pr in uro.get("prs", []):
                mw_raw = pr.get("mw", "")
                if not mw_raw:
                    continue
                phones = mw_to_arpabet(mw_raw)
                if phones:
                    results.append((mw_raw, phones))

        if hw != word.upper():
            continue  # not an exact headword match

        for pr in prs:
            mw_raw = pr.get("mw", "")
            if not mw_raw:
                continue
            if first_mw is None:
                first_mw = mw_raw
                expanded = mw_raw
            else:
                expanded = _expand_abbreviated(mw_raw, first_mw)
            phones = mw_to_arpabet(expanded)
            if phones:
                results.append((mw_raw, phones))

    # No exact headword or inflection match — try deriving from the base form
    if not results and base_hw and base_phones:
        derived = _derive_inflection(word, base_hw, base_phones)
        if derived:
            results.append((f"*derived({base_hw})", derived))

    return results


# ─────────────────────────────────────────────────────────────
# TSV I/O
# ─────────────────────────────────────────────────────────────

def load_existing(path: str) -> dict[str, list[str]]:
    existing: dict[str, list[str]] = {}
    if not os.path.exists(path):
        return existing
    with open(path) as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) == 2:
                existing[parts[0].upper()] = parts[1].split()
    return existing


def save_tsv(path: str, entries: dict[str, list[str]]) -> None:
    with open(path, "w") as f:
        for word in sorted(entries):
            f.write(f"{word}\t{' '.join(entries[word])}\n")


# ─────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fetch M-W pronunciations and convert to Arpabet")
    parser.add_argument("words", nargs="*", metavar="WORD")
    parser.add_argument("--file", metavar="PATH",
                        help="File of words (one per line) to look up")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print results without writing to TSV")
    parser.add_argument("--delay", type=float, default=0.15,
                        help="Seconds between API requests (default: 0.15)")
    parser.add_argument("--out", default=OUT_TSV,
                        help=f"Output TSV (default: {OUT_TSV})")
    args = parser.parse_args()

    api_key = os.environ.get("MW_API_KEY", "").strip()
    if not api_key:
        print("ERROR: set MW_API_KEY environment variable", file=sys.stderr)
        sys.exit(1)

    words: list[str] = [w.upper() for w in args.words]
    if args.file:
        with open(args.file) as f:
            words += [ln.strip().upper() for ln in f if ln.strip()]
    if not words:
        parser.print_help()
        sys.exit(0)

    existing = load_existing(args.out)
    # Skip words already in the TSV
    words = [w for w in words if w not in existing]
    added = 0

    for i, word in enumerate(words):
        try:
            variants = lookup(word, api_key)
        except Exception as exc:
            print(f"  {word}: ERROR — {exc}", file=sys.stderr)
            time.sleep(args.delay)
            continue

        if not variants:
            print(f"  {word}: no entry found")
            continue

        mw_str, phones = variants[0]  # use primary pronunciation
        print(f"  {word}  {mw_str}  →  {' '.join(p.upper() for p in phones)}")
        if len(variants) > 1:
            for mw_v, ph_v in variants[1:]:
                print(f"         {mw_v}  →  {' '.join(p.upper() for p in ph_v)}  (variant, ignored)")

        if word not in existing or existing[word] != phones:
            existing[word] = phones
            added += 1

        time.sleep(args.delay)
        # Checkpoint every 100 words so we don't lose progress
        if not args.dry_run and added > 0 and added % 100 == 0:
            save_tsv(args.out, existing)

    if not args.dry_run:
        save_tsv(args.out, existing)
        print(f"\nWrote {len(existing)} entries to {args.out}  ({added} new/updated)")
    else:
        print(f"\n(dry-run — {added} entries would be added/updated)")


if __name__ == "__main__":
    main()
