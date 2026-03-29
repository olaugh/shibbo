#!/usr/bin/env python3
"""
Download crowd-sourced audio recordings from Forvo for eval words.

Forvo free tier: 500 requests/day.
API key: set FORVO_API_KEY env variable or pass --api-key.

Usage:
    FORVO_API_KEY=your_key .venv/bin/python3 scripts/download_forvo.py
    .venv/bin/python3 scripts/download_forvo.py --api-key YOUR_KEY
    .venv/bin/python3 scripts/download_forvo.py --api-key YOUR_KEY --words CEPE CHOUX
    .venv/bin/python3 scripts/download_forvo.py --api-key YOUR_KEY --max 50

Output: eval/audio/{WORD}_forvo.mp3  (added to eval/audio_index.tsv)
"""
import argparse, json, os, sys, time, urllib.parse, urllib.request

SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
REPO_DIR    = os.path.dirname(SCRIPT_DIR)
AUDIO_DIR   = os.path.join(REPO_DIR, 'eval', 'audio')
AUDIO_INDEX = os.path.join(REPO_DIR, 'eval', 'audio_index.tsv')
G2P_TSV     = os.path.join(REPO_DIR, 'data', 'g2p_arpabet.tsv')
FORVO_API   = 'https://apifree.forvo.com'


# ---------------------------------------------------------------------------
# Audio index helpers
# ---------------------------------------------------------------------------

def _load_audio_index() -> dict[str, str]:
    index: dict[str, str] = {}
    if not os.path.exists(AUDIO_INDEX):
        return index
    with open(AUDIO_INDEX) as f:
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) >= 2:
                index[parts[0]] = parts[1]
    return index


def _save_audio_index(index: dict[str, str]) -> None:
    with open(AUDIO_INDEX, 'w') as f:
        for word in sorted(index):
            f.write(f'{word}\t{index[word]}\n')


# ---------------------------------------------------------------------------
# Forvo API
# ---------------------------------------------------------------------------

def _forvo_pronunciations(word: str, api_key: str) -> list[dict]:
    """Return list of pronunciation objects from Forvo API."""
    url = (f'{FORVO_API}/key/{api_key}/format/json'
           f'/action/word-pronunciations'
           f'/word/{urllib.parse.quote(word.lower())}'
           f'/language/en')
    try:
        req = urllib.request.Request(url, headers={'User-Agent': 'shibbo-forvo/1.0'})
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read())
        return data.get('items', [])
    except Exception as e:
        print(f'  Forvo error for {word}: {e}', file=sys.stderr)
        return []


def _best_pronunciation(items: list[dict]) -> dict | None:
    """Pick the highest-rated US/English pronunciation."""
    if not items:
        return None
    # Prefer US English, then most votes
    us = [i for i in items if i.get('country') in ('United States', 'us')]
    pool = us if us else items
    return max(pool, key=lambda i: i.get('num_votes', 0), default=pool[0])


def _download_mp3(url: str, dest: str) -> bool:
    """Download URL to dest file. Returns True on success."""
    try:
        req = urllib.request.Request(url, headers={'User-Agent': 'shibbo-forvo/1.0'})
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = resp.read()
        with open(dest, 'wb') as f:
            f.write(data)
        return True
    except Exception as e:
        print(f'  download error: {e}', file=sys.stderr)
        return False


# ---------------------------------------------------------------------------
# Target words: eval words with no audio
# ---------------------------------------------------------------------------

def _words_without_audio() -> list[str]:
    """All eval words that don't have audio yet."""
    audio_index = _load_audio_index()
    have_audio = {w.upper() for w in audio_index}

    # All words that have at least G2P pronunciation (i.e. they're in our
    # eval universe or close to it)
    all_words: set[str] = set()
    with open(G2P_TSV) as f:
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) >= 2:
                all_words.add(parts[0].upper())

    return sorted(all_words - have_audio)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--api-key', default=os.environ.get('FORVO_API_KEY'),
                        help='Forvo API key (or set FORVO_API_KEY env var)')
    parser.add_argument('--words', nargs='*', metavar='WORD',
                        help='Specific words to fetch (default: all missing)')
    parser.add_argument('--max', type=int, default=490,
                        help='Maximum requests to make (default: 490, under 500/day limit)')
    parser.add_argument('--delay', type=float, default=0.3,
                        help='Seconds between requests')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()

    if not args.api_key:
        print('ERROR: Forvo API key required. Set FORVO_API_KEY or pass --api-key.',
              file=sys.stderr)
        print('Get a free key at: https://api.forvo.com/', file=sys.stderr)
        sys.exit(1)

    os.makedirs(AUDIO_DIR, exist_ok=True)

    if args.words:
        words = [w.upper() for w in args.words]
    else:
        words = _words_without_audio()
        print(f'Words without audio: {len(words)}')

    # Cap at --max
    words = words[:args.max]
    print(f'Fetching up to {len(words)} pronunciations from Forvo...\n')

    audio_index = _load_audio_index()
    downloaded = found = not_found = 0

    for word in words:
        if word in audio_index:
            print(f'  {word}: already in audio index, skipping')
            continue

        items = _forvo_pronunciations(word, args.api_key)
        time.sleep(args.delay)

        if not items:
            print(f'  {word:20} not found')
            not_found += 1
            continue

        best = _best_pronunciation(items)
        mp3_url = best.get('pathmp3', '')
        if not mp3_url:
            print(f'  {word:20} no mp3 URL')
            not_found += 1
            continue

        found += 1
        dest = os.path.join(AUDIO_DIR, f'{word.lower()}_forvo.mp3')

        if args.dry_run:
            print(f'  {word:20} would download: {mp3_url}')
            continue

        ok = _download_mp3(mp3_url, dest)
        if ok:
            audio_index[word] = dest
            downloaded += 1
            print(f'  {word:20} ✓ ({best.get("username", "?")})')
        else:
            print(f'  {word:20} download failed')

        if downloaded % 50 == 0 and downloaded > 0:
            _save_audio_index(audio_index)
            print(f'  [checkpoint: {downloaded} downloaded so far]')

    if not args.dry_run:
        _save_audio_index(audio_index)

    print(f'\nForvo: {found} found, {downloaded} downloaded, {not_found} not found')
    print(f'Audio index updated: {AUDIO_INDEX}')


if __name__ == '__main__':
    main()
