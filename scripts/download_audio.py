#!/usr/bin/env python3
"""
Download professionally-recorded pronunciation audio for eval words.

Sources (in priority order):
  1. Wiktionary / Wikimedia Commons  — free, no key required
     Audio files: En-us-{word}.ogg  (American English)
     URL via Wikimedia API: action=query&titles=File:En-us-{word}.ogg&prop=imageinfo
  2. Merriam-Webster Dictionary API  — requires free API key
     Set env var MW_API_KEY=<your key>  (https://dictionaryapi.com/register/index)

Output:
  eval/audio/{WORD}.ogg   (Wiktionary source)
  eval/audio/{WORD}.mp3   (MW source)
  eval/audio_index.tsv    (WORD\tpath\tsource)

Usage:
  python3 scripts/download_audio.py [--mw-key KEY]
"""

import argparse, json, os, sys, time, urllib.parse, urllib.request

WORDLIST  = os.path.join(os.path.dirname(__file__), "../eval/wordlist.txt")
AUDIO_DIR = os.path.join(os.path.dirname(__file__), "../eval/audio")
INDEX_OUT = os.path.join(os.path.dirname(__file__), "../eval/audio_index.tsv")

WIKT_API  = "https://en.wiktionary.org/w/api.php"
MW_API    = "https://www.dictionaryapi.com/api/v3/references/collegiate/json"

os.makedirs(AUDIO_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# Wiktionary / Wikimedia Commons
# ---------------------------------------------------------------------------

def wikt_audio_url(word: str) -> str | None:
    """Return the direct Wikimedia Commons URL for En-us-{word}.ogg, or None."""
    filename = f"En-us-{word.lower()}.ogg"
    params = urllib.parse.urlencode({
        "action": "query",
        "titles": f"File:{filename}",
        "prop": "imageinfo",
        "iiprop": "url",
        "format": "json",
    })
    req = urllib.request.Request(
        f"{WIKT_API}?{params}",
        headers={"User-Agent": "shibbo-eval/1.0 (pronunciation dictionary project)"},
    )
    with urllib.request.urlopen(req, timeout=10) as resp:
        data = json.load(resp)
    pages = data["query"]["pages"]
    for page in pages.values():
        if "imageinfo" in page:
            return page["imageinfo"][0]["url"]
    return None


# ---------------------------------------------------------------------------
# Merriam-Webster
# ---------------------------------------------------------------------------

def _mw_subdir(audio: str) -> str:
    if audio.startswith("bix"):   return "bix"
    if audio.startswith("gg"):    return "gg"
    if audio[0].isdigit():        return "number"
    return audio[0]


def mw_audio_url(word: str, api_key: str) -> str | None:
    """Return the MW MP3 URL for the word, or None."""
    params = urllib.parse.urlencode({"key": api_key})
    url = f"{MW_API}/{urllib.parse.quote(word.lower())}?{params}"
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "shibbo-eval/1.0"},
    )
    with urllib.request.urlopen(req, timeout=10) as resp:
        data = json.load(resp)
    if not data or not isinstance(data[0], dict):
        return None
    # First entry, first pronunciation with audio
    for entry in data:
        if not isinstance(entry, dict):
            continue
        prs = entry.get("hwi", {}).get("prs", [])
        for pr in prs:
            audio = pr.get("sound", {}).get("audio")
            if audio:
                subdir = _mw_subdir(audio)
                return f"https://media.merriam-webster.com/audio/prons/en/us/mp3/{subdir}/{audio}.mp3"
    return None


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mw-key", default=os.environ.get("MW_API_KEY", ""))
    parser.add_argument("--delay", type=float, default=0.2,
                        help="Seconds between requests (be polite)")
    args = parser.parse_args()

    with open(WORDLIST) as f:
        words = [l.strip() for l in f if l.strip()]

    # Load existing index to allow resuming
    done: dict[str, tuple[str, str]] = {}
    if os.path.exists(INDEX_OUT):
        with open(INDEX_OUT) as f:
            for line in f:
                parts = line.strip().split('\t')
                if len(parts) == 3:
                    done[parts[0]] = (parts[1], parts[2])

    todo = [w for w in words if w not in done]
    print(f"{len(words)} words in eval list, {len(done)} already downloaded, {len(todo)} to fetch")

    wikt_hits = mw_hits = misses = 0

    with open(INDEX_OUT, 'a') as idx:
        for word in todo:
            # --- Try Wiktionary ---
            try:
                url = wikt_audio_url(word)
                if url:
                    dest = os.path.join(AUDIO_DIR, f"{word}.ogg")
                    urllib.request.urlretrieve(url, dest)
                    idx.write(f"{word}\t{dest}\twiktionary\n")
                    idx.flush()
                    wikt_hits += 1
                    time.sleep(args.delay)
                    continue
            except Exception as e:
                pass  # fall through to MW

            # --- Try Merriam-Webster ---
            if args.mw_key:
                try:
                    url = mw_audio_url(word, args.mw_key)
                    if url:
                        dest = os.path.join(AUDIO_DIR, f"{word}.mp3")
                        urllib.request.urlretrieve(url, dest)
                        idx.write(f"{word}\t{dest}\tmerriam-webster\n")
                        idx.flush()
                        mw_hits += 1
                        time.sleep(args.delay)
                        continue
                except Exception:
                    pass

            misses += 1
            print(f"  MISS: {word}", file=sys.stderr)
            time.sleep(args.delay)

    total = wikt_hits + mw_hits
    print(f"\nDone. Wiktionary: {wikt_hits}, MW: {mw_hits}, missing: {misses}")
    print(f"Audio index: {INDEX_OUT}")

if __name__ == "__main__":
    main()
