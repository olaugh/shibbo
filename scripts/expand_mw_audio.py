#!/usr/bin/env python3
"""
Download MW audio for words beyond the initial eval set.

Pulls from the G2P word list (lowest-confidence pronunciations) so we
can replace machine-generated entries with authoritative MW recordings
and also build a larger audio eval corpus.

Usage:
  python3 scripts/expand_mw_audio.py --mw-key KEY --count 1000
  # or: export MW_API_KEY=KEY
"""

import argparse, os, sys, time, urllib.parse, urllib.request, json

G2P_TSV   = os.path.join(os.path.dirname(__file__), "../data/g2p_arpabet.tsv")
AUDIO_DIR = os.path.join(os.path.dirname(__file__), "../eval/audio")
INDEX_OUT = os.path.join(os.path.dirname(__file__), "../eval/audio_index.tsv")

MW_API = "https://www.dictionaryapi.com/api/v3/references/collegiate/json"

os.makedirs(AUDIO_DIR, exist_ok=True)


def _mw_subdir(audio: str) -> str:
    if audio.startswith("bix"): return "bix"
    if audio.startswith("gg"):  return "gg"
    if audio[0].isdigit():      return "number"
    return audio[0]


def mw_audio_url(word: str, api_key: str):
    params = urllib.parse.urlencode({"key": api_key})
    url = f"{MW_API}/{urllib.parse.quote(word.lower())}?{params}"
    req = urllib.request.Request(url, headers={"User-Agent": "shibbo/1.0"})
    with urllib.request.urlopen(req, timeout=10) as resp:
        data = json.load(resp)
    if not data or not isinstance(data[0], dict):
        return None
    for entry in data:
        if not isinstance(entry, dict): continue
        for pr in entry.get("hwi", {}).get("prs", []):
            audio = pr.get("sound", {}).get("audio")
            if audio:
                sub = _mw_subdir(audio)
                return f"https://media.merriam-webster.com/audio/prons/en/us/mp3/{sub}/{audio}.mp3"
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mw-key", default=os.environ.get("MW_API_KEY", ""))
    parser.add_argument("--count", type=int, default=1000)
    parser.add_argument("--delay", type=float, default=0.2)
    args = parser.parse_args()

    if not args.mw_key:
        print("Error: --mw-key or MW_API_KEY required", file=sys.stderr)
        sys.exit(1)

    # Load words already downloaded
    done = set()
    if os.path.exists(INDEX_OUT):
        with open(INDEX_OUT) as f:
            for line in f:
                parts = line.strip().split('\t')
                if parts: done.add(parts[0])

    # Load G2P words as candidates (prefer shorter, more common-looking words first)
    candidates = []
    with open(G2P_TSV) as f:
        for line in f:
            word = line.split('\t')[0].strip()
            if word not in done:
                candidates.append(word)

    # Sort: shorter words first (more likely to be in MW)
    candidates.sort(key=len)
    candidates = candidates[:args.count * 3]  # overshoot to account for misses

    print(f"Attempting up to {args.count} new MW downloads from {len(candidates)} candidates")
    hits = misses = 0

    with open(INDEX_OUT, 'a') as idx:
        for word in candidates:
            if hits >= args.count:
                break
            try:
                url = mw_audio_url(word, args.mw_key)
                if url:
                    dest = os.path.join(AUDIO_DIR, f"{word}.mp3")
                    urllib.request.urlretrieve(url, dest)
                    idx.write(f"{word}\t{dest}\tmerriam-webster\n")
                    idx.flush()
                    hits += 1
                    if hits % 100 == 0:
                        print(f"  {hits} downloaded...")
                else:
                    misses += 1
            except Exception:
                misses += 1
            time.sleep(args.delay)

    print(f"Done. Downloaded {hits}, missed {misses}.")

if __name__ == "__main__":
    main()
