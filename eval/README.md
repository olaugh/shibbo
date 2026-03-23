# Eval Framework

## Word List
`wordlist.txt` — 377 words stratified across:
- All 2-letter Scrabble words
- Sample of 3-letter words
- Sample of 6–8 letter words
- Words with high Q/Z/X/J/V density (pronunciation stress-tests)

## Audio Sources

| Source | Coverage (est.) | Format | Key required |
|--------|----------------|--------|--------------|
| Wiktionary (En-us-*.ogg) | ~40% of eval list | OGG | No |
| Merriam-Webster API | ~80%+ of eval list | MP3 | Yes — free at dictionaryapi.com |
| Forvo API | broad but uneven | MP3 | Yes — free tier 500 req/day |

## Running

```bash
# Wiktionary only (no key needed):
python3 scripts/download_audio.py

# With Merriam-Webster fallback:
python3 scripts/download_audio.py --mw-key YOUR_KEY
# or: export MW_API_KEY=YOUR_KEY && python3 scripts/download_audio.py
```

Downloads are checkpointed in `eval/audio_index.tsv` — safe to re-run.
