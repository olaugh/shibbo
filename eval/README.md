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

## Initial Eval Results (Vosk small-en, unconstrained)

- **7.1%** exact match on 965 words (open vocabulary)
- **18.6%** exact match on 920 clean clips (≤1.0s) constrained to eval vocab only

### Key findings
- MW clips >1.0s contain multi-word content (definitions, usage examples) — filter to ≤1.0s
- Open-vocabulary decode on 284k Scrabble words is effectively unconstrained
- Short 2-letter words fail most (AB→"AD", AH→✓, etc.) — acoustic similarity + short duration
- Longer words do better when vocabulary is constrained
- **Path forward**: constrained per-turn vocabulary (valid board plays) will dramatically improve accuracy vs. full Scrabble lexicon
