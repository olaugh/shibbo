#!/usr/bin/env python3
"""
Prebuild sharded Julius grammars for an entire Scrabble lexicon.

Shards by first letter (A–Z), giving 26 grammars each well under Julius's
65,535-word limit (largest NWL23 shard: S with ~21,891 words).

Output:  julius/grammars/{LEXICON}/{LETTER}.{voca,grammar,dfa,dict}

Usage:
  .venv/bin/python3 scripts/prebuild_julius_grammars.py --lexicon NWL23
  .venv/bin/python3 scripts/prebuild_julius_grammars.py --lexicon NWL23 --jobs 8
  .venv/bin/python3 scripts/prebuild_julius_grammars.py --lexicon all
"""
import argparse
import glob
import multiprocessing
import os
import re
import subprocess
import sys
import time

SCRIPT_DIR    = os.path.dirname(os.path.abspath(__file__))
REPO_DIR      = os.path.dirname(SCRIPT_DIR)
LEXICA_DIR    = os.path.join(REPO_DIR, "data", "lexica")
JULIUS_DIR    = os.path.join(REPO_DIR, "julius")
GRAMMARS_DIR  = os.path.join(JULIUS_DIR, "grammars")

PRON_SOURCES = [
    os.path.join(REPO_DIR, "data", "wiktionary_arpabet.tsv"),
    os.path.join(REPO_DIR, "data", "danielswolf_arpabet.tsv"),
    os.path.join(REPO_DIR, "data", "oald_arpabet.tsv"),
    os.path.join(REPO_DIR, "data", "mw_arpabet.tsv"),
    os.path.join(REPO_DIR, "data", "cmudict", "cmudict.dict"),
    os.path.join(REPO_DIR, "data", "cambridge_arpabet.tsv"),
    os.path.join(REPO_DIR, "data", "espeak_arpabet.tsv"),
    os.path.join(REPO_DIR, "data", "g2p_arpabet.tsv"),
]

JULIUS_WORD_LIMIT = 65_535


# ─────────────────────────────────────────────────────────────
# Data loading
# ─────────────────────────────────────────────────────────────

def load_pronunciations() -> dict[str, list[str]]:
    pron: dict[str, list[str]] = {}
    for path in PRON_SOURCES:
        if not os.path.exists(path):
            continue
        is_cmudict = "cmudict" in path
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith(";"):
                    continue
                parts = line.split()
                if len(parts) < 2:
                    continue
                word = parts[0].upper()
                if is_cmudict and "(" in word:
                    word = word[: word.index("(")]
                if word not in pron:
                    pron[word] = [re.sub(r"\d$", "", p).lower() for p in parts[1:]]
    return pron


def load_lexicon(name: str) -> set[str]:
    path = os.path.join(LEXICA_DIR, f"{name}.txt")
    if not os.path.exists(path):
        sys.exit(f"Lexicon not found: {path}")
    with open(path) as f:
        return {ln.strip().upper() for ln in f if ln.strip()}


def available_lexica() -> list[str]:
    return sorted(
        os.path.splitext(os.path.basename(p))[0]
        for p in glob.glob(os.path.join(LEXICA_DIR, "*.txt"))
    )


# ─────────────────────────────────────────────────────────────
# Shard building (runs in worker processes)
# ─────────────────────────────────────────────────────────────

def _build_shard(args: tuple) -> dict:
    """
    Build one letter shard.  Called in a worker process.
    Returns a status dict: {letter, covered, total, ok, elapsed, msg}
    """
    letter, words_with_pron, out_dir = args
    t0     = time.time()
    prefix = os.path.join(out_dir, letter)
    n_total = len(words_with_pron)

    if n_total > JULIUS_WORD_LIMIT:
        return {"letter": letter, "covered": n_total, "total": n_total,
                "ok": False, "elapsed": 0,
                "msg": f"SKIP — {n_total:,} words exceeds Julius limit {JULIUS_WORD_LIMIT:,}"}

    try:
        # .voca
        with open(prefix + ".voca", "w") as f:
            f.write("% NS_B\n<s>\tsil\n\n")
            f.write("% NS_E\n</s>\tsil\n\n")
            f.write("% WORD\n")
            for word, phones in sorted(words_with_pron):
                f.write(f"{word}\t{' '.join(phones)}\n")

        # .grammar
        with open(prefix + ".grammar", "w") as f:
            f.write("S: NS_B WORD NS_E\n")

        # mkdfa.pl
        result = subprocess.run(
            ["mkdfa.pl", letter], cwd=out_dir,
            capture_output=True, text=True,
        )

        # macOS cygpath bug: mkdfa.pl may leave .dfatmp instead of .dfa
        dfa    = prefix + ".dfa"
        dfatmp = prefix + ".dfatmp"
        if not os.path.exists(dfa) and os.path.exists(dfatmp):
            subprocess.run(["dfa_minimize", dfatmp, "-o", dfa],
                           capture_output=True)
        # Remove forward DFA — mkdfa.pl on macOS generates it with the same
        # content as the backward DFA (cygpath bug), causing Julius 1st-pass
        # forward search to reject all words.
        fwd = dfa + ".forward"
        if os.path.exists(fwd):
            os.remove(fwd)

        ok = os.path.exists(dfa) and os.path.exists(prefix + ".dict")
        msg = "" if ok else f"mkdfa.pl error: {result.stderr.strip()[:120]}"

    except Exception as exc:
        ok  = False
        msg = str(exc)

    return {
        "letter":  letter,
        "covered": n_total,
        "total":   n_total,
        "ok":      ok,
        "elapsed": time.time() - t0,
        "msg":     msg,
    }


# ─────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────

def build_lexicon(lexicon_name: str, pron: dict[str, list[str]],
                  jobs: int, force: bool) -> None:
    print(f"\n{'─'*60}")
    print(f"  Lexicon: {lexicon_name}")
    print(f"{'─'*60}")

    words = load_lexicon(lexicon_name)
    out_dir = os.path.join(GRAMMARS_DIR, lexicon_name)
    os.makedirs(out_dir, exist_ok=True)

    # Group covered words by first letter
    shards: dict[str, list[tuple[str, list[str]]]] = {}
    missing = 0
    for w in words:
        if w not in pron:
            missing += 1
            continue
        letter = w[0].upper()
        shards.setdefault(letter, []).append((w, pron[w]))

    print(f"  {len(words):,} words  |  "
          f"{sum(len(v) for v in shards.values()):,} covered  |  "
          f"{missing:,} missing pronunciation")

    # Filter out already-built shards unless --force
    tasks = []
    for letter in sorted(shards.keys()):
        dfa = os.path.join(out_dir, f"{letter}.dfa")
        if os.path.exists(dfa) and not force:
            print(f"  {letter}  already built, skipping (use --force to rebuild)")
            continue
        tasks.append((letter, shards[letter], out_dir))

    if not tasks:
        print("  All shards already built.")
        return

    t0 = time.time()
    print(f"\n  Building {len(tasks)} shards with {jobs} worker(s)…\n")

    with multiprocessing.Pool(processes=jobs) as pool:
        results = pool.map(_build_shard, tasks)

    # Report
    ok_count = sum(1 for r in results if r["ok"])
    for r in sorted(results, key=lambda x: x["letter"]):
        status = "✓" if r["ok"] else "✗"
        detail = f"  {r['msg']}" if r["msg"] else ""
        print(f"  {status} {r['letter']:3}  {r['covered']:6,} words  "
              f"({r['elapsed']:.1f}s){detail}")

    total_elapsed = time.time() - t0
    print(f"\n  {ok_count}/{len(tasks)} shards OK  —  {total_elapsed:.1f}s total")
    print(f"  Output: {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prebuild per-letter Julius grammars for a Scrabble lexicon")
    parser.add_argument("--lexicon", default="NWL23",
                        help=f"Lexicon name or 'all'. Available: "
                             f"{', '.join(available_lexica())}")
    parser.add_argument("--jobs", type=int,
                        default=min(8, multiprocessing.cpu_count()),
                        help="Parallel workers (default: cpu_count, max 8)")
    parser.add_argument("--force", action="store_true",
                        help="Rebuild shards even if output already exists")
    args = parser.parse_args()

    print("Loading pronunciations…", end=" ", flush=True)
    pron = load_pronunciations()
    print(f"{len(pron):,} entries")

    lexica = available_lexica() if args.lexicon == "all" else [args.lexicon]
    for lex in lexica:
        build_lexicon(lex, pron, args.jobs, args.force)

    print("\nDone.")


if __name__ == "__main__":
    main()
