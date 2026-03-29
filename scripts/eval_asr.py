#!/usr/bin/env python3
"""
Run eval audio files through multiple ASR engines and score accuracy.

Engines supported:
  whisper   — whisper-cli (must be on PATH), requires --whisper-model
  vosk      — vosk Python library, requires --vosk-model dir
  julius    — julius binary (must be on PATH), requires --julius-jconf

Usage:
  .venv/bin/python3 scripts/eval_asr.py --engine whisper --whisper-model models/ggml-base.en.bin
  .venv/bin/python3 scripts/eval_asr.py --engine vosk    --vosk-model   models/vosk-small-en
  .venv/bin/python3 scripts/eval_asr.py --engine julius  --julius-jconf julius/scrabble.jconf
  .venv/bin/python3 scripts/eval_asr.py --engine all     --whisper-model models/ggml-base.en.bin \
                                                          --vosk-model   models/vosk-small-en \
                                                          --julius-jconf julius/scrabble.jconf

Output: eval/results_{engine}.tsv  (WORD\tHYPOTHESIS\tCORRECT)
        prints accuracy summary to stdout
"""

import argparse, json, os, random, re, shutil, subprocess, sys, tempfile

AUDIO_IDX   = os.path.join(os.path.dirname(__file__), "../eval/audio_index.tsv")
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "../eval")
JULIUS_DIR  = os.path.join(os.path.dirname(__file__), "../julius")

# Pronunciation sources in priority order (same as build_julius_grammar.py)
_PRON_SOURCES = [
    os.path.join(os.path.dirname(__file__), "../data/wiktionary_arpabet.tsv"),
    os.path.join(os.path.dirname(__file__), "../data/danielswolf_arpabet.tsv"),
    os.path.join(os.path.dirname(__file__), "../data/oald_arpabet.tsv"),
    os.path.join(os.path.dirname(__file__), "../data/mw_arpabet.tsv"),
    os.path.join(os.path.dirname(__file__), "../data/cmudict/cmudict.dict"),
    os.path.join(os.path.dirname(__file__), "../data/cambridge_arpabet.tsv"),
    os.path.join(os.path.dirname(__file__), "../data/espeak_arpabet.tsv"),
    os.path.join(os.path.dirname(__file__), "../data/g2p_arpabet.tsv"),
]


def load_audio_index() -> dict[str, str]:
    """Return {WORD: path} from audio_index.tsv."""
    index = {}
    with open(AUDIO_IDX) as f:
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) >= 2:
                index[parts[0]] = parts[1]
    return index


def normalise(text: str) -> str:
    """Strip punctuation, lowercase, collapse whitespace."""
    return re.sub(r'[^a-z]', '', text.lower().strip())


# ---------------------------------------------------------------------------
# Whisper engine
# ---------------------------------------------------------------------------

def run_whisper(audio_path: str, model: str) -> str:
    """Return the raw transcript string from whisper-cli."""
    result = subprocess.run(
        ["whisper-cli", "-m", model, audio_path, "-np", "-l", "en",
         "--prompt", "A single English word:"],
        capture_output=True, text=True,
    )
    for line in result.stdout.splitlines():
        if line.startswith('['):
            return line.split(']', 1)[-1].strip()
    return ""


# ---------------------------------------------------------------------------
# Vosk engine
# ---------------------------------------------------------------------------

_vosk_model = None

def run_vosk(audio_path: str, model_dir: str) -> str:
    """Return the transcript from Vosk. Converts to WAV if needed."""
    global _vosk_model
    import vosk, wave

    if _vosk_model is None:
        _vosk_model = vosk.Model(model_dir)

    # Convert to 16kHz mono WAV if not already
    wav_path = audio_path
    if not audio_path.endswith('.wav'):
        wav_path = audio_path + '.tmp.wav'
        subprocess.run(
            ["ffmpeg", "-y", "-i", audio_path, "-ar", "16000", "-ac", "1",
             "-f", "wav", wav_path],
            capture_output=True,
        )

    rec = vosk.KaldiRecognizer(_vosk_model, 16000)
    with wave.open(wav_path, 'rb') as wf:
        while True:
            data = wf.readframes(4000)
            if not data:
                break
            rec.AcceptWaveform(data)

    result = json.loads(rec.FinalResult())

    if wav_path != audio_path:
        os.remove(wav_path)

    return result.get("text", "")


# ---------------------------------------------------------------------------
# Julius engine  (batch mode: one invocation for all eval words)
# ---------------------------------------------------------------------------

def _load_pron_for_words(words: set[str]) -> dict[str, list[str]]:
    """Return {WORD: [phone, ...]} for the given words from priority-ordered sources."""
    import re as _re
    pron: dict[str, list[str]] = {}
    for path in _PRON_SOURCES:
        if not os.path.exists(path):
            continue
        is_cmudict = 'cmudict' in path
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith(';'):
                    continue
                parts = line.split()
                if len(parts) < 2:
                    continue
                word = parts[0].upper()
                if is_cmudict and word.endswith(')') and '(' in word:
                    word = word[:word.index('(')]
                if word in words and word not in pron:
                    pron[word] = [_re.sub(r'\d$', '', p).lower() for p in parts[1:]]
    return pron


def _build_eval_grammar(words: set[str], tmpdir: str) -> tuple[str | None, dict[str, list[str]]]:
    """Compile a small Julius DFA grammar for the given words in tmpdir.
    Returns (grammar_prefix, pron_dict) or (None, {}) on failure.
    """
    pron = _load_pron_for_words(words)
    covered = {w for w in words if w in pron}
    if not covered:
        return None, {}

    prefix = os.path.join(tmpdir, "eval")
    voca = prefix + ".voca"
    grammar = prefix + ".grammar"

    with open(voca, 'w') as f:
        f.write('% NS_B\n<s>\tsil\n\n')
        f.write('% NS_E\n</s>\tsil\n\n')
        f.write('% WORD\n')
        for word in sorted(covered):
            f.write(f'{word}\t{" ".join(pron[word])}\n')

    with open(grammar, 'w') as f:
        f.write('S: NS_B WORD NS_E\n')

    # Compile with mkdfa.pl
    result = subprocess.run(
        ['mkdfa.pl', 'eval'], cwd=tmpdir, capture_output=True, text=True
    )
    if result.returncode != 0:
        print(f"mkdfa.pl failed: {result.stderr}", file=sys.stderr)
        return None

    # mkdfa.pl on macOS leaves .dfatmp due to cygpath issue; fix manually
    dfatmp = prefix + ".dfatmp"
    dfa    = prefix + ".dfa"
    if not os.path.exists(dfa) and os.path.exists(dfatmp):
        subprocess.run(['dfa_minimize', dfatmp, '-o', dfa], capture_output=True)
    # Remove forward DFA — wrong content on macOS, causes Julius to reject all words.
    dfafwd = dfa + ".forward"
    if os.path.exists(dfafwd):
        os.remove(dfafwd)

    if not os.path.exists(dfa):
        print("Failed to build eval.dfa", file=sys.stderr)
        return None, {}

    return prefix, pron


def score_julius(audio_index: dict[str, str], jconf: str,
                 full_grammar: bool = False) -> dict[str, str]:
    """Run Julius in batch mode with N-best + per-phone score normalisation.
    Returns {WORD: hypothesis}.

    full_grammar=True: skip building a small eval grammar and use whatever
    -gram is specified in jconf (i.e. the full production dictionary).
    """
    words = set(audio_index.keys())

    with tempfile.TemporaryDirectory() as tmpdir:
        if full_grammar:
            gram_prefix = None
            pron = _load_pron_for_words(words)
            # Remove any stale forward DFA next to the production grammar
            jconf_abs_tmp = os.path.abspath(jconf)
            jconf_dir_tmp = os.path.dirname(jconf_abs_tmp)
            with open(jconf_abs_tmp) as _jf:
                for _line in _jf:
                    _s = _line.strip()
                    if _s.startswith('-gram '):
                        _gram_rel = _s[len('-gram '):]
                        _gram_abs = os.path.normpath(
                            os.path.join(jconf_dir_tmp, _gram_rel))
                        _fwd = _gram_abs + '.dfa.forward'
                        if os.path.exists(_fwd):
                            os.remove(_fwd)
        else:
            # Build small eval grammar
            print("  Building eval grammar for Julius...", flush=True)
            gram_prefix, pron = _build_eval_grammar(words, tmpdir)
            if gram_prefix is None:
                return {w: "" for w in words}

        # Phone count per word for score normalisation
        phone_counts = {w: max(len(phones), 1) for w, phones in pron.items()}

        # Convert all audio to 16kHz WAV
        wav_dir = os.path.join(tmpdir, "wav")
        os.makedirs(wav_dir)
        word_order = []
        filelist = os.path.join(tmpdir, "files.txt")
        with open(filelist, 'w') as fl:
            for word, path in sorted(audio_index.items()):
                wav = os.path.join(wav_dir, f"{word}.wav")
                subprocess.run(
                    ["ffmpeg", "-y", "-i", path, "-ar", "16000", "-ac", "1",
                     "-f", "wav", wav],
                    capture_output=True,
                )
                fl.write(wav + '\n')
                word_order.append(word)

        # Build jconf for this run (override -gram with eval grammar)
        # Paths in original jconf are relative to jconf's directory; make them
        # absolute so run.jconf (placed in tmpdir) can be found from anywhere.
        jconf_abs = os.path.abspath(jconf)
        jconf_dir = os.path.dirname(jconf_abs)
        run_jconf = os.path.join(tmpdir, "run.jconf")
        # Flags whose values are paths that need absolutising
        _path_flags = ('-h ', '-hlist ', '-htkconf ', '-dictlist ',
                       '-ngram ', '-lm ', '-v ')
        # In full-grammar mode we also absolutise -gram so the scrabble.dfa/dict
        # can be found when run.jconf lives in a tmpdir.
        if full_grammar:
            _path_flags = _path_flags + ('-gram ',)

        with open(run_jconf, 'w') as f:
            with open(jconf_abs) as orig:
                for line in orig:
                    stripped = line.strip()
                    skip_prefixes = ('-input', '-filelist', '-spmodel', '-n ', '-quiet')
                    if not full_grammar:
                        skip_prefixes = ('-gram ',) + skip_prefixes
                    if stripped.startswith(skip_prefixes):
                        continue
                    # Resolve relative paths to absolute
                    for flag in _path_flags:
                        if stripped.startswith(flag):
                            rel = stripped[len(flag):]
                            if not os.path.isabs(rel):
                                abs_path = os.path.normpath(
                                    os.path.join(jconf_dir, rel))
                                line = flag + abs_path + '\n'
                            break
                    f.write(line)
            if gram_prefix is not None:
                f.write(f'-gram {gram_prefix}\n')
            f.write(f'-input file\n')
            f.write(f'-filelist {filelist}\n')
            f.write(f'-n 5\n')

        print(f"  Running Julius on {len(word_order)} files...", flush=True)
        result = subprocess.run(
            ["julius", "-C", run_jconf],
            capture_output=True, text=True, cwd=tmpdir,
        )

    # Parse N-best output; normalise each candidate's acoustic score by phone
    # count so long and short words are judged on equal footing.
    hyps: list[str] = []
    cur_nbest: list[tuple[str, float]] = []  # (hyp, normalised_score)
    cur_hyp: str | None = None
    cur_score: float | None = None
    in_file = False

    for line in result.stdout.splitlines():
        if line.startswith("Stat: adin_sndfile: input speechfile:"):
            # Commit pending candidate from previous N-best entry
            if cur_hyp is not None:
                nphones = phone_counts.get(cur_hyp.upper(), 1)
                cur_nbest.append((cur_hyp, (cur_score or float('-inf')) / nphones))
                cur_hyp = None
                cur_score = None
            # Commit previous file
            if in_file:
                hyps.append(max(cur_nbest, key=lambda x: x[1])[0] if cur_nbest else "")
                cur_nbest = []
            in_file = True

        elif re.match(r'^sentence\d+:', line):
            # Commit previous N-best candidate before starting next
            if cur_hyp is not None:
                nphones = phone_counts.get(cur_hyp.upper(), 1)
                cur_nbest.append((cur_hyp, (cur_score or float('-inf')) / nphones))
                cur_score = None
            hyp = line.split(":", 1)[1].strip()
            hyp = hyp.replace("<s>", "").replace("</s>", "").strip()
            cur_hyp = hyp if hyp else None

        elif re.match(r'^score\d+:', line):
            m = re.match(r'^score\d+:\s*([-\d.eE+]+)', line)
            if m:
                cur_score = float(m.group(1))

    # Commit last candidate and file
    if cur_hyp is not None:
        nphones = phone_counts.get(cur_hyp.upper(), 1)
        cur_nbest.append((cur_hyp, (cur_score or float('-inf')) / nphones))
    if in_file:
        hyps.append(max(cur_nbest, key=lambda x: x[1])[0] if cur_nbest else "")

    # Pad to match word_order length
    while len(hyps) < len(word_order):
        hyps.append("")

    return dict(zip(word_order, hyps))


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def score_engine(engine: str, audio_index: dict[str, str], args) -> dict:
    out_path = os.path.join(RESULTS_DIR, f"results_{engine}.tsv")
    correct = total = 0
    rows = []

    if engine == "julius":
        julius_hyps = score_julius(audio_index, args.julius_jconf,
                                   full_grammar=getattr(args, 'full_grammar', False))
    else:
        julius_hyps = {}

    for word, path in sorted(audio_index.items()):
        if engine == "whisper":
            hyp = run_whisper(path, args.whisper_model)
        elif engine == "vosk":
            hyp = run_vosk(path, args.vosk_model)
        elif engine == "julius":
            hyp = julius_hyps.get(word, "")
        else:
            raise ValueError(f"Unknown engine: {engine}")

        hyp_norm = normalise(hyp)
        word_norm = word.lower()
        is_correct = hyp_norm == word_norm
        correct += is_correct
        total += 1
        rows.append((word, hyp.strip(), "1" if is_correct else "0"))

        status = "✓" if is_correct else f"✗ (got: {hyp.strip()!r})"
        print(f"  {word:20} {status}")

    with open(out_path, 'w') as f:
        f.write("word\thypothesis\tcorrect\n")
        for r in rows:
            f.write('\t'.join(r) + '\n')

    accuracy = correct / total if total else 0
    print(f"\n{engine}: {correct}/{total} correct ({100*accuracy:.1f}%)")
    print(f"Results written to {out_path}")
    return {"engine": engine, "correct": correct, "total": total, "accuracy": accuracy}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", default="whisper",
                        choices=["whisper", "vosk", "julius", "all"])
    parser.add_argument("--whisper-model", default="models/ggml-base.en.bin")
    parser.add_argument("--vosk-model",    default="models/vosk-small-en")
    parser.add_argument("--julius-jconf",  default="julius/scrabble.jconf")
    parser.add_argument("--full-grammar", action="store_true",
                        help="Use the full production grammar instead of a small eval grammar")
    parser.add_argument("--sample", type=int, default=None,
                        help="Randomly sample N words from the eval set")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for --sample (default: 42)")
    args = parser.parse_args()

    audio_index = load_audio_index()
    if args.sample and args.sample < len(audio_index):
        rng = random.Random(args.seed)
        sampled_keys = rng.sample(list(audio_index.keys()), args.sample)
        audio_index = {k: audio_index[k] for k in sampled_keys}
    print(f"Eval set: {len(audio_index)} words with audio\n")

    engines = ["whisper", "vosk", "julius"] if args.engine == "all" else [args.engine]
    results = []
    for engine in engines:
        print(f"=== {engine.upper()} ===")
        results.append(score_engine(engine, audio_index, args))

    if len(results) > 1:
        print("\n=== SUMMARY ===")
        for r in results:
            print(f"  {r['engine']:12} {r['correct']}/{r['total']} ({100*r['accuracy']:.1f}%)")


if __name__ == "__main__":
    main()
