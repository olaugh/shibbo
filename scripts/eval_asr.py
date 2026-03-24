#!/usr/bin/env python3
"""
Run eval audio files through multiple ASR engines and score accuracy.

Engines supported:
  whisper   — whisper-cli (must be on PATH), requires --whisper-model
  vosk      — vosk Python library, requires --vosk-model dir

Usage:
  .venv/bin/python3 scripts/eval_asr.py --engine whisper --whisper-model models/ggml-base.en.bin
  .venv/bin/python3 scripts/eval_asr.py --engine vosk    --vosk-model   models/vosk-small-en
  .venv/bin/python3 scripts/eval_asr.py --engine all     --whisper-model models/ggml-base.en.bin \
                                                          --vosk-model   models/vosk-small-en

Output: eval/results_{engine}.tsv  (WORD\tHYPOTHESIS\tCORRECT)
        prints accuracy summary to stdout
"""

import argparse, json, os, re, shutil, subprocess, sys, tempfile

AUDIO_IDX = os.path.join(os.path.dirname(__file__), "../eval/audio_index.tsv")
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "../eval")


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
# Scoring
# ---------------------------------------------------------------------------

def score_engine(engine: str, audio_index: dict[str, str], args) -> dict:
    out_path = os.path.join(RESULTS_DIR, f"results_{engine}.tsv")
    correct = total = 0
    rows = []

    for word, path in sorted(audio_index.items()):
        if engine == "whisper":
            hyp = run_whisper(path, args.whisper_model)
        elif engine == "vosk":
            hyp = run_vosk(path, args.vosk_model)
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
                        choices=["whisper", "vosk", "all"])
    parser.add_argument("--whisper-model", default="models/ggml-base.en.bin")
    parser.add_argument("--vosk-model",    default="models/vosk-small-en")
    args = parser.parse_args()

    audio_index = load_audio_index()
    print(f"Eval set: {len(audio_index)} words with audio\n")

    engines = ["whisper", "vosk"] if args.engine == "all" else [args.engine]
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
