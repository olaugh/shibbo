#!/usr/bin/env python3
"""
Zero-shot wav2vec2-base-960h baseline for isolated Scrabble word recognition.

Uses pyctcdecode with a word-list trie so only valid dictionary words can be
emitted — this structurally prevents the length-bias / acoustic-magnet problem
seen with Julius Viterbi scoring.

Usage:
    .venv/bin/python3 scripts/eval_wav2vec2.py
    .venv/bin/python3 scripts/eval_wav2vec2.py --sample 100 --seed 42
    .venv/bin/python3 scripts/eval_wav2vec2.py --lexicon data/lexica/NWL23.txt
    .venv/bin/python3 scripts/eval_wav2vec2.py --lexicon data/lexica/CSW24.txt

Output: eval/results_wav2vec2.tsv  (WORD\tHYPOTHESIS\tCORRECT)
"""

import argparse, os, random, re, subprocess, sys, tempfile

import numpy as np
import torch
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
REPO_DIR    = os.path.dirname(SCRIPT_DIR)
AUDIO_IDX   = os.path.join(REPO_DIR, "eval", "audio_index.tsv")
RESULTS_DIR = os.path.join(REPO_DIR, "eval")
MODEL_ID    = "facebook/wav2vec2-base-960h"


# ---------------------------------------------------------------------------
# Audio helpers
# ---------------------------------------------------------------------------

def load_audio_16k(path: str) -> np.ndarray:
    """Return 16kHz mono float32 numpy array, converting via ffmpeg if needed."""
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        wav_path = tmp.name
    try:
        subprocess.run(
            ["ffmpeg", "-y", "-i", path, "-ar", "16000", "-ac", "1",
             "-f", "wav", wav_path],
            capture_output=True, check=True,
        )
        import soundfile as sf
        audio, _ = sf.read(wav_path, dtype="float32")
    finally:
        os.unlink(wav_path)
    return audio


# ---------------------------------------------------------------------------
# Eval index
# ---------------------------------------------------------------------------

def load_audio_index() -> dict[str, str]:
    index = {}
    with open(AUDIO_IDX) as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) >= 2:
                index[parts[0]] = parts[1]
    return index


def normalise(text: str) -> str:
    return re.sub(r"[^a-z]", "", text.lower().strip())


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lexicon", default=os.path.join(REPO_DIR, "data", "lexica", "NWL23.txt"),
                        help="Word-list file to constrain the decoder (one word per line)")
    parser.add_argument("--sample", type=int, default=None)
    parser.add_argument("--seed",   type=int, default=42)
    parser.add_argument("--beam-width", type=int, default=100,
                        help="pyctcdecode beam width (higher = slower but more accurate)")
    args = parser.parse_args()

    # Lazy import so the kenlm warning only appears once
    from pyctcdecode import build_ctcdecoder

    # --- Load eval set ---
    audio_index = load_audio_index()
    if args.sample and args.sample < len(audio_index):
        rng = random.Random(args.seed)
        sampled = rng.sample(list(audio_index.keys()), args.sample)
        audio_index = {k: audio_index[k] for k in sampled}
    print(f"Eval set: {len(audio_index)} words\n")

    # --- Load lexicon ---
    with open(args.lexicon) as f:
        word_list = [ln.strip().upper() for ln in f if ln.strip()]
    print(f"Lexicon: {len(word_list):,} words from {os.path.basename(args.lexicon)}")

    # --- Load model ---
    print(f"Loading {MODEL_ID}...")
    processor = Wav2Vec2Processor.from_pretrained(MODEL_ID)
    model     = Wav2Vec2ForCTC.from_pretrained(MODEL_ID)
    model.eval()

    # Build char list in the order wav2vec2 expects (sorted by token ID)
    vocab_dict  = processor.tokenizer.get_vocab()
    sorted_vocab = sorted(vocab_dict.items(), key=lambda x: x[1])
    # Replace the word-boundary token '|' with a space for pyctcdecode
    labels = [tok.replace("|", " ") for tok, _id in sorted_vocab]

    # Build constrained decoder — this is the trie that prevents length bias
    print("Building constrained decoder trie...")
    decoder = build_ctcdecoder(labels=labels, unigrams=word_list)
    print("Ready.\n")

    # --- Evaluate ---
    out_path = os.path.join(RESULTS_DIR, "results_wav2vec2.tsv")
    correct = total = 0
    rows = []

    with torch.no_grad():
        for word, path in sorted(audio_index.items()):
            try:
                audio = load_audio_16k(path)
            except Exception as e:
                print(f"  {word:20} ERROR loading audio: {e}", file=sys.stderr)
                rows.append((word, "", "0"))
                total += 1
                continue

            inputs = processor(audio, return_tensors="pt", sampling_rate=16000)
            logits = model(**inputs).logits          # (1, T, vocab)
            logits_np = logits.squeeze(0).numpy()    # (T, vocab)

            hyp = decoder.decode(logits_np, beam_width=args.beam_width).strip()

            hyp_norm  = normalise(hyp)
            word_norm = word.lower()
            ok = hyp_norm == word_norm
            correct += ok
            total   += 1
            rows.append((word, hyp, "1" if ok else "0"))

            status = "✓" if ok else f"✗ (got: {hyp!r})"
            print(f"  {word:20} {status}")

    with open(out_path, "w") as f:
        f.write("word\thypothesis\tcorrect\n")
        for r in rows:
            f.write("\t".join(r) + "\n")

    accuracy = correct / total if total else 0
    print(f"\nwav2vec2: {correct}/{total} correct ({100*accuracy:.1f}%)")
    print(f"Results written to {out_path}")


if __name__ == "__main__":
    main()
