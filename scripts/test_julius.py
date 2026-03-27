#!/usr/bin/env python3
"""
Julius diagnostic test — generates synthetic WAV files and runs Julius,
showing full unfiltered output to diagnose recognition failures.

Usage:
  .venv/bin/python3 scripts/test_julius.py
  .venv/bin/python3 scripts/test_julius.py --record   # record from mic instead
"""
import argparse, os, subprocess, sys, tempfile, wave
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR   = os.path.dirname(SCRIPT_DIR)
JULIUS_DIR = os.path.join(REPO_DIR, "julius")
MODELS_DIR = os.path.join(REPO_DIR, "models")
SR = 16000

AM   = os.path.join(MODELS_DIR, "ENVR-v5.4.Gmm.Bin/ENVR-v5.3.am")
PHN  = os.path.join(MODELS_DIR, "ENVR-v5.4.Gmm.Bin/ENVR-v5.3.phn")
CONF = os.path.join(MODELS_DIR, "ENVR-v5.4.Gmm.Bin/wav_config")

TEST_WORDS = {
    "CAT":    ["k", "ae", "t"],
    "DOG":    ["d", "ao", "g"],
    "TEST":   ["t", "eh", "s", "t"],
    "HELLO":  ["hh", "ah", "l", "ow"],
}


def write_wav(path: str, audio: np.ndarray, sr: int = SR):
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(audio.astype(np.int16).tobytes())


def build_grammar(words: dict[str, list[str]], tmpdir: str) -> str:
    prefix = os.path.join(tmpdir, "test")
    with open(prefix + ".voca", "w") as f:
        f.write("% NS_B\n<s>\tsil\n\n")
        f.write("% NS_E\n</s>\tsil\n\n")
        f.write("% WORD\n")
        for word, phones in words.items():
            f.write(f"{word}\t{' '.join(phones)}\n")
    with open(prefix + ".grammar", "w") as f:
        f.write("S: NS_B WORD NS_E\n")
    subprocess.run(["mkdfa.pl", "test"], cwd=tmpdir,
                   capture_output=True)
    dfa = prefix + ".dfa"
    dfatmp = prefix + ".dfatmp"
    if not os.path.exists(dfa) and os.path.exists(dfatmp):
        subprocess.run(["dfa_minimize", dfatmp, "-o", dfa], capture_output=True)
    # Remove forward DFA — mkdfa.pl generates it with wrong content on macOS,
    # causing Julius 1st-pass forward search to reject all words.
    # Julius works correctly without it, using the backward DFA for both passes.
    fwd = prefix + ".dfa.forward"
    if os.path.exists(fwd):
        os.remove(fwd)
    return prefix


def run_julius(wav_path: str, gram_prefix: str, tmpdir: str,
               beams: tuple = (1500, 300)) -> str:
    filelist = os.path.join(tmpdir, "files.txt")
    jconf    = os.path.join(tmpdir, "run.jconf")
    with open(filelist, "w") as f:
        f.write(os.path.abspath(wav_path) + "\n")
    with open(jconf, "w") as f:
        f.write(f"-h {AM}\n")
        f.write(f"-hlist {PHN}\n")
        f.write(f"-htkconf {CONF}\n")
        f.write(f"-gram {gram_prefix}\n")
        f.write(f"-input file\n")
        f.write(f"-filelist {filelist}\n")
        f.write(f"-b {beams[0]} -b2 {beams[1]} -s 2000 -m 10000\n")
        f.write("-forcedict\n")
        f.write("-norealtime\n")
    result = subprocess.run(
        ["julius", "-C", jconf],
        capture_output=True, text=True, input="",
    )
    return result.stdout + result.stderr


def make_sine_wav(freq: float, duration: float, amplitude: float = 0.5) -> np.ndarray:
    """Sine wave with 50ms silence padding each side."""
    pad = np.zeros(int(SR * 0.05), dtype=np.float32)
    t   = np.linspace(0, duration, int(SR * duration), endpoint=False)
    sig = (np.sin(2 * np.pi * freq * t) * amplitude).astype(np.float32)
    return np.concatenate([pad, sig, pad])


def make_silence(duration: float = 1.0) -> np.ndarray:
    return np.zeros(int(SR * duration), dtype=np.float32)


def record_mic(duration: float = 2.0) -> np.ndarray:
    import sounddevice as sd
    print(f"  Recording {duration}s from default mic…  (speak now)")
    audio = sd.rec(int(duration * SR), samplerate=SR, channels=1,
                   dtype="float32", blocking=True)
    return audio[:, 0]


def run_test(label: str, audio: np.ndarray, gram_prefix: str, tmpdir: str,
             expected: str | None = None):
    wav = os.path.join(tmpdir, f"{label}.wav")
    write_wav(wav, (audio * 32767).astype(np.int16))
    rms = float(np.sqrt(np.mean(audio.astype(np.float64) ** 2)))
    dur = len(audio) / SR

    print(f"\n{'─'*60}")
    print(f"  Test: {label}  ({dur:.2f}s, RMS={rms:.4f})")
    if expected:
        print(f"  Expected: {expected}")

    output = run_julius(wav, gram_prefix, tmpdir)

    # Show key lines (filter out expected harmless forward-DFA-missing errors)
    key_lines = []
    for line in output.splitlines():
        if "dfa.forward" in line:
            continue
        if any(tag in line for tag in (
            "sentence", "pass1_best", "search fail", "files processed",
            "STAT: ###", "WARNING", "Error:", "score", "phseq",
        )):
            key_lines.append(line.strip())

    for line in key_lines:
        print(f"    {line}")

    hyp = ""
    for line in output.splitlines():
        if line.startswith("sentence1:"):
            hyp = line.split(":", 1)[1].strip()
    if hyp:
        clean = hyp.replace("<s>", "").replace("</s>", "").strip()
        match = "✓" if (expected and clean.upper() == expected.upper()) else "?"
        print(f"  → Hypothesis: {clean!r}  {match}")
    else:
        print(f"  → No hypothesis")
        if expected:
            print(f"  ── Full Julius output ──")
            for line in output.splitlines():
                print(f"    {line}")

    return hyp


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--record", action="store_true",
                        help="Record from mic for the final test")
    args = parser.parse_args()

    # Check model files
    for path, name in [(AM, "AM"), (PHN, "PHN"), (CONF, "wav_config")]:
        if not os.path.exists(path):
            print(f"ERROR: {name} not found: {path}")
            sys.exit(1)
    print("Model files: OK")

    with tempfile.TemporaryDirectory() as tmpdir:
        gram_prefix = build_grammar(TEST_WORDS, tmpdir)
        if not os.path.exists(gram_prefix + ".dfa"):
            print("ERROR: Grammar build failed")
            sys.exit(1)
        print(f"Grammar: {list(TEST_WORDS)} — OK")

        # ── Test 1: pure silence (should fail gracefully)
        run_test("silence_1s", make_silence(1.0), gram_prefix, tmpdir)

        # ── Test 2: 440 Hz tone (should fail but Julius should process it)
        run_test("tone_440hz", make_sine_wav(440, 0.5), gram_prefix, tmpdir)

        # ── Test 3: 880 Hz tone
        run_test("tone_880hz", make_sine_wav(880, 0.5), gram_prefix, tmpdir)

        # ── Test 4: white noise (random speech-like energy)
        rng = np.random.default_rng(42)
        noise = (rng.normal(0, 0.15, SR).astype(np.float32))
        run_test("whitenoise_1s", noise, gram_prefix, tmpdir)

        # ── Test 5: macOS TTS via say (real speech, even if synthetic)
        try:
            aiff = os.path.join(tmpdir, "say_cat.aiff")
            wav  = os.path.join(tmpdir, "say_cat_16k.wav")
            subprocess.run(["say", "-o", aiff, "cat"], check=True,
                           capture_output=True)
            # Resample to 16 kHz PCM via ffmpeg (avoids scipy/librosa dependency)
            subprocess.run(
                ["ffmpeg", "-y", "-i", aiff, "-ar", "16000", "-ac", "1",
                 "-sample_fmt", "s16", wav],
                check=True, capture_output=True,
            )
            import wave as wv
            with wv.open(wav, "rb") as wf:
                data = np.frombuffer(wf.readframes(wf.getnframes()),
                                     dtype=np.int16).astype(np.float32) / 32768.0
            run_test("tts_cat", data, gram_prefix, tmpdir, expected="CAT")
        except Exception as e:
            print(f"\n  TTS test skipped: {e}")

        # ── Test 6: mic recording (optional)
        if args.record:
            try:
                audio = record_mic(2.0)
                run_test("mic_recording", audio, gram_prefix, tmpdir)
            except Exception as e:
                print(f"\n  Mic test failed: {e}")

    print(f"\n{'─'*60}")
    print("Done.")


if __name__ == "__main__":
    main()
