#!/usr/bin/env python3
"""
ASR Debugger — tkinter GUI for testing Vosk, Whisper, and Julius on Scrabble words.

Usage:
  .venv/bin/python3 scripts/asr_debugger.py
"""
import json
import os
import queue
import re
import subprocess
import sys
import tempfile
import threading
import time

import tkinter as tk
from tkinter import ttk, scrolledtext, font as tkfont

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR   = os.path.dirname(SCRIPT_DIR)
DATA_DIR   = os.path.join(REPO_DIR, "data")
MODELS_DIR = os.path.join(REPO_DIR, "models")
JULIUS_DIR = os.path.join(REPO_DIR, "julius")

LEXICA_DIR = os.path.join(DATA_DIR, "lexica")
PRON_SOURCES = [
    os.path.join(DATA_DIR, "wiktionary_arpabet.tsv"),
    os.path.join(DATA_DIR, "danielswolf_arpabet.tsv"),
    os.path.join(DATA_DIR, "oald_arpabet.tsv"),
    os.path.join(DATA_DIR, "mw_arpabet.tsv"),
    os.path.join(DATA_DIR, "cmudict", "cmudict.dict"),
    os.path.join(DATA_DIR, "cambridge_arpabet.tsv"),
    os.path.join(DATA_DIR, "espeak_arpabet.tsv"),
    os.path.join(DATA_DIR, "g2p_arpabet.tsv"),
]

SAMPLE_RATE    = 16000
MAX_RECORD_SEC = 8
N_BEST         = 5

VOSK_MODELS = {
    "vosk-small-en": os.path.join(MODELS_DIR, "vosk-small-en"),
    "vosk-en":       os.path.join(MODELS_DIR, "vosk-en"),
    "vosk-large-en": os.path.join(MODELS_DIR, "vosk-large-en"),
}
WHISPER_MODELS = {
    "tiny.en":  os.path.join(MODELS_DIR, "ggml-tiny.en.bin"),
    "base.en":  os.path.join(MODELS_DIR, "ggml-base.en.bin"),
}
GRAMMARS_DIR = os.path.join(JULIUS_DIR, "grammars")


def find_prebuilt_grammars() -> dict[str, str]:
    """
    Scan julius/grammars/{LEXICON}/{LETTER}.dfa and return
    {display_label: grammar_prefix_path} for all built shards.
    """
    result: dict[str, str] = {}
    if not os.path.isdir(GRAMMARS_DIR):
        return result
    for lex in sorted(os.listdir(GRAMMARS_DIR)):
        lex_dir = os.path.join(GRAMMARS_DIR, lex)
        if not os.path.isdir(lex_dir):
            continue
        for fname in sorted(os.listdir(lex_dir)):
            if fname.endswith(".dfa") and not fname.endswith(".forward.dfa"):
                letter = fname[:-4]
                prefix = os.path.join(lex_dir, letter)
                if os.path.exists(prefix + ".dict"):
                    result[f"{lex} · {letter}"] = prefix
    return result

# ─────────────────────────────────────────────────────────────
# Data helpers
# ─────────────────────────────────────────────────────────────

def load_lexicon(name: str) -> set[str]:
    path = os.path.join(LEXICA_DIR, f"{name}.txt")
    if not os.path.exists(path):
        return set()
    words: set[str] = set()
    with open(path) as f:
        for line in f:
            w = line.strip().upper()
            if w:
                words.add(w)
    return words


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


def normalise(text: str) -> str:
    return re.sub(r"[^a-z]", "", text.lower().strip())


def clean_julius(text: str) -> str:
    return re.sub(r"</?s>", "", text, flags=re.IGNORECASE).strip()


# ─────────────────────────────────────────────────────────────
# ASR helpers — all return (top_hyp: str, candidates: list[str])
# ─────────────────────────────────────────────────────────────

_vosk_cache: dict[str, object] = {}


def run_vosk(wav_path: str, model_dir: str) -> tuple[str, list[str]]:
    import vosk
    import wave

    if model_dir not in _vosk_cache:
        _vosk_cache[model_dir] = vosk.Model(model_dir)
    rec = vosk.KaldiRecognizer(_vosk_cache[model_dir], SAMPLE_RATE)
    rec.SetMaxAlternatives(N_BEST)
    with wave.open(wav_path, "rb") as wf:
        while True:
            data = wf.readframes(4000)
            if not data:
                break
            rec.AcceptWaveform(data)
    result = json.loads(rec.FinalResult())
    # With SetMaxAlternatives the JSON has "alternatives": [{"text":...}, ...]
    alts  = result.get("alternatives", [])
    texts = [a.get("text", "") for a in alts] if alts else [result.get("text", "")]
    return (texts[0] if texts else ""), texts


def run_whisper(wav_path: str, model_path: str) -> tuple[str, list[str]]:
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Whisper model not found: {model_path}")
    result = subprocess.run(
        ["whisper-cli", "-m", model_path, wav_path, "-np", "-l", "en",
         "--prompt", "A single English word:"],
        capture_output=True, text=True,
    )
    for line in result.stdout.splitlines():
        if line.startswith("["):
            hyp = line.split("]", 1)[-1].strip()
            return hyp, [hyp]
    return "", []


def build_julius_grammar(
    words: list[str],
    pron: dict[str, list[str]],
    tmpdir: str,
) -> tuple[str | None, list[str]]:
    covered: list[str] = []
    missing: list[str] = []
    for w in words:
        (covered if w.upper() in pron else missing).append(w.upper())

    if not covered:
        return None, missing

    prefix = os.path.join(tmpdir, "live")

    with open(prefix + ".voca", "w") as f:
        f.write("% NS_B\n<s>\tsil\n\n")
        f.write("% NS_E\n</s>\tsil\n\n")
        f.write("% WORD\n")
        for w in sorted(set(covered)):
            f.write(f"{w}\t{' '.join(pron[w])}\n")

    with open(prefix + ".grammar", "w") as f:
        f.write("S: NS_B WORD NS_E\n")

    subprocess.run(["mkdfa.pl", "live"], cwd=tmpdir, capture_output=True, text=True)

    dfatmp = prefix + ".dfatmp"
    dfa    = prefix + ".dfa"
    if not os.path.exists(dfa) and os.path.exists(dfatmp):
        subprocess.run(["dfa_minimize", dfatmp, "-o", dfa], capture_output=True)

    # Remove forward DFA — mkdfa.pl on macOS generates it with the same content
    # as the backward DFA (cygpath bug), causing Julius 1st-pass forward search
    # to reject all words.  Julius works correctly without it.
    fwd = dfa + ".forward"
    if os.path.exists(fwd):
        os.remove(fwd)

    if not os.path.exists(dfa):
        return None, missing

    return prefix, missing


def run_julius(wav_path: str, gram_prefix: str, jconf_path: str) -> tuple[str, list[str]]:
    jconf_abs = os.path.abspath(jconf_path)
    wav_abs   = os.path.abspath(wav_path)

    # filelist and run.jconf must live in JULIUS_DIR so that relative paths
    # in scrabble.jconf (e.g. -htkconf ../models/...) resolve correctly.
    run_jconf = os.path.join(JULIUS_DIR, f"_run_{os.getpid()}.jconf")
    filelist  = os.path.join(JULIUS_DIR, f"_run_{os.getpid()}.filelist")

    with open(filelist, "w") as f:
        f.write(wav_abs + "\n")

    with open(run_jconf, "w") as f:
        with open(jconf_abs) as orig:
            for line in orig:
                s = line.strip()
                if s.startswith(("-gram ", "-input", "-filelist", "-n ",
                                     "-spmodel")):
                    continue
                f.write(line)
        f.write(f"-gram {gram_prefix}\n")
        f.write(f"-input file\n")
        f.write(f"-filelist {filelist}\n")
        f.write(f"-n {N_BEST}\n")

    try:
        result = subprocess.run(
            ["julius", "-C", run_jconf],
            capture_output=True, text=True, cwd=JULIUS_DIR,
        )
    finally:
        for f in (run_jconf, filelist):
            try:
                os.unlink(f)
            except OSError:
                pass

    # Julius may write sentence results to stdout or stderr depending on build
    candidates: list[str] = []
    for line in (result.stdout + "\n" + result.stderr).splitlines():
        if re.match(r"sentence\d+:", line):
            candidates.append(clean_julius(line.split(":", 1)[1].strip()))

    if not candidates:
        tail = "\n".join(
            ln for ln in (result.stdout + result.stderr).splitlines() if ln.strip()
        )[-400:]
        raise RuntimeError(f"Julius returned no hypothesis.\n{tail}")

    return (candidates[0] if candidates else ""), candidates


# ─────────────────────────────────────────────────────────────
# Main GUI
# ─────────────────────────────────────────────────────────────

class ASRDebugger(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("ASR Debugger")
        self.geometry("860x800")
        self.resizable(True, True)

        self._lexicon:  set[str]             = set()
        self._pron:     dict[str, list[str]] = {}
        self._julius_tmpdir:      tempfile.TemporaryDirectory | None = None
        self._julius_gram_prefix: str | None = None

        self._recording   = False
        self._rec_frames: list = []
        self._audio_data  = None
        self._rec_start   = 0.0

        self._rq: queue.Queue = queue.Queue()

        self._build_ui()
        self._load_data_async()
        self._start_mic_monitor()
        self.after(100, self._poll)

    # ── UI construction ───────────────────────────────────────

    def _build_ui(self):
        # ── Engine / model bar ──
        top = ttk.Frame(self)
        top.pack(fill="x", padx=8, pady=(6, 2))

        ttk.Label(top, text="Engine:").pack(side="left")
        self.engine_var = tk.StringVar(value="vosk")
        for eng in ("vosk", "whisper", "julius"):
            ttk.Radiobutton(top, text=eng.capitalize(), variable=self.engine_var,
                            value=eng, command=self._on_engine_change).pack(side="left", padx=3)

        ttk.Separator(top, orient="vertical").pack(side="left", fill="y", padx=8)
        ttk.Label(top, text="Model:").pack(side="left")
        self.model_var = tk.StringVar(value="vosk-small-en")
        self.model_cb  = ttk.Combobox(top, textvariable=self.model_var, width=18,
                                      values=list(VOSK_MODELS))
        self.model_cb.pack(side="left", padx=4)
        self.model_cb.bind("<<ComboboxSelected>>", self._on_model_change)

        ttk.Separator(top, orient="vertical").pack(side="left", fill="y", padx=8)
        ttk.Label(top, text="Lexicon:").pack(side="left")
        self.lex_var = tk.StringVar(value="NWL23")
        lex_cb = ttk.Combobox(top, textvariable=self.lex_var, width=8,
                               values=["NWL23", "NWL20", "CSW24", "CSW21", "TWL06", "None"])
        lex_cb.pack(side="left", padx=4)
        lex_cb.bind("<<ComboboxSelected>>", lambda _: self._reload_lexicon_async())

        # ── Hypothesis display ──
        hyp_frame = ttk.LabelFrame(self, text="Hypothesis")
        hyp_frame.pack(fill="x", padx=8, pady=4)

        big = tkfont.Font(family="Helvetica", size=72, weight="bold")
        self.hyp_var   = tk.StringVar(value="—")
        # No explicit fg — let the system theme (dark/light mode) choose the color
        self.hyp_label = tk.Label(hyp_frame, textvariable=self.hyp_var,
                                   font=big, height=2, anchor="center")
        self.hyp_label.pack(fill="x", padx=8, pady=4)

        # Valid indicator + pronunciation
        info = ttk.Frame(hyp_frame)
        info.pack(fill="x", padx=8, pady=(0, 4))
        self.valid_var = tk.StringVar(value="")
        self.valid_lbl = tk.Label(info, textvariable=self.valid_var,
                                   font=("Helvetica", 15, "bold"), width=20, anchor="w")
        self.valid_lbl.pack(side="left")
        self.pron_var  = tk.StringVar(value="")
        tk.Label(info, textvariable=self.pron_var,
                 font=("Helvetica", 13), anchor="w").pack(side="left", padx=12)

        # Top-N candidates
        self._cand_text = tk.Text(
            hyp_frame, height=4, font=("Courier", 12),
            state="disabled", relief="flat", cursor="arrow",
            borderwidth=0, highlightthickness=0,
        )
        self._cand_text.pack(fill="x", padx=16, pady=(0, 8))
        self._cand_text.tag_config("valid",   foreground="#33aa33")
        self._cand_text.tag_config("invalid", foreground="#dd4444")
        self._cand_text.tag_config("unk",     foreground="#888888")
        self._cand_text.tag_config("rank",    foreground="#888888")

        # ── Mic monitor row ──
        mic_row = ttk.Frame(self)
        mic_row.pack(fill="x", padx=8, pady=(2, 0))

        self.mic_status_var = tk.StringVar(value="Microphone: checking…")
        ttk.Label(mic_row, textvariable=self.mic_status_var,
                  font=("Helvetica", 10), foreground="#888888").pack(side="left")

        # Level meter canvas: 200 px wide, 12 px tall
        self._level_canvas = tk.Canvas(mic_row, width=200, height=12,
                                       bg="#222222", highlightthickness=1,
                                       highlightbackground="#555555")
        self._level_canvas.pack(side="left", padx=(8, 0))
        self._level_bar = self._level_canvas.create_rectangle(
            0, 0, 0, 12, fill="#44cc44", outline="")

        # ── Record button ──
        rec_row = ttk.Frame(self)
        rec_row.pack(fill="x", padx=8, pady=4)

        # tk.Label instead of tk.Button — macOS ignores bg/fg on native buttons
        self.rec_btn = tk.Label(
            rec_row, text="● HOLD TO RECORD",
            font=("Helvetica", 18, "bold"),
            bg="#cc3333", fg="white",
            relief="raised", padx=22, pady=14, cursor="hand2",
        )
        self.rec_btn.pack(side="left")
        self.rec_btn.bind("<ButtonPress-1>",   self._start_recording)
        self.rec_btn.bind("<ButtonRelease-1>", self._stop_recording)
        self.bind("<KeyPress-space>",   self._start_recording)
        self.bind("<KeyRelease-space>", self._stop_recording)

        self.status_var = tk.StringVar(value="Loading…")
        ttk.Label(rec_row, textvariable=self.status_var,
                  font=("Helvetica", 12)).pack(side="left", padx=16)

        self.timer_var = tk.StringVar(value="")
        ttk.Label(rec_row, textvariable=self.timer_var,
                  font=("Courier", 12), foreground="#888888").pack(side="right", padx=8)

        # ── History ──
        hist = ttk.LabelFrame(self, text="History")
        hist.pack(fill="both", expand=True, padx=8, pady=4)

        self.hist_text = scrolledtext.ScrolledText(
            hist, height=8, font=("Courier", 12), state="disabled",
        )
        self.hist_text.pack(fill="both", expand=True, padx=4, pady=4)
        self.hist_text.tag_config("valid",   foreground="#33aa33")
        self.hist_text.tag_config("invalid", foreground="#dd4444")
        self.hist_text.tag_config("unk",     foreground="#888888")

        ttk.Button(hist, text="Clear", command=self._clear_history).pack(
            side="right", padx=4, pady=2)

        # ── Julius vocabulary panel ──
        j_row = ttk.Frame(self)
        j_row.pack(fill="x", padx=8, pady=(0, 2))
        self._julius_panel_open = False
        self._julius_toggle_btn = ttk.Button(j_row, text="▶ Julius Vocabulary",
                                              command=self._toggle_julius_panel)
        self._julius_toggle_btn.pack(side="left")
        ttk.Button(j_row, text="Build Grammar",
                   command=self._build_julius_async).pack(side="left", padx=8)
        self.julius_status_var = tk.StringVar(value="No grammar built yet")
        ttk.Label(j_row, textvariable=self.julius_status_var,
                  font=("Helvetica", 10), foreground="#888888").pack(side="left")

        self._julius_frame = ttk.Frame(self)
        self.julius_text   = scrolledtext.ScrolledText(self._julius_frame, height=6,
                                                         font=("Courier", 11))
        self.julius_text.pack(fill="both", expand=True, padx=4, pady=4)
        self.julius_text.insert("1.0",
            "# Paste words here (one per line, case insensitive):\nCAT\nDOG\nBIRD\n")

    def _on_engine_change(self):
        eng = self.engine_var.get()
        if eng == "vosk":
            self.model_cb.config(values=list(VOSK_MODELS))
            self.model_var.set(next(iter(VOSK_MODELS)))
        elif eng == "whisper":
            self.model_cb.config(values=list(WHISPER_MODELS))
            self.model_var.set(next(iter(WHISPER_MODELS)))
        else:
            prebuilt = find_prebuilt_grammars()
            options  = ["Custom vocabulary"] + list(prebuilt)
            self.model_cb.config(values=options)
            self.model_var.set(options[0])
            self._update_julius_status(options[0])

    def _on_model_change(self, _event=None):
        if self.engine_var.get() == "julius":
            self._update_julius_status(self.model_var.get())

    def _update_julius_status(self, model_label: str):
        if model_label == "Custom vocabulary":
            if self._julius_gram_prefix:
                self.julius_status_var.set("Custom grammar ready")
            else:
                self.julius_status_var.set("No grammar built yet — enter words below and click Build Grammar")
        else:
            prebuilt = find_prebuilt_grammars()
            if model_label in prebuilt:
                self.julius_status_var.set(f"Prebuilt grammar ready — hold to record")
            else:
                self.julius_status_var.set(f"Grammar not found: {model_label}")

    def _toggle_julius_panel(self):
        if self._julius_panel_open:
            self._julius_frame.pack_forget()
            self._julius_toggle_btn.config(text="▶ Julius Vocabulary")
            self._julius_panel_open = False
        else:
            self._julius_frame.pack(fill="both", expand=False, padx=8, pady=(0, 4))
            self._julius_toggle_btn.config(text="▼ Julius Vocabulary")
            self._julius_panel_open = True

    # ── Mic monitor (single shared stream) ────────────────────

    def _start_mic_monitor(self):
        """
        One persistent InputStream does both metering and recording.
        The callback posts level updates continuously; when self._recording
        is True it also accumulates frames into self._rec_frames.
        """
        def _monitor():
            try:
                import sounddevice as sd
                import numpy as np
                dev = sd.query_devices(kind="input")
                name = dev.get("name", "unknown") if isinstance(dev, dict) else "unknown"
                self._rq.put(("mic_ok", name))

                def _cb(indata, frames, time_info, status):
                    chunk = indata[:, 0].copy()
                    rms = float(np.sqrt(np.mean(chunk.astype(np.float64) ** 2)))
                    self._rq.put(("level", rms))
                    if self._recording:
                        self._rec_frames.append((chunk * 32767).astype(np.int16))
                        if time.time() - self._rec_start >= MAX_RECORD_SEC:
                            self._recording = False

                with sd.InputStream(samplerate=SAMPLE_RATE, channels=1,
                                    dtype="float32", blocksize=1024,
                                    callback=_cb):
                    # Keep thread alive as long as the window is open
                    while not getattr(self, '_destroyed', False):
                        time.sleep(0.1)
            except Exception as exc:
                self._rq.put(("mic_err", str(exc)))

        threading.Thread(target=_monitor, daemon=True).start()

    # ── Data loading ──────────────────────────────────────────

    def _load_data_async(self):
        self.status_var.set("Loading pronunciations and lexicon…")
        def _work():
            pron = load_pronunciations()
            lex  = load_lexicon("NWL23")
            self._rq.put(("data_loaded", pron, lex))
        threading.Thread(target=_work, daemon=True).start()

    def _reload_lexicon_async(self):
        name = self.lex_var.get()
        def _work():
            lex = set() if name == "None" else load_lexicon(name)
            self._rq.put(("lex_loaded", name, lex))
        threading.Thread(target=_work, daemon=True).start()

    # ── Recording ─────────────────────────────────────────────

    def _start_recording(self, event=None):
        if self._recording:
            return

        self._rec_frames = []
        self._audio_data = None
        self._rec_start  = time.time()
        self._recording  = True

        self.rec_btn.config(bg="#ff6600", text="● RECORDING…  (release to stop)")
        self.status_var.set("Recording…")
        self._tick_timer()

    def _tick_timer(self):
        if self._recording:
            self.timer_var.set(f"{time.time() - self._rec_start:.1f}s")
            self.after(100, self._tick_timer)
        else:
            self.timer_var.set("")

    def _stop_recording(self, event=None):
        if not self._recording:
            return
        self._recording = False
        self.rec_btn.config(bg="#cc3333", text="● HOLD TO RECORD")
        self.status_var.set("Processing…")

        import numpy as np
        frames = self._rec_frames
        self._audio_data = np.concatenate(frames).astype(np.int16) if frames else None
        threading.Thread(target=self._transcribe, daemon=True).start()

    # ── Transcription ─────────────────────────────────────────

    def _transcribe(self):
        import soundfile as sf

        audio = self._audio_data
        if audio is None or len(audio) == 0:
            self._rq.put(("err", "No audio captured"))
            return

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
            wav_path = tf.name

        try:
            sf.write(wav_path, audio, SAMPLE_RATE, subtype="PCM_16")
            engine = self.engine_var.get()
            model  = self.model_var.get()

            if engine == "vosk":
                model_dir = VOSK_MODELS.get(model, os.path.join(MODELS_DIR, model))
                if not os.path.isdir(model_dir):
                    raise FileNotFoundError(f"Vosk model not found: {model_dir}")
                hyp, candidates = run_vosk(wav_path, model_dir)

            elif engine == "whisper":
                model_path = WHISPER_MODELS.get(
                    model, os.path.join(MODELS_DIR, f"ggml-{model}.bin"))
                hyp, candidates = run_whisper(wav_path, model_path)

            elif engine == "julius":
                gram_prefix = self._resolve_julius_grammar(model)
                hyp, candidates = run_julius(wav_path, gram_prefix,
                                             os.path.join(JULIUS_DIR, "scrabble.jconf"))
            else:
                hyp, candidates = "", []

            self._rq.put(("hyp", engine, model, hyp, candidates))

        except Exception as exc:
            self._rq.put(("err", str(exc)))
        finally:
            try:
                os.unlink(wav_path)
            except OSError:
                pass

    # ── Julius grammar resolution ─────────────────────────────

    def _resolve_julius_grammar(self, model_label: str) -> str:
        """Return an absolute grammar prefix for the given model dropdown value."""
        if model_label == "Custom vocabulary":
            if self._julius_gram_prefix is None:
                raise RuntimeError(
                    "No custom grammar built. "
                    "Open the vocabulary panel and click 'Build Grammar'.")
            return self._julius_gram_prefix

        # Prebuilt grammar selected from dropdown
        prebuilt = find_prebuilt_grammars()
        if model_label in prebuilt:
            return prebuilt[model_label]

        raise RuntimeError(f"Julius grammar not found: {model_label!r}")

    # ── Julius grammar build ──────────────────────────────────

    def _build_julius_async(self):
        raw   = self.julius_text.get("1.0", "end")
        words = [ln.strip().upper() for ln in raw.splitlines()
                 if ln.strip() and not ln.strip().startswith("#")]
        if not words:
            self.julius_status_var.set("No words entered")
            return

        self.julius_status_var.set(f"Building grammar for {len(words)} words…")

        def _build():
            try:
                if self._julius_tmpdir is not None:
                    try:
                        self._julius_tmpdir.cleanup()
                    except Exception:
                        pass
                self._julius_tmpdir = tempfile.TemporaryDirectory()
                prefix, missing = build_julius_grammar(
                    words, self._pron, self._julius_tmpdir.name)
                self._julius_gram_prefix = prefix
                self._rq.put(("julius_built", len(words), len(missing),
                               missing[:5], prefix is not None))
            except Exception as exc:
                self._rq.put(("err", str(exc)))

        threading.Thread(target=_build, daemon=True).start()

    # ── Result polling ────────────────────────────────────────

    def _poll(self):
        try:
            while True:
                self._handle(self._rq.get_nowait())
        except queue.Empty:
            pass
        self.after(100, self._poll)

    def _handle(self, item):
        kind = item[0]

        if kind == "mic_ok":
            self.mic_status_var.set(f"Microphone: {item[1]}")

        elif kind == "mic_err":
            self.mic_status_var.set(f"Microphone ERROR: {item[1]}")
            self._level_canvas.config(bg="#440000")

        elif kind == "level":
            # Map RMS (0–1, practical range 0–0.3) to 200px bar
            rms = item[1]
            w   = min(200, int(rms * 200 / 0.15))
            col = "#ff4444" if rms > 0.15 else "#44cc44" if rms > 0.005 else "#226622"
            self._level_canvas.coords(self._level_bar, 0, 0, w, 12)
            self._level_canvas.itemconfig(self._level_bar, fill=col)

        elif kind == "data_loaded":
            _, pron, lex = item
            self._pron    = pron
            self._lexicon = lex
            self.status_var.set(
                f"Ready — {len(lex):,} words, {len(pron):,} pronunciations. "
                "Hold button (or Space) to record."
            )

        elif kind == "lex_loaded":
            _, name, lex = item
            self._lexicon = lex
            self.status_var.set(f"Lexicon: {name} ({len(lex):,} words)")

        elif kind == "hyp":
            _, engine, model, hyp, candidates = item
            word = normalise(hyp).upper()
            self._show_hypothesis(word, engine, model, hyp, candidates)
            self.status_var.set(f"Done [{engine}/{model}]. Hold button to record again.")

        elif kind == "julius_built":
            _, n_words, n_missing, sample_missing, ok = item
            if ok:
                msg = f"Grammar ready ({n_words - n_missing}/{n_words} words covered)"
                if n_missing:
                    msg += f" — {n_missing} missing: {', '.join(sample_missing)}"
                    if n_missing > 5:
                        msg += "…"
            else:
                msg = "Grammar build failed (no pronunciations found?)"
            self.julius_status_var.set(msg)

        elif kind == "err":
            self.status_var.set(f"Error: {item[1]}")

    # ── Display helpers ───────────────────────────────────────

    def _word_tag(self, word: str) -> str:
        if not word or not self._lexicon:
            return "unk"
        return "valid" if word in self._lexicon else "invalid"

    def _show_hypothesis(self, word: str, engine: str, model: str,
                          raw_hyp: str, candidates: list[str]):
        self.hyp_var.set(word or "?")

        tag = self._word_tag(word)
        if tag == "valid":
            self.valid_var.set("✓  Valid")
            self.valid_lbl.config(fg="#33aa33")
        elif tag == "invalid":
            self.valid_var.set("✗  Not in lexicon")
            self.valid_lbl.config(fg="#dd4444")
        else:
            self.valid_var.set("(no lexicon)" if not self._lexicon else "")
            self.valid_lbl.config(fg="#888888")

        phones = self._pron.get(word, [])
        self.pron_var.set(" ".join(p.upper() for p in phones) if phones else "—")

        # Update candidates panel (entries 2–N_BEST)
        self._cand_text.config(state="normal")
        self._cand_text.delete("1.0", "end")
        for i, raw in enumerate(candidates[1:N_BEST], start=2):
            cword = normalise(raw).upper()
            ctag  = self._word_tag(cword)
            valid_mark = "✓" if ctag == "valid" else ("✗" if ctag == "invalid" else " ")
            cphones = self._pron.get(cword, [])
            pron_str = "  " + " ".join(p.upper() for p in cphones) if cphones else ""
            self._cand_text.insert("end", f"  {i}. ", "rank")
            self._cand_text.insert("end", f"{valid_mark} {cword:<20s}", ctag)
            self._cand_text.insert("end", pron_str + "\n", "unk")
        self._cand_text.config(state="disabled")

        self._append_history(word, engine, model, tag, raw_hyp, phones)

    def _append_history(self, word, engine, model, tag, raw_hyp, phones):
        self.hist_text.config(state="normal")
        ts   = time.strftime("%H:%M:%S")
        pron = " ".join(p.upper() for p in phones) if phones else "—"
        if tag == "valid":
            status = "✓ valid"
        elif tag == "invalid":
            status = f"✗  (raw: {raw_hyp.strip()!r})"
        else:
            status = f"(raw: {raw_hyp.strip()!r})"
        line = f"[{ts}]  {word:20s}  [{engine:<8s}]  {status:<32s}  {pron}\n"
        self.hist_text.insert("1.0", line, tag)
        self.hist_text.config(state="disabled")

    def _clear_history(self):
        self.hist_text.config(state="normal")
        self.hist_text.delete("1.0", "end")
        self.hist_text.config(state="disabled")

    # ── Cleanup ───────────────────────────────────────────────

    def destroy(self):
        self._destroyed = True
        if self._julius_tmpdir:
            try:
                self._julius_tmpdir.cleanup()
            except Exception:
                pass
        super().destroy()


# ─────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────

def main():
    missing_deps = []
    for pkg in ("sounddevice", "soundfile"):
        try:
            __import__(pkg)
        except ImportError:
            missing_deps.append(pkg)
    if missing_deps:
        print(
            f"WARNING: {', '.join(missing_deps)} not installed. "
            "Recording will be disabled.\n"
            f"  pip install {' '.join(missing_deps)}",
            file=sys.stderr,
        )

    app = ASRDebugger()
    app.mainloop()


if __name__ == "__main__":
    main()
