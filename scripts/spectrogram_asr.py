#!/usr/bin/env python3
"""
Continuous ASR spectrogram — live rolling spectrogram with VAD-driven
speech segment recognition and phoneme annotation.

Usage:
  .venv/bin/python3 scripts/spectrogram_asr.py
  .venv/bin/python3 scripts/spectrogram_asr.py --engine julius --grammar NWL23·A
"""
import argparse
import collections
import json
import os
import queue
import re
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, field

import numpy as np
import tkinter as tk
from tkinter import ttk

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR   = os.path.dirname(SCRIPT_DIR)
DATA_DIR   = os.path.join(REPO_DIR, "data")
MODELS_DIR = os.path.join(REPO_DIR, "models")
JULIUS_DIR = os.path.join(REPO_DIR, "julius")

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
LEXICA_DIR   = os.path.join(DATA_DIR, "lexica")
GRAMMARS_DIR = os.path.join(JULIUS_DIR, "grammars")

# ── Audio constants ─────────────────────────────────────────
SR            = 16000
DISPLAY_SECS  = 8
DISPLAY_SAMP  = SR * DISPLAY_SECS
FRAME_SAMP    = 160          # 10 ms VAD frame
MAX_SEG_SAMP  = SR * 6       # 6 s max utterance

# ── VAD tuning ──────────────────────────────────────────────
SPEECH_ON_FRAMES  = 4        # consecutive speech frames to enter speech state
SILENCE_OFF_FRAMES = 50      # consecutive silence frames to end segment (500 ms)
PRE_ROLL_FRAMES   = 20       # frames of pre-roll prepended to each segment

# ── Spectrogram ─────────────────────────────────────────────
NFFT       = 512
HOP        = 128
REFRESH_MS = 80              # spectrogram redraw interval


# ─────────────────────────────────────────────────────────────
# Data helpers
# ─────────────────────────────────────────────────────────────

def load_pron() -> dict[str, list[str]]:
    pron: dict[str, list[str]] = {}
    for path in PRON_SOURCES:
        if not os.path.exists(path):
            continue
        is_cmu = "cmudict" in path
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith(";"):
                    continue
                parts = line.split()
                if len(parts) < 2:
                    continue
                w = parts[0].upper()
                if is_cmu and "(" in w:
                    w = w[: w.index("(")]
                if w not in pron:
                    pron[w] = [re.sub(r"\d$", "", p).lower() for p in parts[1:]]
    return pron


def load_lexicon(name: str) -> set[str]:
    path = os.path.join(LEXICA_DIR, f"{name}.txt")
    if not os.path.exists(path):
        return set()
    with open(path) as f:
        return {ln.strip().upper() for ln in f if ln.strip()}


def find_prebuilt_grammars() -> dict[str, str]:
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
                    result[f"{lex}·{letter}"] = prefix
    return result


# ─────────────────────────────────────────────────────────────
# VAD
# ─────────────────────────────────────────────────────────────

class EnergyVAD:
    """Simple energy-based VAD with background tracking."""

    def __init__(self, threshold_factor: float = 4.0):
        self.threshold_factor = threshold_factor
        self._bg = 0.002
        self._in_speech = False
        self._speech_frames  = 0
        self._silence_frames = 0
        self._pre_roll: collections.deque = collections.deque(
            maxlen=FRAME_SAMP * PRE_ROLL_FRAMES)
        self._seg: list[np.ndarray] = []

    @property
    def in_speech(self) -> bool:
        return self._in_speech

    def process(self, frame: np.ndarray) -> np.ndarray | None:
        """
        Feed one FRAME_SAMP-length int16 frame.
        Returns a completed segment (int16 array) or None.
        """
        rms = float(np.sqrt(np.mean(frame.astype(np.float64) ** 2))) / 32768.0
        is_speech = rms > self._bg * self.threshold_factor

        if not self._in_speech:
            self._bg = 0.995 * self._bg + 0.005 * rms
            self._pre_roll.extend(frame)
            if is_speech:
                self._speech_frames += 1
                if self._speech_frames >= SPEECH_ON_FRAMES:
                    self._in_speech   = True
                    self._silence_frames = 0
                    self._seg = [np.array(self._pre_roll, dtype=np.int16)]
            else:
                self._speech_frames = 0
        else:
            self._seg.append(frame.copy())
            total = sum(len(s) for s in self._seg)
            if not is_speech:
                self._silence_frames += 1
                if (self._silence_frames >= SILENCE_OFF_FRAMES
                        or total >= MAX_SEG_SAMP):
                    seg = np.concatenate(self._seg)[:MAX_SEG_SAMP]
                    self._in_speech = False
                    self._speech_frames  = 0
                    self._silence_frames = 0
                    self._seg = []
                    self._pre_roll.clear()
                    return seg.astype(np.int16)
            else:
                self._silence_frames = 0

        return None

    def reset(self):
        self._in_speech      = False
        self._speech_frames  = 0
        self._silence_frames = 0
        self._seg            = []
        self._pre_roll.clear()


# ─────────────────────────────────────────────────────────────
# Segment annotation
# ─────────────────────────────────────────────────────────────

@dataclass
class Annotation:
    start_abs:   int                                    # absolute sample index (from capture start)
    end_abs:     int
    word:        str                                    # normalised uppercase word
    raw:         str                                    # raw engine output
    phones:      list[str]                             # Arpabet phones (lowercase)
    valid:       bool | None                           # in lexicon?
    engine:      str
    phone_times: list[tuple[float, float, str]] | None = None  # (start_sec, end_sec, phone) from -palign


# ─────────────────────────────────────────────────────────────
# Recognition helpers
# ─────────────────────────────────────────────────────────────

_vosk_cache: dict[str, object] = {}


def _recognise_vosk(audio: np.ndarray, model_dir: str) -> str:
    import vosk, wave, io
    if model_dir not in _vosk_cache:
        _vosk_cache[model_dir] = vosk.Model(model_dir)
    rec = vosk.KaldiRecognizer(_vosk_cache[model_dir], SR)
    chunk = audio.tobytes()
    rec.AcceptWaveform(chunk)
    return json.loads(rec.FinalResult()).get("text", "")


_JULIUS_ALIGN_RE = re.compile(r"^\s*\[\s*(\d+)\s+(\d+)\s*\]\s+[-\d.eE+]+\s+(\S+)")
_JULIUS_FRAME_SEC = 0.01   # TARGETRATE=100000 → 10 ms per frame

def _recognise_julius(
    audio: np.ndarray, gram_prefix: str
) -> tuple[str, list[tuple[float, float, str]] | None]:
    """
    Run Julius with -palign.  Returns (word, phone_times) where
    phone_times is [(start_sec, end_sec, phone), ...] or None on failure.
    Silence phones ("sil", "sp", "silB", "silE") at utterance boundaries
    are excluded from phone_times.
    """
    import soundfile as sf, subprocess as sp
    jconf = os.path.join(JULIUS_DIR, "scrabble.jconf")
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
        wav_path = tf.name
    filelist  = os.path.join(JULIUS_DIR, f"_live_{os.getpid()}.filelist")
    run_jconf = os.path.join(JULIUS_DIR, f"_live_{os.getpid()}.jconf")
    try:
        sf.write(wav_path, audio, SR, subtype="PCM_16")
        with open(filelist, "w") as f:
            f.write(os.path.abspath(wav_path) + "\n")
        with open(run_jconf, "w") as f:
            with open(jconf) as orig:
                for line in orig:
                    s = line.strip()
                    # Filter overridden / conflicting options.
                    # -spmodel sil is filtered because it causes "skippable sp
                    # should not appear at end of sentence" grammar purge when
                    # used with large prebuilt shards.
                    if s.startswith(("-gram ", "-input", "-filelist",
                                     "-n ", "-spmodel")):
                        continue
                    f.write(line)
            f.write(f"-gram {gram_prefix}\n")
            f.write(f"-input file\n")
            f.write(f"-filelist {filelist}\n")
            f.write("-n 1\n")
            f.write("-palign\n")
        result = sp.run(
            ["julius", "-C", run_jconf],
            capture_output=True, text=True, cwd=JULIUS_DIR,
        )
        output = result.stdout + "\n" + result.stderr

        # Parse top hypothesis
        word = ""
        for line in output.splitlines():
            if line.startswith("sentence1:"):
                word = re.sub(r"</?s>", "", line.split(":", 1)[1],
                              flags=re.IGNORECASE).strip()
                break

        # Parse phoneme alignment lines:  "  [  0   7] -5.12 sil"
        _SIL = {"sil", "sp", "silb", "sile"}
        phone_times: list[tuple[float, float, str]] = []
        for line in output.splitlines():
            m = _JULIUS_ALIGN_RE.match(line)
            if m:
                phone = m.group(3).lower()
                if phone in _SIL:
                    continue
                t_start = int(m.group(1)) * _JULIUS_FRAME_SEC
                t_end   = (int(m.group(2)) + 1) * _JULIUS_FRAME_SEC
                phone_times.append((t_start, t_end, phone))

        return word, phone_times if phone_times else None
    finally:
        for p in (wav_path, filelist, run_jconf):
            try: os.unlink(p)
            except OSError: pass


# ─────────────────────────────────────────────────────────────
# Spectrogram computation
# ─────────────────────────────────────────────────────────────

def stft_db(audio: np.ndarray) -> np.ndarray:
    """Return log-power spectrogram (freq × time) from int16 audio."""
    if len(audio) < NFFT:
        return np.full((NFFT // 2 + 1, 1), -80.0)
    sig   = audio.astype(np.float32) / 32768.0
    win   = np.hanning(NFFT).astype(np.float32)
    cols  = (len(sig) - NFFT) // HOP
    S     = np.empty((NFFT // 2 + 1, cols), dtype=np.float32)
    for i in range(cols):
        frame  = sig[i * HOP: i * HOP + NFFT] * win
        S[:, i] = np.abs(np.fft.rfft(frame)).astype(np.float32)
    return 20.0 * np.log10(S + 1e-7)


# ─────────────────────────────────────────────────────────────
# Main application
# ─────────────────────────────────────────────────────────────

class SpectrogramASR(tk.Tk):

    def __init__(self, args):
        super().__init__()
        self.title("Continuous ASR Spectrogram")
        self.geometry("1000x620")
        self.resizable(True, True)

        self._args          = args
        self._pron:  dict   = {}
        self._lex:   set    = set()
        self._prebuilt      = find_prebuilt_grammars()

        # Audio state
        self._rolling: collections.deque = collections.deque(
            maxlen=DISPLAY_SAMP)
        self._abs_sample   = 0        # total samples captured so far
        self._vad          = EnergyVAD()
        self._annotations: list[Annotation] = []
        self._ann_lock     = threading.Lock()

        # Queues
        self._seg_q:  queue.Queue = queue.Queue()   # audio segments → recogniser
        self._result_q: queue.Queue = queue.Queue() # annotations → UI

        self._running = False
        self._stream  = None

        self._build_ui()

        # Load data in background
        threading.Thread(target=self._load_data, daemon=True).start()

        # Start recognition worker
        threading.Thread(target=self._recognition_worker, daemon=True).start()

        self.after(REFRESH_MS, self._redraw)

    # ── UI ────────────────────────────────────────────────────

    def _build_ui(self):
        # ── Controls ──
        ctrl = ttk.Frame(self)
        ctrl.pack(fill="x", padx=8, pady=(6, 2))

        # Engine
        ttk.Label(ctrl, text="Engine:").pack(side="left")
        self.engine_var = tk.StringVar(value="vosk")
        for eng in ("vosk", "julius"):
            ttk.Radiobutton(ctrl, text=eng.capitalize(), variable=self.engine_var,
                            value=eng, command=self._on_engine_change).pack(
                                side="left", padx=3)

        ttk.Separator(ctrl, orient="vertical").pack(side="left", fill="y", padx=6)
        ttk.Label(ctrl, text="Model:").pack(side="left")
        vosk_opts = [d for d in ("vosk-small-en", "vosk-en", "vosk-large-en")
                     if os.path.isdir(os.path.join(MODELS_DIR, d))]
        self.model_var = tk.StringVar(value=vosk_opts[0] if vosk_opts else "")
        self.model_cb  = ttk.Combobox(ctrl, textvariable=self.model_var,
                                       width=20, values=vosk_opts)
        self.model_cb.pack(side="left", padx=4)

        ttk.Separator(ctrl, orient="vertical").pack(side="left", fill="y", padx=6)
        ttk.Label(ctrl, text="Lexicon:").pack(side="left")
        self.lex_var = tk.StringVar(value="NWL23")
        ttk.Combobox(ctrl, textvariable=self.lex_var, width=8,
                     values=["NWL23","NWL20","CSW24","CSW21","TWL06","None"],
                     ).pack(side="left", padx=4)

        ttk.Separator(ctrl, orient="vertical").pack(side="left", fill="y", padx=6)

        # VAD sensitivity
        ttk.Label(ctrl, text="VAD:").pack(side="left")
        self.vad_var = tk.DoubleVar(value=4.0)
        ttk.Scale(ctrl, variable=self.vad_var, from_=1.5, to=12.0,
                  orient="horizontal", length=100,
                  command=lambda v: setattr(self._vad, "threshold_factor",
                                            float(v))).pack(side="left", padx=4)
        ttk.Label(ctrl, text="sensitivity").pack(side="left")

        # ── Start/stop button ──
        btn_row = ttk.Frame(self)
        btn_row.pack(fill="x", padx=8, pady=2)

        self.start_btn = tk.Label(
            btn_row, text="▶  START", font=("Helvetica", 14, "bold"),
            bg="#226622", fg="white", relief="raised", padx=16, pady=8,
            cursor="hand2",
        )
        self.start_btn.pack(side="left")
        self.start_btn.bind("<Button-1>", self._toggle)

        self.status_var = tk.StringVar(value="Ready — press Start")
        ttk.Label(btn_row, textvariable=self.status_var,
                  font=("Helvetica", 11)).pack(side="left", padx=16)

        self.seg_count_var = tk.StringVar(value="")
        ttk.Label(btn_row, textvariable=self.seg_count_var,
                  font=("Courier", 11), foreground="#888888").pack(
                      side="right", padx=8)

        # ── Spectrogram (matplotlib) ──
        fig = Figure(figsize=(10, 4), facecolor="#111111")
        self._ax  = fig.add_axes([0.05, 0.12, 0.93, 0.82])
        self._ax.set_facecolor("#111111")
        self._ax.tick_params(colors="white")
        for spine in self._ax.spines.values():
            spine.set_edgecolor("#444444")

        self._img = self._ax.imshow(
            np.full((NFFT // 2 + 1, 100), -80.0),
            aspect="auto", origin="lower", cmap="inferno",
            vmin=-70, vmax=-20,
            extent=[0, DISPLAY_SECS, 0, SR / 2000],
        )
        self._ax.set_ylabel("kHz", color="white", fontsize=9)
        self._ax.set_xlabel("seconds", color="white", fontsize=9)
        self._ax.set_ylim(0, 4)
        self._ax.set_xlim(0, DISPLAY_SECS)

        # VAD indicator line
        self._vad_line = self._ax.axhline(
            y=0, color="#ff6600", linewidth=0, alpha=0)  # hidden until speech

        self._canvas = FigureCanvasTkAgg(fig, master=self)
        self._canvas.get_tk_widget().pack(fill="both", expand=True,
                                           padx=8, pady=4)
        self._fig = fig

        # ── Last word display ──
        last_row = ttk.Frame(self)
        last_row.pack(fill="x", padx=8, pady=(0, 6))
        self._last_word_var  = tk.StringVar(value="—")
        self._last_phone_var = tk.StringVar(value="")
        tk.Label(last_row, textvariable=self._last_word_var,
                 font=("Helvetica", 32, "bold"), anchor="w",
                 width=18).pack(side="left")
        tk.Label(last_row, textvariable=self._last_phone_var,
                 font=("Courier", 13), foreground="#aaaaaa",
                 anchor="w").pack(side="left", padx=12)

    def _on_engine_change(self):
        eng = self.engine_var.get()
        if eng == "vosk":
            opts = [d for d in ("vosk-small-en", "vosk-en", "vosk-large-en")
                    if os.path.isdir(os.path.join(MODELS_DIR, d))]
            self.model_cb.config(values=opts)
            self.model_var.set(opts[0] if opts else "")
        else:
            opts = list(self._prebuilt.keys())
            self.model_cb.config(values=opts)
            self.model_var.set(opts[0] if opts else "")

    # ── Data loading ──────────────────────────────────────────

    def _load_data(self):
        pron = load_pron()
        lex  = load_lexicon(self.lex_var.get())
        self._pron = pron
        self._lex  = lex
        self._result_q.put(("status",
                             f"Loaded {len(lex):,} words, {len(pron):,} pronunciations"))

    # ── Audio capture ─────────────────────────────────────────

    def _toggle(self, _event=None):
        if self._running:
            self._stop()
        else:
            self._start()

    def _start(self):
        import sounddevice as sd
        self._running = True
        self._vad.reset()
        self._abs_sample = 0
        with self._ann_lock:
            self._annotations.clear()
        self._rolling.clear()

        self.start_btn.config(text="■  STOP", bg="#882222")
        self.status_var.set("Listening…")

        def _audio_callback(indata, frames, time_info, status):
            chunk = indata[:, 0].copy()  # mono, float32
            pcm   = (chunk * 32767).astype(np.int16)
            self._rolling.extend(pcm)
            self._abs_sample += len(pcm)

            # VAD — process in 10 ms frames
            for i in range(0, len(pcm) - FRAME_SAMP + 1, FRAME_SAMP):
                seg = self._vad.process(pcm[i: i + FRAME_SAMP])
                if seg is not None:
                    end_abs   = self._abs_sample
                    start_abs = end_abs - len(seg)
                    self._seg_q.put((seg, start_abs, end_abs))

        self._stream = sd.InputStream(
            samplerate=SR, channels=1, dtype="float32",
            blocksize=FRAME_SAMP * 4,
            callback=_audio_callback,
        )
        self._stream.start()

    def _stop(self):
        self._running = False
        if self._stream:
            self._stream.stop()
            self._stream.close()
            self._stream = None
        self.start_btn.config(text="▶  START", bg="#226622")
        self.status_var.set("Stopped")

    # ── Recognition worker ────────────────────────────────────

    def _recognition_worker(self):
        seg_count = 0
        while True:
            try:
                seg, start_abs, end_abs = self._seg_q.get(timeout=0.5)
            except queue.Empty:
                continue

            engine = self.engine_var.get()
            model  = self.model_var.get()
            raw    = ""

            phone_times = None
            try:
                if engine == "vosk":
                    model_dir = os.path.join(MODELS_DIR, model)
                    if os.path.isdir(model_dir):
                        raw = _recognise_vosk(seg, model_dir)
                elif engine == "julius":
                    gram_prefix = self._prebuilt.get(model)
                    if gram_prefix:
                        raw, phone_times = _recognise_julius(seg, gram_prefix)
            except Exception as exc:
                self._result_q.put(("status", f"Recog error: {exc}"))
                continue

            word   = re.sub(r"[^a-z]", "", raw.lower()).upper()
            phones = self._pron.get(word, [])
            valid  = (word in self._lex) if (self._lex and word) else None

            ann = Annotation(
                start_abs=start_abs, end_abs=end_abs,
                word=word, raw=raw, phones=phones,
                valid=valid, engine=engine,
                phone_times=phone_times,
            )
            seg_count += 1
            self._result_q.put(("annotation", ann, seg_count))

    # ── UI update loop ────────────────────────────────────────

    def _redraw(self):
        # Drain result queue
        try:
            while True:
                item = self._result_q.get_nowait()
                if item[0] == "status":
                    self.status_var.set(item[1])
                elif item[0] == "annotation":
                    _, ann, n = item
                    with self._ann_lock:
                        self._annotations.append(ann)
                        # Prune annotations that have scrolled off
                        cutoff = self._abs_sample - DISPLAY_SAMP
                        self._annotations = [
                            a for a in self._annotations if a.end_abs > cutoff
                        ]
                    self.seg_count_var.set(f"{n} segments")
                    if ann.word:
                        self._last_word_var.set(ann.word)
                        valid_col = (
                            "#33cc33" if ann.valid is True else
                            "#dd3333" if ann.valid is False else
                            "#aaaaaa"
                        )
                        # update fg on last-word label
                        for w in self.winfo_children():
                            for c in w.winfo_children():
                                if isinstance(c, tk.Label) and \
                                        c.cget("textvariable") == str(
                                            self._last_word_var):
                                    c.config(fg=valid_col)
                                    break
                        phones_str = " ".join(
                            p.upper() for p in ann.phones) if ann.phones else "—"
                        self._last_phone_var.set(phones_str)
        except queue.Empty:
            pass

        # Redraw spectrogram
        if self._running or len(self._rolling) > 0:
            self._draw_spectrogram()

        self.after(REFRESH_MS, self._redraw)

    def _draw_spectrogram(self):
        audio = np.array(self._rolling, dtype=np.int16)
        if len(audio) == 0:
            self.after(REFRESH_MS, self._redraw)
            return

        # Pad left with silence if buffer not yet full
        if len(audio) < DISPLAY_SAMP:
            audio = np.concatenate([
                np.zeros(DISPLAY_SAMP - len(audio), dtype=np.int16), audio])

        S = stft_db(audio)

        # Update image
        self._img.set_data(S)
        self._img.set_extent([0, DISPLAY_SECS, 0, SR / 2000])

        # Clear previous text/patch annotations
        for artist in self._ax.texts + self._ax.patches:
            artist.remove()

        # VAD state indicator (orange tint on right edge when speaking)
        if self._vad.in_speech:
            self._ax.add_patch(Rectangle(
                (DISPLAY_SECS - 0.15, 0), 0.15, 4,
                color="#ff6600", alpha=0.4, transform=self._ax.transData,
            ))

        # Speech segment annotations
        buf_start = self._abs_sample - DISPLAY_SAMP
        with self._ann_lock:
            anns = list(self._annotations)

        for ann in anns:
            t_start = (ann.start_abs - buf_start) / SR
            t_end   = (ann.end_abs   - buf_start) / SR
            if t_end < 0 or t_start > DISPLAY_SECS:
                continue
            t_start = max(0.0, t_start)
            t_end   = min(DISPLAY_SECS, t_end)
            dur = max(t_end - t_start, 0.01)

            color = ("#33cc33" if ann.valid is True else
                     "#ff4444" if ann.valid is False else
                     "#aaaaaa")

            # Segment highlight
            self._ax.add_patch(Rectangle(
                (t_start, 0), dur, 4,
                linewidth=1, edgecolor=color, facecolor=color,
                alpha=0.12, transform=self._ax.transData,
            ))

            # Boundary lines
            self._ax.axvline(x=t_start, color=color, alpha=0.5,
                             linewidth=0.8, linestyle="--")
            self._ax.axvline(x=t_end, color=color, alpha=0.5,
                             linewidth=0.8, linestyle="--")

            # Word label
            if ann.word:
                self._ax.text(
                    t_start + dur / 2, 3.75,
                    ann.word,
                    color="white", fontsize=9, fontweight="bold",
                    ha="center", va="top",
                    bbox=dict(boxstyle="round,pad=0.2",
                              facecolor=color, alpha=0.75, linewidth=0),
                )

            # Phoneme labels — precise timing from -palign when available,
            # otherwise equally spaced within segment (approximate).
            if ann.phone_times:
                # phone_times are relative to segment start (in seconds)
                for (ph_s, ph_e, ph) in ann.phone_times:
                    abs_s = ann.start_abs + ph_s * SR
                    abs_e = ann.start_abs + ph_e * SR
                    t_ps  = (abs_s - buf_start) / SR
                    t_pe  = (abs_e - buf_start) / SR
                    if t_pe < 0 or t_ps > DISPLAY_SECS:
                        continue
                    t_ps = max(0.0, t_ps)
                    t_pe = min(DISPLAY_SECS, t_pe)
                    # Boundary tick
                    self._ax.plot([t_ps, t_ps], [0, 0.5],
                                  color="#44ddff", linewidth=0.8, alpha=0.7)
                    # Label at centre of phoneme span
                    self._ax.text(
                        (t_ps + t_pe) / 2, 0.15,
                        ph.upper(),
                        color="#44ddff", fontsize=6.5,
                        ha="center", va="bottom",
                    )
            elif ann.phones:
                n = len(ann.phones)
                for i, ph in enumerate(ann.phones):
                    t_ph = t_start + (i + 0.5) * dur / n
                    self._ax.text(
                        t_ph, 0.15,
                        ph.upper(),
                        color="#44ddff", fontsize=6.5,
                        ha="center", va="bottom",
                        rotation=0,
                    )
                # Phoneme boundary ticks
                for i in range(1, n):
                    t_tick = t_start + i * dur / n
                    self._ax.plot([t_tick, t_tick], [0, 0.5],
                                  color="#44ddff", linewidth=0.5, alpha=0.5)

        self._canvas.draw_idle()

    # ── Cleanup ───────────────────────────────────────────────

    def destroy(self):
        self._stop()
        super().destroy()


# ─────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────

def main():
    for pkg in ("sounddevice", "soundfile"):
        try:
            __import__(pkg)
        except ImportError:
            print(f"ERROR: pip install {pkg}", file=sys.stderr)
            sys.exit(1)

    app = SpectrogramASR(argparse.Namespace())
    app.mainloop()


if __name__ == "__main__":
    main()
