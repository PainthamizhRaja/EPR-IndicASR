import os
import sys
import gc
import re
import json
import time
import ctypes
import shutil
import tempfile
import threading
import traceback
import subprocess
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

APP_DIR = os.path.dirname(os.path.abspath(__file__))
GLOSSARY_PATH = os.path.join(APP_DIR, "glossary.txt")
AUTOSAVE_DIR = os.path.join(APP_DIR, "autosaves")
ERROR_LOG_PATH = os.path.join(APP_DIR, "error.log")
WINDOW_STATE_PATH = os.path.join(APP_DIR, "window_state.json")


class _NullStream:
    """Safe sink for stdout/stderr when launched via pythonw.exe without a console."""

    def write(self, data):
        return len(data) if data else 0

    def flush(self):
        pass

    def isatty(self):
        return False


if sys.stdout is None:
    sys.stdout = _NullStream()
if sys.stderr is None:
    sys.stderr = _NullStream()


def _log_error(context, exc):
    """Write unexpected errors to error.log so pythonw.exe failures are diagnosable."""
    try:
        stamp = time.strftime("%Y-%m-%d %H:%M:%S")
        with open(ERROR_LOG_PATH, "a", encoding="utf-8") as f:
            f.write(f"\n[{stamp}] {context}: {exc}\n")
            f.write(traceback.format_exc())
    except OSError:
        pass


# Enable crisp native HiDPI rendering and custom taskbar icon identity on Windows
try:
    ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("EPR.IndicASR.v1")
except Exception:
    pass
try:
    ctypes.windll.shcore.SetProcessDpiAwareness(1)
except Exception:
    try:
        ctypes.windll.user32.SetProcessDPIAware()
    except Exception:
        pass

CPU_THREADS = min(4, max(1, (os.cpu_count() or 4) // 2))

# Enforce strict 100% offline execution, quiet progress bars, and capped CPU threads BEFORE importing ML libs
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["TQDM_DISABLE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["OMP_NUM_THREADS"] = str(CPU_THREADS)
os.environ["MKL_NUM_THREADS"] = str(CPU_THREADS)
os.environ["OPENBLAS_NUM_THREADS"] = str(CPU_THREADS)
os.environ["NUMEXPR_NUM_THREADS"] = str(CPU_THREADS)
os.environ["VECLIB_MAXIMUM_THREADS"] = str(CPU_THREADS)

# Suppress visible console windows when running ffmpeg.exe on Windows
NO_WINDOW_FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0)

TS_PREFIX_RE = re.compile(r"^\[(\d{2}:\d{2}(?::\d{2})?)\]\s*")

INITIAL_FILE_TITLE = "No audio or video file selected yet"
INITIAL_FILE_META = "Supports MP4, MKV, MOV, WEBM, AVI, FLAC, M4A, MP3, WAV, OGG, OPUS"
INITIAL_STATUS = "Ready — Ctrl+Space: Play/Pause  •  ← / →: -3s / +3s  •  ↑ / ↓: Scroll Script  •  Ctrl+F: Find"

NLLB_LANG_CODES = {
    "Tamil (ta)": "tam_Taml",
    "English (en)": "eng_Latn",
    "Malayalam (ml)": "mal_Mlym",
    "Hindi (hi)": "hin_Deva",
}
NLLB_MODELS = (
    "facebook/nllb-200-distilled-1.3B",
    "facebook/nllb-200-distilled-600M",
)

# Lazily loaded ML modules so the desktop window opens instantaneously
np = None
torch = None
sf = None
AutoModel = None
AutoTokenizer = None
AutoModelForSeq2SeqLM = None
PreTrainedModel = None
_ML_IMPORT_LOCK = threading.Lock()
_ML_READY = False
_ORT_PATCHED = False


def _set_current_thread_below_normal():
    """Lower background worker scheduling priority on Windows so Tkinter stays responsive."""
    try:
        k32 = ctypes.windll.kernel32
        k32.GetCurrentThread.restype = ctypes.c_void_p
        k32.SetThreadPriority.argtypes = [ctypes.c_void_p, ctypes.c_int]
        k32.SetThreadPriority.restype = ctypes.c_int
        k32.SetThreadPriority(k32.GetCurrentThread(), -1)  # THREAD_PRIORITY_BELOW_NORMAL
    except Exception:
        pass


def _patch_onnxruntime_threads():
    """Cap ONNX Runtime threads and disable spin-waiting so IndicConformer never starves the GUI."""
    global _ORT_PATCHED
    if _ORT_PATCHED:
        return
    try:
        import onnxruntime as ort

        orig_session = ort.InferenceSession

        class _CappedInferenceSession(orig_session):
            def __init__(self, path_or_bytes, sess_options=None, *args, **kwargs):
                if sess_options is None:
                    sess_options = ort.SessionOptions()
                try:
                    if getattr(sess_options, "intra_op_num_threads", 0) == 0:
                        sess_options.intra_op_num_threads = CPU_THREADS
                    if getattr(sess_options, "inter_op_num_threads", 0) == 0:
                        sess_options.inter_op_num_threads = 1
                    sess_options.add_session_config_entry("session.intra_op.allow_spinning", "0")
                    sess_options.add_session_config_entry("session.inter_op.allow_spinning", "0")
                except Exception:
                    pass
                super().__init__(path_or_bytes, sess_options=sess_options, *args, **kwargs)

        ort.InferenceSession = _CappedInferenceSession
        _ORT_PATCHED = True
    except Exception:
        pass


def _ensure_ml_libs():
    """Thread-safe lazy import for NumPy, PyTorch, SoundFile, Transformers, and ONNX thread caps."""
    global np, torch, sf, AutoModel, AutoTokenizer, AutoModelForSeq2SeqLM, PreTrainedModel, _ML_READY
    if _ML_READY:
        return
    with _ML_IMPORT_LOCK:
        if _ML_READY:
            return
        import numpy as _np
        import torch as _torch
        import soundfile as _sf
        from transformers import (
            AutoModel as _AutoModel,
            AutoTokenizer as _AutoTokenizer,
            AutoModelForSeq2SeqLM as _AutoModelForSeq2SeqLM,
            PreTrainedModel as _PreTrainedModel,
        )

        _torch.set_num_threads(CPU_THREADS)
        try:
            _torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
        _patch_onnxruntime_threads()

        np = _np
        torch = _torch
        sf = _sf
        AutoModel = _AutoModel
        AutoTokenizer = _AutoTokenizer
        AutoModelForSeq2SeqLM = _AutoModelForSeq2SeqLM
        PreTrainedModel = _PreTrainedModel
        _ML_READY = True


def _to_windows_short_path(path):
    """Convert path to 8.3 short path when available so winmm.dll handles Unicode usernames safely."""
    try:
        k32 = ctypes.windll.kernel32
        k32.GetShortPathNameW.argtypes = [ctypes.c_wchar_p, ctypes.c_wchar_p, ctypes.c_uint]
        k32.GetShortPathNameW.restype = ctypes.c_uint
        buf = ctypes.create_unicode_buffer(512)
        res = k32.GetShortPathNameW(path, buf, 512)
        if 0 < res < 512:
            return buf.value
    except Exception:
        pass
    return path


def find_ffmpeg():
    """Locate FFmpeg binary in the app folder or system PATH."""
    candidates = [
        os.path.join(APP_DIR, "ffmpeg.exe"),
        os.path.join(APP_DIR, "ffmpeg"),
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    return shutil.which("ffmpeg")


def parse_timestamp_to_sec(raw_str):
    """Parse HH:MM:SS, MM:SS, or plain seconds into float seconds."""
    text = (raw_str or "").strip()
    if not text or text in ("0", "00:00", "00:00:00"):
        return 0.0
    parts = text.split(":")
    if len(parts) > 3:
        raise ValueError("Use HH:MM:SS or MM:SS format (for example, 02:00:00).")
    nums = [float(p.strip()) for p in parts]
    if any(n < 0 for n in nums):
        raise ValueError("Start time cannot be negative.")
    if len(nums) == 3:
        return nums[0] * 3600.0 + nums[1] * 60.0 + nums[2]
    if len(nums) == 2:
        return nums[0] * 60.0 + nums[1]
    return nums[0]


def format_clock(seconds):
    """Format seconds as MM:SS under 1 hour, or HH:MM:SS for 1+ hour files."""
    seconds = max(0, int(seconds))
    hours = seconds // 3600
    rem = seconds % 3600
    mins = rem // 60
    secs = rem % 60
    if hours > 0:
        return f"{hours:02d}:{mins:02d}:{secs:02d}"
    return f"{mins:02d}:{secs:02d}"


def format_srt_time(seconds):
    total_ms = max(0, int(round(max(0.0, seconds) * 1000)))
    hours = total_ms // 3_600_000
    rem = total_ms % 3_600_000
    mins = rem // 60_000
    rem = rem % 60_000
    secs = rem // 1000
    ms = rem % 1000
    return f"{hours:02d}:{mins:02d}:{secs:02d},{ms:03d}"


def build_continuous_chunks(audio, sr, speaker_turns=None, min_sec=4.0, max_sec=11.0):
    """
    Continuous timeline chunker tuned to IndicConformer-600M's 4.0-11.0 s sweet spot.
    Covers 100% of audio from sample 0 to the final sample, snapping cuts to speaker
    turns or lowest-energy breath pauses.
    """
    if getattr(audio, "ndim", 1) > 1:
        audio = np.mean(audio, axis=1).astype(np.float32)

    total_samples = len(audio)
    if total_samples == 0:
        return []

    min_samples = int(min_sec * sr)
    max_samples = int(max_sec * sr)
    spk_min_samples = int(2.5 * sr)
    target_samples = int(7.5 * sr)

    if total_samples <= max_samples:
        return [(0, total_samples)]

    frame_len = max(1, int(sr * 0.05))  # 50 ms frames
    num_frames = max(1, total_samples // frame_len)
    trimmed = audio[: num_frames * frame_len].reshape(num_frames, frame_len)
    rms = np.sqrt(np.mean(trimmed ** 2, axis=1))

    spk_boundaries = []
    if speaker_turns:
        pts = set()
        for t in speaker_turns:
            s = int(round(t["start"] * sr))
            e = int(round(t["end"] * sr))
            if 0 < s < total_samples:
                pts.add(s)
            if 0 < e < total_samples:
                pts.add(e)
        spk_boundaries = sorted(pts)

    segments = []
    cursor = 0

    while cursor < total_samples:
        if total_samples - cursor <= max_samples:
            segments.append((cursor, total_samples))
            break

        win_start = cursor + min_samples
        win_end = min(total_samples, cursor + max_samples)
        cut_sample = None

        # Snap to a speaker-change boundary if diarization is active
        if spk_boundaries:
            spk_low = cursor + spk_min_samples
            spk_cands = [p for p in spk_boundaries if spk_low <= p <= win_end]
            if spk_cands:
                ideal = cursor + target_samples
                cut_sample = min(spk_cands, key=lambda p: abs(p - ideal))

        # Otherwise cut at the quietest 50 ms energy pause inside [min_sec, max_sec]
        if cut_sample is None:
            s_frame = min(num_frames - 1, win_start // frame_len)
            e_frame = min(num_frames - 1, win_end // frame_len)
            if e_frame > s_frame:
                best_rel = int(np.argmin(rms[s_frame : e_frame + 1]))
                best_frame = s_frame + best_rel
                cut_sample = min(total_samples, best_frame * frame_len + (frame_len // 2))
            else:
                cut_sample = win_end

        if cut_sample <= cursor:
            cut_sample = win_end

        # Avoid stranding a tiny < 2.5 s clip at the very end of the recording
        if 0 < (total_samples - cut_sample) < int(2.5 * sr):
            cut_sample = total_samples

        segments.append((cursor, cut_sample))
        cursor = cut_sample

    return segments


def load_glossary_rules(path=GLOSSARY_PATH):
    """Load custom spelling corrections from glossary.txt (wrong = correct)."""
    rules = []
    if not os.path.exists(path):
        return rules
    try:
        with open(path, "r", encoding="utf-8") as f:
            for raw_line in f:
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                wrong, right = line.split("=", 1)
                wrong = wrong.strip()
                right = right.strip()
                if wrong:
                    rules.append((wrong, right))
    except OSError:
        return []
    rules.sort(key=lambda pair: len(pair[0]), reverse=True)
    return rules


def apply_glossary(text, rules):
    if not rules or not text:
        return text
    updated = text
    for wrong, right in rules:
        updated = updated.replace(wrong, right)
    return updated


def dedupe_boundary_words(prev_text, curr_text, max_overlap=3):
    """Remove repeated 1-3 boundary words caused by slight audio overlap between consecutive chunks."""
    if not prev_text or not curr_text:
        return curr_text

    prev_words = prev_text.split()
    curr_words = curr_text.split()
    if not prev_words or not curr_words:
        return curr_text

    def _norm(word):
        return re.sub(r"[^\w\u0B80-\u0BFF\u0D00-\u0D7F\u0900-\u097F]+", "", word).lower()

    prev_norm = [_norm(w) for w in prev_words]
    curr_norm = [_norm(w) for w in curr_words]

    max_k = min(max_overlap, len(prev_norm), len(curr_norm))
    for k in range(max_k, 0, -1):
        if prev_norm[-k:] == curr_norm[:k] and any(prev_norm[-k:]):
            return " ".join(curr_words[k:]).strip()

    return curr_text


def sanitize_punctuated_text(text):
    """
    Remove subword-split punctuation artifacts inside words while keeping valid
    word-end punctuation and decimal numbers (e.g., 3.5).
    """
    if not text:
        return text
    cleaned = re.sub(r"(?<!\d)[.,?!।]+(?=[^\s\d.,?!।\"'”’)\]}])", "", text)
    cleaned = re.sub(r"([.,?!।])[.,?!।]+", r"\1", cleaned)
    cleaned = re.sub(r"\s+([.,?!।])", r"\1", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()
    return cleaned


def clean_repeated_phrases(text):
    """Collapse consecutive repeated phrases if a seq2seq decoder stutters."""
    if not text:
        return text
    cleaned = re.sub(r"\b(.{4,60}?)(?:\s+\1){2,}", r"\1", text, flags=re.IGNORECASE)
    cleaned = re.sub(r"([^.?!।]+[.?!।])\s*(?:\1\s*)+", r"\1 ", cleaned).strip()
    return cleaned


def build_translation_blocks(body_lines, merge_sentences=True, max_chars=220, max_lines=2):
    """
    Prepare transcript lines for NLLB-200 translation.
    When merge_sentences=True, pairs up to 2 consecutive lines (~220 chars) from
    the same speaker so NLLB-200 gets complete clause grammar without run-on loops.
    """
    line_re = re.compile(
        r"^(\[\d{2}:\d{2}(?::\d{2})?\]\s*)?((?:Speaker\s+\d+|Speaker\s+\?|[^:\n]{1,28}):\s*)?(.*)$"
    )
    parsed = []
    for raw_ln in body_lines:
        m = line_re.match(raw_ln)
        ts = (m.group(1) or "") if m else ""
        spk = (m.group(2) or "") if m else ""
        body = ((m.group(3) if m else raw_ln) or "").strip()
        parsed.append((ts, spk, body))

    if not merge_sentences:
        return [(ts + spk, body) for ts, spk, body in parsed if body or ts or spk]

    blocks = []
    cur_prefix = ""
    cur_spk_key = None
    cur_parts = []
    cur_len = 0

    def _flush():
        nonlocal cur_prefix, cur_spk_key, cur_parts, cur_len
        if cur_parts or cur_prefix:
            blocks.append((cur_prefix, " ".join(cur_parts).strip()))
        cur_prefix = ""
        cur_spk_key = None
        cur_parts = []
        cur_len = 0

    for ts, spk, body in parsed:
        if not body:
            continue
        spk_key = spk.strip()
        if cur_parts and (
            spk_key != cur_spk_key
            or len(cur_parts) >= max_lines
            or (cur_len + len(body)) > max_chars
        ):
            _flush()

        if not cur_parts:
            cur_prefix = ts + spk
            cur_spk_key = spk_key

        cur_parts.append(body)
        cur_len += len(body) + 1

        if body[-1] in ".?!।":
            _flush()

    _flush()
    return blocks


class HoverTooltip:
    """Single-instance floating tooltip shown below controls and clamped inside the app window."""

    _active_tip = None

    def __init__(self, widget, text, extra_widgets=()):
        self.widget = widget
        self.text = text
        self.tip_win = None
        self._hide_job = None
        for target in (widget,) + tuple(extra_widgets):
            target.bind("<Enter>", self._on_enter, add="+")
            target.bind("<Leave>", self._on_leave, add="+")
            target.bind("<ButtonPress>", self.hide, add="+")

    def _on_enter(self, event=None):
        if self._hide_job is not None:
            try:
                self.widget.after_cancel(self._hide_job)
            except Exception:
                pass
            self._hide_job = None
        self.show()

    def _on_leave(self, event=None):
        if self._hide_job is not None:
            try:
                self.widget.after_cancel(self._hide_job)
            except Exception:
                pass
        try:
            self._hide_job = self.widget.after(60, self._check_pointer_and_hide)
        except Exception:
            self.hide()

    def _check_pointer_and_hide(self):
        self._hide_job = None
        try:
            px, py = self.widget.winfo_pointerxy()
            wx = self.widget.winfo_rootx()
            wy = self.widget.winfo_rooty()
            ww = self.widget.winfo_width()
            wh = self.widget.winfo_height()
            if wx <= px <= wx + ww and wy <= py <= wy + wh:
                return
        except Exception:
            pass
        self.hide()

    def show(self, event=None):
        if not self.text:
            return
        if HoverTooltip._active_tip is not None and HoverTooltip._active_tip is not self:
            HoverTooltip._active_tip.hide()
        if self.tip_win is not None:
            return

        try:
            top = self.widget.winfo_toplevel()
            if not top.winfo_exists():
                return
        except Exception:
            return

        HoverTooltip._active_tip = self
        win_left = top.winfo_rootx() + 12
        win_right = top.winfo_rootx() + max(260, top.winfo_width()) - 12
        win_top = top.winfo_rooty() + 12
        win_bottom = top.winfo_rooty() + max(220, top.winfo_height()) - 12

        max_wrap = max(200, min(360, win_right - win_left - 20))

        self.tip_win = tw = tk.Toplevel(self.widget)
        tw.withdraw()
        tw.wm_overrideredirect(True)
        lbl = tk.Label(
            tw,
            text=self.text,
            background="#2b303b",
            foreground="#f8fafc",
            relief="solid",
            borderwidth=1,
            font=("Segoe UI", 9),
            justify="left",
            wraplength=max_wrap,
            padx=10,
            pady=5,
        )
        lbl.pack()
        tw.update_idletasks()

        tip_w = tw.winfo_reqwidth()
        tip_h = tw.winfo_reqheight()

        anchor_x = self.widget.winfo_rootx()
        anchor_y = self.widget.winfo_rooty()
        anchor_w = self.widget.winfo_width()
        anchor_h = self.widget.winfo_height()

        x = anchor_x + (anchor_w - tip_w) // 2
        x = max(win_left, min(x, win_right - tip_w))

        y = anchor_y + anchor_h + 6
        if y + tip_h > win_bottom:
            y = max(win_top, anchor_y - tip_h - 6)

        tw.wm_geometry(f"+{int(x)}+{int(y)}")
        tw.deiconify()

    def hide(self, event=None):
        if self._hide_job is not None:
            try:
                self.widget.after_cancel(self._hide_job)
            except Exception:
                pass
            self._hide_job = None
        if self.tip_win is not None:
            try:
                self.tip_win.destroy()
            except Exception:
                pass
            self.tip_win = None
        if HoverTooltip._active_tip is self:
            HoverTooltip._active_tip = None


class WindowsWavPlayer:
    """100% offline audio playback with exact millisecond seeking via Windows winmm.dll."""

    def __init__(self):
        self.alias = f"epr_snd_{os.getpid()}"
        self.is_open = False
        self.is_playing = False
        self.duration_ms = 0

        self.winmm = ctypes.windll.winmm
        self.mci_send = self.winmm.mciSendStringW
        self.mci_send.argtypes = [ctypes.c_wchar_p, ctypes.c_wchar_p, ctypes.c_uint, ctypes.c_void_p]
        self.mci_send.restype = ctypes.c_uint

    def _cmd(self, command):
        buf = ctypes.create_unicode_buffer(512)
        err = self.mci_send(command, buf, 511, None)
        return err, buf.value

    def load(self, wav_path):
        self.close()
        safe_path = _to_windows_short_path(wav_path)
        err, _ = self._cmd(f'open "{safe_path}" type waveaudio alias {self.alias}')
        if err != 0:
            raise RuntimeError(f"Audio player could not open WAV file (MCI error {err}).")
        self._cmd(f"set {self.alias} time format milliseconds")
        _, length_str = self._cmd(f"status {self.alias} length")
        self.duration_ms = int(length_str) if length_str.isdigit() else 0
        self.is_open = True
        self.is_playing = False

    def play(self, start_ms=None):
        if not self.is_open:
            return
        if start_ms is not None:
            clamped = max(0, min(int(start_ms), max(0, self.duration_ms - 50)))
            self._cmd(f"stop {self.alias}")
            self._cmd(f"seek {self.alias} to {clamped}")
            self._cmd(f"play {self.alias}")
        else:
            pos = self.get_position_ms()
            if pos >= max(0, self.duration_ms - 50):
                self._cmd(f"stop {self.alias}")
                self._cmd(f"seek {self.alias} to 0")
            self._cmd(f"play {self.alias}")
        self.is_playing = True

    def pause(self):
        if self.is_open:
            self._cmd(f"pause {self.alias}")
            self.is_playing = False

    def stop(self):
        if self.is_open:
            self._cmd(f"stop {self.alias}")
            self._cmd(f"seek {self.alias} to start")
            self.is_playing = False

    def seek_to(self, target_ms):
        if self.is_open:
            clamped = max(0, min(int(target_ms), max(0, self.duration_ms - 50)))
            was_playing = self.is_playing
            self._cmd(f"stop {self.alias}")
            self._cmd(f"seek {self.alias} to {clamped}")
            if was_playing:
                self._cmd(f"play {self.alias}")

    def get_position_ms(self):
        if not self.is_open:
            return 0
        _, pos_str = self._cmd(f"status {self.alias} position")
        return int(pos_str) if pos_str.isdigit() else 0

    def get_mode(self):
        if not self.is_open:
            return "stopped"
        _, mode_str = self._cmd(f"status {self.alias} mode")
        return mode_str.strip().lower()

    def close(self):
        if self.is_open:
            self._cmd(f"stop {self.alias}")
            self._cmd(f"close {self.alias}")
            self.is_open = False
            self.is_playing = False
            self.duration_ms = 0


class EPRIndicASRApp:
    def __init__(self, root):
        self.root = root
        self._closed = False
        self._poll_job = None
        self._progress_busy = False
        self._model_lock = threading.Lock()
        self._translate_dlg = None
        self._normal_geom = [1060, 770, None, None]

        self.root.withdraw()
        self.root.title("EPR-IndicASR Software — 100% Offline Audio/Video Transcriber & Translator")
        self.root.minsize(500, 560)
        self._app_icon_img = None
        self._apply_window_icon(self.root)

        # High-contrast dark palette
        self.bg_main = "#0f1115"
        self.bg_card = "#181b20"
        self.bg_input = "#20242c"
        self.border_card = "#2b303b"
        self.bg_highlight = "#364fc7"
        self.fg_text = "#f8fafc"
        self.fg_muted = "#a3acb9"
        self.accent = "#4c6ef5"
        self.accent_hover = "#3b5bdb"
        self.success_green = "#2f9e44"
        self.danger = "#e03131"
        self.danger_hover = "#c92a2a"
        self.combo_bg = "#343b48"
        self.combo_hover = "#3f4756"

        self.root.configure(bg=self.bg_main)
        self.media_path = ""
        self.playback_wav = ""
        self.playback_wav_meta = None  # (media_path, start_offset, boost_quiet)
        self._wav_counter = 0
        self._temp_wavs = []
        self._prep_token = 0
        self.autosave_path = ""
        self.start_offset_sec = 0.0

        # Lazily loaded local AI models (unloaded automatically when switching tasks to keep RAM low)
        self.indic_model = None
        self.en_model = None
        self.punct_model = None
        self.trans_model = None
        self.trans_model_id = None

        self.is_running = False
        self.is_extracting = False
        self.is_saving_audio = False
        self.stop_requested = False

        self.player = WindowsWavPlayer()
        self.segments = []
        self._seg_counter = 0
        self.active_line_num = -1
        self.is_seeking = False
        self._ctrl_layout_mode = None
        self._player_layout_mode = None
        self._export_layout_mode = None
        self.find_bar_visible = False

        self._setup_styles()
        self._build_ui()
        self._restore_window_geometry()
        self.root.bind("<Configure>", self._on_root_configure)
        self._bind_shortcuts()
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        self._poll_audio()
        # Pre-warm ML libraries quietly in the background after the window is visible
        self.root.after(300, self._start_ml_prewarm)

    def _load_saved_window_state(self):
        if not os.path.exists(WINDOW_STATE_PATH):
            return None
        try:
            with open(WINDOW_STATE_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                return data
        except Exception:
            pass
        return None

    def _save_window_state(self):
        try:
            state = self.root.state()
            is_zoomed = state == "zoomed"
            if state == "normal" and self.root.winfo_ismapped():
                w = self.root.winfo_width()
                h = self.root.winfo_height()
                x = self.root.winfo_x()
                y = self.root.winfo_y()
                if w >= 480 and h >= 500:
                    self._normal_geom = [w, h, x, y]

            w, h, x, y = self._normal_geom
            payload = {
                "width": int(w),
                "height": int(h),
                "x": int(x) if x is not None else None,
                "y": int(y) if y is not None else None,
                "maximized": bool(is_zoomed),
            }
            with open(WINDOW_STATE_PATH, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)
        except Exception:
            pass

    def _on_root_configure(self, event):
        if event.widget is not self.root or self._closed:
            return
        try:
            if self.root.state() == "normal" and event.width >= 480 and event.height >= 500:
                self._normal_geom = [
                    int(event.width),
                    int(event.height),
                    int(self.root.winfo_x()),
                    int(self.root.winfo_y()),
                ]
        except tk.TclError:
            pass

    def _restore_window_geometry(self):
        """Restore previous window width, height, screen position, and maximized orientation."""
        saved = self._load_saved_window_state()
        self.root.update_idletasks()
        v_x = self.root.winfo_vrootx()
        v_y = self.root.winfo_vrooty()
        v_w = max(self.root.winfo_screenwidth(), self.root.winfo_vrootwidth())
        v_h = max(self.root.winfo_screenheight(), self.root.winfo_vrootheight())

        if saved and isinstance(saved.get("width"), int) and isinstance(saved.get("height"), int):
            w = max(500, min(saved["width"], max(500, v_w - 16)))
            h = max(560, min(saved["height"], max(560, v_h - 32)))
            sx = saved.get("x")
            sy = saved.get("y")
            if isinstance(sx, int) and isinstance(sy, int):
                x = max(v_x, min(sx, v_x + v_w - max(240, w // 2)))
                y = max(v_y, min(sy, v_y + v_h - 120))
            else:
                x = (self.root.winfo_screenwidth() - w) // 2
                y = (self.root.winfo_screenheight() - h) // 2
            self._normal_geom = [w, h, x, y]
            self.root.geometry(f"{w}x{h}+{x}+{y}")
            self.root.deiconify()
            if saved.get("maximized"):
                self.root.update_idletasks()
                try:
                    self.root.state("zoomed")
                except tk.TclError:
                    pass
        else:
            self._center_window(self.root, width=1060, height=770)
            self.root.deiconify()
            self.root.update_idletasks()
            self._normal_geom = [
                self.root.winfo_width(),
                self.root.winfo_height(),
                self.root.winfo_x(),
                self.root.winfo_y(),
            ]

    def _safe_after(self, func, *args):
        """Schedule a main-thread UI callback only while the root window still exists."""
        if self._closed:
            return
        try:
            if self.root.winfo_exists():
                if args:
                    self.root.after(0, func, *args)
                else:
                    self.root.after(0, func)
        except (tk.TclError, RuntimeError):
            pass

    def _start_ml_prewarm(self):
        def _warm():
            _set_current_thread_below_normal()
            try:
                _ensure_ml_libs()
            except Exception as exc:
                _log_error("ML library prewarm", exc)

        threading.Thread(target=_warm, daemon=True).start()

    def _set_progress_busy(self, busy=True):
        """Animate indeterminate progress bar during extraction/model loading; restore determinate mode after."""
        if self._closed:
            return
        if busy:
            if not self._progress_busy:
                self._progress_busy = True
                self.progress.configure(mode="indeterminate", style="Custom.Horizontal.TProgressbar")
                self.progress.start(14)
        else:
            if self._progress_busy:
                self._progress_busy = False
                self.progress.stop()
                self.progress.configure(mode="determinate", value=0)

    def _set_transcription_controls_state(self, running):
        btn_state = "disabled" if running else "normal"
        combo_state = "disabled" if running else "readonly"
        self.start_btn.config(state=btn_state)
        self.select_btn.config(state=btn_state)
        self.clear_btn.config(state=btn_state)
        self.trans_btn.config(state=btn_state)
        self.lang_cb.config(state=combo_state)
        self.qual_cb.config(state=combo_state)
        self.spk_cb.config(state=combo_state)
        self.stop_btn.config(state="normal" if running else "disabled")

    def _apply_window_icon(self, win):
        """Apply custom project logo (.ico or .png) to the window title bar and Windows taskbar."""
        ico_candidates = (
            os.path.join(APP_DIR, "assets", "logo.ico"),
            os.path.join(APP_DIR, "logo.ico"),
        )
        for ico_path in ico_candidates:
            if os.path.exists(ico_path):
                try:
                    win.iconbitmap(ico_path)
                    return
                except Exception:
                    pass

        png_candidates = (
            os.path.join(APP_DIR, "assets", "logo.png"),
            os.path.join(APP_DIR, "logo.png"),
        )
        for png_path in png_candidates:
            if os.path.exists(png_path):
                try:
                    if self._app_icon_img is None:
                        self._app_icon_img = tk.PhotoImage(file=png_path)
                    win.iconphoto(False, self._app_icon_img)
                    return
                except Exception:
                    pass

    def _center_window(self, win, width=None, height=None, parent=None):
        """Center a window on screen (or over its parent) while keeping it fully inside visible bounds."""
        win.update_idletasks()
        scr_w = win.winfo_screenwidth()
        scr_h = win.winfo_screenheight()

        w = min(width or win.winfo_reqwidth(), max(320, scr_w - 40))
        h = min(height or win.winfo_reqheight(), max(240, scr_h - 60))

        if parent is not None and parent.winfo_ismapped():
            px = parent.winfo_rootx()
            py = parent.winfo_rooty()
            pw = parent.winfo_width()
            ph = parent.winfo_height()
            x = px + (pw - w) // 2
            y = py + (ph - h) // 2
        else:
            x = (scr_w - w) // 2
            y = (scr_h - h) // 2

        x = max(12, min(x, max(12, scr_w - w - 12)))
        y = max(12, min(y, max(12, scr_h - h - 40)))
        win.geometry(f"{int(w)}x{int(h)}+{int(x)}+{int(y)}")

    def _release_asr_models(self):
        """Free speech & punctuation models from RAM before opening Translation."""
        with self._model_lock:
            released = any(m is not None for m in (self.indic_model, self.en_model, self.punct_model))
            self.indic_model = None
            self.en_model = None
            self.punct_model = None
        if released:
            gc.collect()

    def _release_punct_model(self):
        with self._model_lock:
            released = self.punct_model is not None
            self.punct_model = None
        if released:
            gc.collect()

    def _release_trans_model(self):
        """Free NLLB-200 translation model from RAM when Translation window closes."""
        with self._model_lock:
            released = self.trans_model is not None
            self.trans_model = None
            self.trans_model_id = None
        if released:
            gc.collect()

    def _new_temp_wav_path(self):
        self._wav_counter += 1
        path = os.path.join(
            tempfile.gettempdir(),
            f"epr_playback_{os.getpid()}_{self._wav_counter}.wav",
        )
        self._temp_wavs.append(path)
        return path

    def _cleanup_old_wavs(self, keep_path=""):
        remaining = []
        for p in list(self._temp_wavs):
            if p == keep_path:
                remaining.append(p)
                continue
            if os.path.exists(p):
                try:
                    os.remove(p)
                except OSError:
                    remaining.append(p)
        self._temp_wavs = remaining

    def _clear_segments(self):
        for seg in self.segments:
            try:
                self.text_box.mark_unset(seg["mark"])
            except tk.TclError:
                pass
        self.segments.clear()
        self._highlight_line(-1, scroll=False)

    def _seg_line_num(self, seg):
        try:
            return int(self.text_box.index(seg["mark"]).split(".")[0])
        except tk.TclError:
            return -1

    def _has_doc_heading(self, box, lines):
        """Detect whether line 1 is a true document heading rather than pasted transcript text."""
        if not lines:
            return False
        if box is not None:
            try:
                if "doc_heading" in box.tag_names("1.0"):
                    return not TS_PREFIX_RE.match(lines[0])
            except tk.TclError:
                pass
        return len(lines) > 1 and not TS_PREFIX_RE.match(lines[0]) and bool(TS_PREFIX_RE.match(lines[1]))

    def _setup_styles(self):
        style = ttk.Style()
        style.theme_use("clam")

        style.configure("Main.TFrame", background=self.bg_main)
        style.configure("Card.TFrame", background=self.bg_card)
        style.configure("Title.TLabel", background=self.bg_main, foreground=self.fg_text, font=("Segoe UI", 15, "bold"))
        style.configure("Badge.TLabel", background="#281a3d", foreground="#d0bfff", font=("Segoe UI", 9, "bold"), padding=(10, 4))
        style.configure("CardTitle.TLabel", background=self.bg_card, foreground=self.fg_text, font=("Segoe UI", 10, "bold"))
        style.configure("CardMuted.TLabel", background=self.bg_card, foreground=self.fg_muted, font=("Segoe UI", 9))
        style.configure("Status.TLabel", background=self.bg_main, foreground=self.fg_muted, font=("Segoe UI", 9))

        style.configure(
            "Primary.TButton",
            background=self.accent,
            foreground="#ffffff",
            font=("Segoe UI", 10, "bold"),
            borderwidth=0,
            padding=(16, 7),
        )
        style.map("Primary.TButton", background=[("active", self.accent_hover), ("disabled", "#2b303b")])

        style.configure(
            "Secondary.TButton",
            background="#272c36",
            foreground=self.fg_text,
            font=("Segoe UI", 9, "bold"),
            borderwidth=0,
            padding=(10, 6),
        )
        style.map("Secondary.TButton", background=[("active", "#343b48"), ("disabled", "#1c2026")])

        style.configure(
            "Stop.TButton",
            background=self.danger,
            foreground="#ffffff",
            font=("Segoe UI", 9, "bold"),
            borderwidth=0,
            padding=(12, 7),
        )
        style.map("Stop.TButton", background=[("active", self.danger_hover), ("disabled", "#2b303b")])

        style.configure(
            "Slate.TCombobox",
            fieldbackground=self.combo_bg,
            background=self.combo_bg,
            foreground="#ffffff",
            arrowcolor="#ffffff",
            borderwidth=0,
            padding=6,
            font=("Segoe UI", 9, "bold"),
        )
        style.map(
            "Slate.TCombobox",
            fieldbackground=[("readonly", self.combo_bg), ("active", self.combo_hover), ("disabled", "#22262f")],
            background=[("readonly", self.combo_bg), ("active", self.combo_hover), ("disabled", "#22262f")],
            foreground=[("readonly", "#ffffff"), ("active", "#ffffff"), ("disabled", "#7c8594")],
        )
        self.root.option_add("*TCombobox*Listbox.background", self.combo_bg)
        self.root.option_add("*TCombobox*Listbox.foreground", "#ffffff")
        self.root.option_add("*TCombobox*Listbox.selectBackground", self.accent)
        self.root.option_add("*TCombobox*Listbox.selectForeground", "#ffffff")
        self.root.option_add("*TCombobox*Listbox.font", ("Segoe UI", 9, "bold"))

        style.configure(
            "Custom.Horizontal.TProgressbar",
            troughcolor="#20242c",
            background=self.accent,
            borderwidth=0,
            thickness=8,
        )
        style.configure(
            "Completed.Horizontal.TProgressbar",
            troughcolor="#20242c",
            background=self.success_green,
            borderwidth=0,
            thickness=8,
        )
        style.configure(
            "Seek.Horizontal.TScale",
            background=self.bg_card,
            troughcolor="#2b303b",
        )

    def _make_bordered_card(self, parent, padx=18, pady=(0, 8), inner_pad=12, side="top", fill="x", expand=False):
        border = tk.Frame(parent, bg=self.border_card, padx=1, pady=1)
        border.pack(side=side, fill=fill, expand=expand, padx=padx, pady=pady)
        card = ttk.Frame(border, style="Card.TFrame", padding=inner_pad)
        card.pack(fill="both", expand=True)
        return card

    def _make_custom_checkbox(self, parent, label_text, default_value=True, tooltip_text=None):
        var = tk.BooleanVar(value=default_value)
        wrap = tk.Frame(parent, bg=self.bg_card, cursor="hand2")

        box = tk.Label(
            wrap,
            text="✓" if default_value else "",
            width=2,
            font=("Segoe UI", 10, "bold"),
            bg=self.accent if default_value else self.bg_input,
            fg="#ffffff",
            relief="flat",
            highlightthickness=1,
            highlightbackground=self.accent,
            padx=2,
            pady=0,
        )
        box.pack(side="left")

        lbl = tk.Label(
            wrap,
            text=label_text,
            bg=self.bg_card,
            fg=self.fg_text,
            font=("Segoe UI", 9, "bold"),
            padx=6,
        )
        lbl.pack(side="left")

        def toggle(event=None):
            new_val = not var.get()
            var.set(new_val)
            box.config(text="✓" if new_val else "", bg=self.accent if new_val else self.bg_input)

        for w in (wrap, box, lbl):
            w.bind("<Button-1>", toggle)

        if tooltip_text:
            HoverTooltip(wrap, tooltip_text, extra_widgets=(box, lbl))

        return var, wrap

    def _build_ui(self):
        # 1. Top Header
        header = ttk.Frame(self.root, style="Main.TFrame", padding=(18, 12, 18, 6))
        header.pack(side="top", fill="x")
        ttk.Label(header, text="EPR-IndicASR Software", style="Title.TLabel").pack(side="left")
        ttk.Label(
            header,
            text="RUNS 100% OFFLINE • TAMIL • ENGLISH • MALAYALAM • HINDI",
            style="Badge.TLabel",
        ).pack(side="right")

        # 2. File Selection + Clear + Start/Resume Card
        file_card = self._make_bordered_card(self.root, padx=18, pady=(2, 8), inner_pad=11)

        self.select_btn = ttk.Button(
            file_card,
            text="Select Audio / Video File",
            style="Secondary.TButton",
            command=self.select_file,
        )
        self.select_btn.pack(side="left", fill="y")
        HoverTooltip(self.select_btn, "Choose an audio or video file to preview and transcribe 100% offline.")

        resume_box = ttk.Frame(file_card, style="Card.TFrame")
        resume_box.pack(side="right", padx=(8, 0))
        ttk.Label(resume_box, text="Start From:", style="CardMuted.TLabel").pack(side="left", padx=(0, 6))
        self.start_from_var = tk.StringVar(value="00:00:00")
        start_entry = tk.Entry(
            resume_box,
            textvariable=self.start_from_var,
            width=9,
            justify="center",
            bg=self.bg_input,
            fg=self.fg_text,
            insertbackground="#ffffff",
            relief="flat",
            highlightthickness=1,
            highlightbackground=self.border_card,
            font=("Segoe UI", 9, "bold"),
        )
        start_entry.pack(side="left", ipady=4)
        HoverTooltip(start_entry, "Resume long recordings from HH:MM:SS (keep 00:00:00 to start from the beginning).")

        self.clear_btn = ttk.Button(
            file_card,
            text="Clear",
            style="Secondary.TButton",
            command=self.clear_all_state,
        )
        self.clear_btn.pack(side="right", padx=(8, 4))
        HoverTooltip(self.clear_btn, "Clear loaded file, audio play deck, and transcript to start fresh.")

        info_col = ttk.Frame(file_card, style="Card.TFrame")
        info_col.pack(side="left", padx=(14, 6), fill="x", expand=True)
        self.file_name_lbl = ttk.Label(info_col, text=INITIAL_FILE_TITLE, style="CardTitle.TLabel")
        self.file_name_lbl.pack(anchor="w")
        self.file_meta_lbl = ttk.Label(
            info_col,
            text=INITIAL_FILE_META,
            style="CardMuted.TLabel",
        )
        self.file_meta_lbl.pack(anchor="w")

        # 3. Responsive Controls Card
        self.ctrl_card = self._make_bordered_card(self.root, padx=18, pady=(0, 8), inner_pad=11)

        # Row 1: Language (left), optional Quality/Speakers (left), Transcribe & Stop (right)
        self.ctrl_row1 = ttk.Frame(self.ctrl_card, style="Card.TFrame")

        # Optional Row 2 for centered dropdowns when window narrows
        self.ctrl_dropdown_row2 = ttk.Frame(self.ctrl_card, style="Card.TFrame")
        self.ctrl_dropdown_row2_center = ttk.Frame(self.ctrl_dropdown_row2, style="Card.TFrame")
        self.ctrl_dropdown_row2_center.pack(anchor="center")

        # Checkboxes + utility buttons rows
        self.ctrl_checks_row = ttk.Frame(self.ctrl_card, style="Card.TFrame")
        self.ctrl_utils_row = ttk.Frame(self.ctrl_card, style="Card.TFrame")

        # Dropdown groups
        self.lang_group = ttk.Frame(self.ctrl_card, style="Card.TFrame")
        ttk.Label(self.lang_group, text="Language:", style="CardMuted.TLabel").pack(side="left")
        self.lang_var = tk.StringVar(value="Tamil (ta)")
        self.lang_cb = ttk.Combobox(
            self.lang_group,
            textvariable=self.lang_var,
            values=["Tamil (ta)", "English (en)", "Malayalam (ml)", "Hindi (hi)"],
            style="Slate.TCombobox",
            state="readonly",
            width=13,
        )
        self.lang_cb.pack(side="left", padx=(5, 0))
        HoverTooltip(self.lang_cb, "Select the primary spoken language in your audio or video file.")

        self.qual_group = ttk.Frame(self.ctrl_card, style="Card.TFrame")
        ttk.Label(self.qual_group, text="Quality:", style="CardMuted.TLabel").pack(side="left")
        self.mode_var = tk.StringVar(value="Maximum Quality (RNN-T)")
        self.qual_cb = ttk.Combobox(
            self.qual_group,
            textvariable=self.mode_var,
            values=["Maximum Quality (RNN-T)", "Standard Fast (CTC)"],
            style="Slate.TCombobox",
            state="readonly",
            width=21,
        )
        self.qual_cb.pack(side="left", padx=(5, 0))
        HoverTooltip(self.qual_cb, "Maximum Quality gives highest accuracy; Standard Fast runs quicker on long files.")

        self.spk_group = ttk.Frame(self.ctrl_card, style="Card.TFrame")
        ttk.Label(self.spk_group, text="Speakers:", style="CardMuted.TLabel").pack(side="left")
        self.speakers_var = tk.StringVar(value="Single Speaker")
        self.spk_cb = ttk.Combobox(
            self.spk_group,
            textvariable=self.speakers_var,
            values=[
                "Single Speaker",
                "Auto (2–6)",
                "2 Speakers",
                "3 Speakers",
                "4 Speakers",
                "5 Speakers",
                "6 Speakers",
            ],
            style="Slate.TCombobox",
            state="readonly",
            width=13,
        )
        self.spk_cb.pack(side="left", padx=(5, 0))
        HoverTooltip(self.spk_cb, "Scan full audio first to identify and label multiple speakers offline without skipping speech.")

        # Primary action buttons
        self.stop_btn = ttk.Button(
            self.ctrl_card,
            text="Stop",
            style="Stop.TButton",
            command=self.request_stop,
            state="disabled",
        )
        HoverTooltip(self.stop_btn, "Stop safely after the current phrase — partial transcript and auto-save are preserved.")

        self.start_btn = ttk.Button(
            self.ctrl_card,
            text="Transcribe",
            style="Primary.TButton",
            command=self.start_transcription,
        )
        HoverTooltip(self.start_btn, "Start 100% offline transcription (auto-saves progress to the autosaves folder).")

        # Checkboxes (all 3 checked by default)
        self.boost_quiet_var, self.boost_cb_wrap = self._make_custom_checkbox(
            self.ctrl_card,
            "Boost Quiet Voices",
            default_value=True,
            tooltip_text="Filter background hiss and dynamically boost softer voices without clipping.",
        )
        self.ts_var, self.ts_cb_wrap = self._make_custom_checkbox(
            self.ctrl_card,
            "Add [MM:SS]",
            default_value=True,
            tooltip_text="Prefix each transcript line with its exact timestamp (enables click-to-play sync).",
        )
        self.punct_var, self.punct_cb_wrap = self._make_custom_checkbox(
            self.ctrl_card,
            "Indic Punctuation",
            default_value=True,
            tooltip_text="Restore periods, commas, and question marks for Tamil, Malayalam, and Hindi (Cadence-Fast).",
        )

        # Utility buttons
        self.trans_btn = ttk.Button(self.ctrl_card, text="Translate", style="Secondary.TButton", command=self.open_translate_dialog)
        HoverTooltip(self.trans_btn, "Translate offline between Tamil, English, Malayalam, and Hindi.")

        self.find_btn = ttk.Button(self.ctrl_card, text="Find/Replace", style="Secondary.TButton", command=self.toggle_find_bar)
        HoverTooltip(self.find_btn, "Open Find & Replace bar (Ctrl+F).")

        self.rename_btn = ttk.Button(self.ctrl_card, text="Rename Speaker", style="Secondary.TButton", command=self.open_rename_speaker_dialog)
        HoverTooltip(self.rename_btn, "Replace Speaker 1 / Speaker 2 labels across the entire transcript.")

        self.glossary_btn = ttk.Button(self.ctrl_card, text="Glossary", style="Secondary.TButton", command=self.open_glossary_dialog)
        HoverTooltip(self.glossary_btn, "Manage custom spelling corrections (wrong_word = correct_word).")

        self._apply_ctrl_layout(("all_in_row1", "single_row"))
        self.ctrl_card.bind("<Configure>", self._on_ctrl_resize)

        # 4. Progress Bar & Status
        prog_frame = ttk.Frame(self.root, style="Main.TFrame", padding=(18, 2, 18, 6))
        prog_frame.pack(side="top", fill="x")

        self.progress = ttk.Progressbar(prog_frame, style="Custom.Horizontal.TProgressbar", mode="determinate", maximum=100)
        self.progress.pack(fill="x", pady=(0, 4))

        self.status_var = tk.StringVar(value=INITIAL_STATUS)
        ttk.Label(prog_frame, textvariable=self.status_var, style="Status.TLabel").pack(anchor="w")

        # 5. Open-Source Software Credits Footer
        credits_frame = ttk.Frame(self.root, style="Main.TFrame", padding=(18, 2, 18, 10))
        credits_frame.pack(side="bottom", fill="x")

        credits_text = (
            "Open-Source Credits: AI4Bharat IndicConformer-600M & Cadence (IIT Madras, MIT)  •  "
            "faster-whisper & OpenAI Whisper (SYSTRAN, MIT)  •  Meta NLLB-200 (CC-BY-NC)  •  "
            "diarize / WeSpeaker (Apache 2.0)  •  FFmpeg  •  PyTorch  •  Hugging Face Transformers  •  "
            "NumPy & SoundFile  •  Python & Tkinter  •  python-docx  •  odfpy (Apache 2.0)"
        )
        self.credits_lbl = tk.Label(
            credits_frame,
            text=credits_text,
            bg=self.bg_main,
            fg="#7c8594",
            font=("Segoe UI", 8),
            justify="center",
            wraplength=980,
        )
        self.credits_lbl.pack(anchor="center")
        credits_frame.bind("<Configure>", lambda e: self.credits_lbl.configure(wraplength=max(260, e.width - 36)))

        # 6. Centered & Responsive Bottom Export Toolbar
        self.export_outer = ttk.Frame(self.root, style="Main.TFrame", padding=(18, 5, 18, 5))
        self.export_outer.pack(side="bottom", fill="x")

        self.exp_row1 = ttk.Frame(self.export_outer, style="Main.TFrame")
        self.exp_row2 = ttk.Frame(self.export_outer, style="Main.TFrame")
        self.exp_row3 = ttk.Frame(self.export_outer, style="Main.TFrame")

        self.exp_center1 = ttk.Frame(self.exp_row1, style="Main.TFrame")
        self.exp_center1.pack(anchor="center")
        self.exp_center2 = ttk.Frame(self.exp_row2, style="Main.TFrame")
        self.exp_center2.pack(anchor="center")
        self.exp_center3 = ttk.Frame(self.exp_row3, style="Main.TFrame")
        self.exp_center3.pack(anchor="center")

        btn_copy = ttk.Button(self.export_outer, text="Copy Transcription", style="Secondary.TButton", command=self.copy_all)
        btn_docx = ttk.Button(self.export_outer, text="Download .DOCX", style="Secondary.TButton", command=lambda: self.export_file("docx"))
        btn_md = ttk.Button(self.export_outer, text="Download .MD", style="Secondary.TButton", command=lambda: self.export_file("md"))
        btn_srt = ttk.Button(self.export_outer, text="Download .SRT", style="Secondary.TButton", command=lambda: self.export_file("srt"))
        btn_odt = ttk.Button(self.export_outer, text="Download .ODT", style="Secondary.TButton", command=lambda: self.export_file("odt"))

        HoverTooltip(btn_copy, "Copy the entire transcript to your clipboard.")
        HoverTooltip(btn_docx, "Export as a formatted Microsoft Word document (.docx).")
        HoverTooltip(btn_md, "Export as a clean Markdown document (.md).")
        HoverTooltip(btn_srt, "Export as time-synced video subtitles (.srt).")
        HoverTooltip(btn_odt, "Export as OpenDocument Text (.odt) for LibreOffice / Writer.")

        self.export_buttons = [btn_copy, btn_docx, btn_md, btn_srt, btn_odt]
        self._apply_export_layout(1)
        self.export_outer.bind("<Configure>", self._on_export_resize)

        # 7. Responsive Audio Review & Proofreading Player Bar
        self.player_card = self._make_bordered_card(self.root, padx=18, pady=(0, 6), inner_pad=(12, 8), side="bottom", fill="x")
        self.player_seek_row = ttk.Frame(self.player_card, style="Card.TFrame")
        self.player_ctrl_row = ttk.Frame(self.player_card, style="Card.TFrame")

        self.audio_stop_btn = ttk.Button(self.player_card, text="⏹ Stop", style="Secondary.TButton", command=self.stop_audio)
        HoverTooltip(self.audio_stop_btn, "Stop audio playback and rewind to the start.")

        self.play_btn = ttk.Button(self.player_card, text="▶ Play", style="Secondary.TButton", command=self.toggle_play_pause)
        HoverTooltip(self.play_btn, "Play or Pause audio (Ctrl+Space). Use ← / → arrows for -3s / +3s.")

        self.time_lbl = ttk.Label(self.player_card, text="00:00 / 00:00", style="CardMuted.TLabel")

        self.save_audio_btn = ttk.Button(
            self.player_card,
            text="Save Audio",
            style="Secondary.TButton",
            command=self.extract_lossless_audio,
        )
        HoverTooltip(
            self.save_audio_btn,
            "Extract and save lossless audio (.FLAC, .WAV, or 320 kbps .MP3) without affecting transcription.",
        )

        self.play_line_btn = ttk.Button(self.player_card, text="▶ Play Line", style="Secondary.TButton", command=self.play_cursor_line)
        HoverTooltip(self.play_line_btn, "Play audio from the selected transcript line (or double-click any line).")

        self.seek_var = tk.DoubleVar(value=0.0)
        self.seek_scale = ttk.Scale(
            self.player_card,
            from_=0.0,
            to=100.0,
            variable=self.seek_var,
            style="Seek.Horizontal.TScale",
            orient="horizontal",
        )
        self.seek_scale.bind("<ButtonPress-1>", self.on_seek_press)
        self.seek_scale.bind("<ButtonRelease-1>", self.on_seek_release)

        self._apply_player_layout("wide")
        self.player_card.bind("<Configure>", self._on_player_resize)

        # 8. Collapsible Find & Replace Strip (hidden by default)
        self.find_border = tk.Frame(self.root, bg=self.border_card, padx=1, pady=1)
        find_card = ttk.Frame(self.find_border, style="Card.TFrame", padding=(10, 6))
        find_card.pack(fill="both", expand=True)

        ttk.Button(find_card, text="✕", style="Secondary.TButton", command=self.toggle_find_bar).pack(side="right")
        ttk.Button(find_card, text="Replace All", style="Secondary.TButton", command=self.replace_all).pack(side="right", padx=3)
        ttk.Button(find_card, text="Find Next", style="Secondary.TButton", command=self.find_next).pack(side="right", padx=3)

        ttk.Label(find_card, text="Find:", style="CardMuted.TLabel").pack(side="left")
        self.find_var = tk.StringVar()
        self.find_entry = tk.Entry(
            find_card,
            textvariable=self.find_var,
            width=16,
            bg=self.bg_input,
            fg=self.fg_text,
            insertbackground="#ffffff",
            relief="flat",
            font=("Nirmala UI", 10),
        )
        self.find_entry.pack(side="left", fill="x", expand=True, padx=(6, 10), ipady=3)
        self.find_entry.bind("<Return>", lambda e: self.find_next())

        ttk.Label(find_card, text="Replace:", style="CardMuted.TLabel").pack(side="left")
        self.replace_var = tk.StringVar()
        replace_entry = tk.Entry(
            find_card,
            textvariable=self.replace_var,
            width=16,
            bg=self.bg_input,
            fg=self.fg_text,
            insertbackground="#ffffff",
            relief="flat",
            font=("Nirmala UI", 10),
        )
        replace_entry.pack(side="left", fill="x", expand=True, padx=(6, 10), ipady=3)

        # 9. Transcript Editor Pane (Top heading line is completely editable)
        self.editor_border = tk.Frame(self.root, bg=self.border_card, padx=1, pady=1)
        self.editor_border.pack(side="top", fill="both", expand=True, padx=18, pady=(0, 6))
        editor_card = ttk.Frame(self.editor_border, style="Card.TFrame", padding=8)
        editor_card.pack(fill="both", expand=True)

        self.text_box = tk.Text(
            editor_card,
            wrap="word",
            font=("Nirmala UI", 13),
            bg=self.bg_input,
            fg=self.fg_text,
            insertbackground="#ffffff",
            selectbackground="#4c6ef5",
            selectforeground="#ffffff",
            relief="flat",
            padx=14,
            pady=12,
            spacing1=4,
            spacing3=6,
            undo=True,
        )
        self.text_box.tag_configure("doc_heading", font=("Nirmala UI", 15, "bold"), foreground="#ffffff", justify="center")
        self.text_box.tag_configure("active_line", background=self.bg_highlight, foreground="#ffffff")
        self.text_box.tag_configure("find_match", background="#e67700", foreground="#ffffff")
        self.text_box.bind("<Double-Button-1>", self.on_double_click_line)

        self.text_box.bind("<Alt-Left>", lambda e: self._nudge_cursor("insert -1c"))
        self.text_box.bind("<Alt-Right>", lambda e: self._nudge_cursor("insert +1c"))
        self.text_box.bind("<Alt-Up>", lambda e: self._nudge_cursor("insert -1l"))
        self.text_box.bind("<Alt-Down>", lambda e: self._nudge_cursor("insert +1l"))

        scrollbar = ttk.Scrollbar(editor_card, command=self.text_box.yview)
        self.text_box.configure(yscrollcommand=scrollbar.set)
        self.text_box.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

    def _apply_ctrl_layout(self, mode):
        """
        Progressive split-screen responsive controls:
        - Dropdowns: first drop Speakers to a centered row below, then drop Quality beside it.
        - Checkboxes & utility buttons: keep all 3 checkboxes left-aligned and all 4 utility buttons
          right-aligned; when narrowed, drop all 4 utility buttons to the next line right-aligned.
        """
        if mode == self._ctrl_layout_mode:
            return
        self._ctrl_layout_mode = mode
        top_mode, bottom_mode = mode

        widgets = (
            self.lang_group,
            self.qual_group,
            self.spk_group,
            self.stop_btn,
            self.start_btn,
            self.boost_cb_wrap,
            self.ts_cb_wrap,
            self.punct_cb_wrap,
            self.trans_btn,
            self.find_btn,
            self.rename_btn,
            self.glossary_btn,
        )
        for w in widgets:
            w.pack_forget()
        for r in (
            self.ctrl_row1,
            self.ctrl_dropdown_row2,
            self.ctrl_checks_row,
            self.ctrl_utils_row,
        ):
            r.pack_forget()

        # 1. Top dropdowns + Transcribe/Stop
        self.ctrl_row1.pack(side="top", fill="x")
        self.stop_btn.pack(in_=self.ctrl_row1, side="right", padx=(6, 0))
        self.start_btn.pack(in_=self.ctrl_row1, side="right", padx=(8, 0))
        self.lang_group.pack(in_=self.ctrl_row1, side="left", padx=(0, 10))

        if top_mode == "all_in_row1":
            self.qual_group.pack(in_=self.ctrl_row1, side="left", padx=(0, 10))
            self.spk_group.pack(in_=self.ctrl_row1, side="left")
        elif top_mode == "spk_row2":
            self.qual_group.pack(in_=self.ctrl_row1, side="left")
            self.ctrl_dropdown_row2.pack(side="top", fill="x", pady=(9, 0))
            self.spk_group.pack(in_=self.ctrl_dropdown_row2_center, side="left")
        else:  # "qual_spk_row2"
            self.ctrl_dropdown_row2.pack(side="top", fill="x", pady=(9, 0))
            self.qual_group.pack(in_=self.ctrl_dropdown_row2_center, side="left", padx=(0, 12))
            self.spk_group.pack(in_=self.ctrl_dropdown_row2_center, side="left")

        # 2. Checkboxes (always left-aligned) + Utility buttons (always right-aligned)
        self.ctrl_checks_row.pack(side="top", fill="x", pady=(10, 0))
        self.boost_cb_wrap.pack(in_=self.ctrl_checks_row, side="left", padx=(0, 12))
        self.ts_cb_wrap.pack(in_=self.ctrl_checks_row, side="left", padx=(0, 12))
        self.punct_cb_wrap.pack(in_=self.ctrl_checks_row, side="left")

        btn_target = self.ctrl_checks_row if bottom_mode == "single_row" else self.ctrl_utils_row
        if bottom_mode == "split_rows":
            self.ctrl_utils_row.pack(side="top", fill="x", pady=(9, 0))

        self.trans_btn.pack(in_=btn_target, side="right", padx=(6, 0))
        self.find_btn.pack(in_=btn_target, side="right", padx=(6, 0))
        self.rename_btn.pack(in_=btn_target, side="right", padx=(6, 0))
        self.glossary_btn.pack(in_=btn_target, side="right")

    def _on_ctrl_resize(self, event):
        avail_w = max(220, event.width - 22)

        w_lang = self.lang_group.winfo_reqwidth()
        w_qual = self.qual_group.winfo_reqwidth()
        w_spk = self.spk_group.winfo_reqwidth()
        w_actions = self.start_btn.winfo_reqwidth() + self.stop_btn.winfo_reqwidth() + 14

        if avail_w >= (w_lang + w_qual + w_spk + w_actions + 30):
            top_mode = "all_in_row1"
        elif avail_w >= (w_lang + w_qual + w_actions + 20):
            top_mode = "spk_row2"
        else:
            top_mode = "qual_spk_row2"

        w_checks = (
            self.boost_cb_wrap.winfo_reqwidth()
            + self.ts_cb_wrap.winfo_reqwidth()
            + self.punct_cb_wrap.winfo_reqwidth()
            + 24
        )
        w_utils = (
            self.glossary_btn.winfo_reqwidth()
            + self.rename_btn.winfo_reqwidth()
            + self.find_btn.winfo_reqwidth()
            + self.trans_btn.winfo_reqwidth()
            + 24
        )

        bottom_mode = "single_row" if avail_w >= (w_checks + w_utils + 20) else "split_rows"
        self._apply_ctrl_layout((top_mode, bottom_mode))

    def _apply_player_layout(self, mode):
        """
        Wide: timing + seek bar sit inline between Play and Play Line.
        Compact: timing + seek bar move together to the upper line so Play Line never shrinks.
        """
        if mode == self._player_layout_mode:
            return
        self._player_layout_mode = mode

        for w in (
            self.audio_stop_btn,
            self.play_btn,
            self.time_lbl,
            self.seek_scale,
            self.play_line_btn,
            self.save_audio_btn,
        ):
            w.pack_forget()
        self.player_seek_row.pack_forget()
        self.player_ctrl_row.pack_forget()

        if mode == "wide":
            self.player_ctrl_row.pack(side="top", fill="x")
            self.audio_stop_btn.pack(in_=self.player_ctrl_row, side="left", padx=(0, 4))
            self.play_btn.pack(in_=self.player_ctrl_row, side="left", padx=4)
            self.time_lbl.pack(in_=self.player_ctrl_row, side="left", padx=(8, 10))
            self.save_audio_btn.pack(in_=self.player_ctrl_row, side="right", padx=(6, 0))
            self.play_line_btn.pack(in_=self.player_ctrl_row, side="right", padx=(10, 0))
            self.seek_scale.pack(in_=self.player_ctrl_row, side="left", fill="x", expand=True)
        else:
            self.player_seek_row.pack(side="top", fill="x", pady=(0, 7))
            self.player_ctrl_row.pack(side="top", fill="x")

            self.time_lbl.pack(in_=self.player_seek_row, side="left", padx=(0, 10))
            self.seek_scale.pack(in_=self.player_seek_row, side="left", fill="x", expand=True)

            self.audio_stop_btn.pack(in_=self.player_ctrl_row, side="left", padx=(0, 4))
            self.play_btn.pack(in_=self.player_ctrl_row, side="left", padx=4)
            self.save_audio_btn.pack(in_=self.player_ctrl_row, side="right", padx=(6, 0))
            self.play_line_btn.pack(in_=self.player_ctrl_row, side="right", padx=(6, 0))

    def _on_player_resize(self, event):
        if event.width >= 820:
            self._apply_player_layout("wide")
        else:
            self._apply_player_layout("compact")

    def _nudge_cursor(self, new_index):
        self.text_box.mark_set("insert", new_index)
        self.text_box.see("insert")
        return "break"

    def _bind_shortcuts(self):
        self.root.bind("<Control-space>", self._shortcut_play_pause)
        self.root.bind("<Control-f>", self._shortcut_find)
        self.root.bind("<Control-F>", self._shortcut_find)

        self.root.bind("<Left>", self._shortcut_seek_back)
        self.root.bind("<Right>", self._shortcut_seek_forward)
        self.root.bind("<Up>", self._shortcut_scroll_up)
        self.root.bind("<Down>", self._shortcut_scroll_down)

    def _is_input_or_popup_focused(self):
        focused = self.root.focus_get()
        if focused is None:
            return False
        if focused.winfo_toplevel() != self.root:
            return True
        return isinstance(focused, (tk.Entry, ttk.Entry, ttk.Combobox))

    def _shortcut_play_pause(self, event=None):
        focused = self.root.focus_get()
        if focused is not None and focused.winfo_toplevel() != self.root:
            return
        self.toggle_play_pause()
        return "break"

    def _shortcut_find(self, event=None):
        focused = self.root.focus_get()
        if focused is not None and focused.winfo_toplevel() != self.root:
            return
        if not self.find_bar_visible:
            self.toggle_find_bar()
        else:
            self.find_entry.focus_set()
        return "break"

    def _shortcut_seek_back(self, event=None):
        if self._is_input_or_popup_focused():
            return
        self.seek_relative(-3000)
        return "break"

    def _shortcut_seek_forward(self, event=None):
        if self._is_input_or_popup_focused():
            return
        self.seek_relative(3000)
        return "break"

    def _shortcut_scroll_up(self, event=None):
        if self._is_input_or_popup_focused():
            return
        self.text_box.yview_scroll(-3, "units")
        return "break"

    def _shortcut_scroll_down(self, event=None):
        if self._is_input_or_popup_focused():
            return
        self.text_box.yview_scroll(3, "units")
        return "break"

    def toggle_find_bar(self):
        if self.find_bar_visible:
            self.find_border.pack_forget()
            self.text_box.tag_remove("find_match", "1.0", "end")
            self.find_bar_visible = False
        else:
            self.find_border.pack(before=self.editor_border, side="top", fill="x", padx=18, pady=(0, 6))
            self.find_bar_visible = True
            self.find_entry.focus_set()

    def _replace_pattern_in_textbox(self, pattern, repl, start_line=1):
        """Replace regex matches line-by-line in reverse order to preserve text marks and tags."""
        total_lines = int(self.text_box.index("end-1c").split(".")[0])
        count = 0
        for ln in range(start_line, total_lines + 1):
            line_str = self.text_box.get(f"{ln}.0", f"{ln}.end")
            matches = list(pattern.finditer(line_str))
            if not matches:
                continue
            for m in reversed(matches):
                self.text_box.delete(f"{ln}.{m.start()}", f"{ln}.{m.end()}")
                self.text_box.insert(f"{ln}.{m.start()}", repl)
                count += 1
        return count

    def find_next(self):
        needle = self.find_var.get()
        if not needle:
            return
        self.text_box.tag_remove("find_match", "1.0", "end")
        start_pos = self.text_box.index("insert + 1c")
        idx = self.text_box.search(needle, start_pos, stopindex="end", nocase=True)
        if not idx:
            idx = self.text_box.search(needle, "1.0", stopindex="end", nocase=True)
        if idx:
            end_idx = f"{idx}+{len(needle)}c"
            self.text_box.tag_add("find_match", idx, end_idx)
            self.text_box.mark_set("insert", idx)
            self.text_box.see(idx)
            self.status_var.set(f"Found '{needle}'.")
        else:
            self.status_var.set(f"No matches found for '{needle}'.")

    def replace_all(self):
        needle = self.find_var.get()
        repl = self.replace_var.get()
        if not needle:
            return
        pattern = re.compile(re.escape(needle), re.IGNORECASE)
        count = self._replace_pattern_in_textbox(pattern, repl, start_line=1)
        self.text_box.tag_remove("find_match", "1.0", "end")
        self.status_var.set(f"Replaced {count} occurrence(s) of '{needle}'.")

    def open_rename_speaker_dialog(self):
        dlg = tk.Toplevel(self.root)
        dlg.withdraw()
        dlg.title("Rename Speaker — EPR-IndicASR Software")
        self._apply_window_icon(dlg)
        dlg.configure(bg=self.bg_card)
        dlg.transient(self.root)

        frame = ttk.Frame(dlg, style="Card.TFrame", padding=16)
        frame.pack(fill="both", expand=True)

        btn_row = ttk.Frame(frame, style="Card.TFrame")
        btn_row.pack(side="bottom", fill="x", pady=(14, 0))

        ttk.Label(frame, text="Current Label (e.g., Speaker 1 or Speaker ?):", style="CardMuted.TLabel").pack(side="top", anchor="w")
        old_var = tk.StringVar(value="Speaker 1")
        tk.Entry(
            frame,
            textvariable=old_var,
            bg=self.bg_input,
            fg=self.fg_text,
            insertbackground="#ffffff",
            relief="flat",
            font=("Nirmala UI", 10),
        ).pack(side="top", fill="x", pady=(4, 12), ipady=5)

        ttk.Label(frame, text="New Name (e.g., Interviewer or Respondent):", style="CardMuted.TLabel").pack(side="top", anchor="w")
        new_var = tk.StringVar()
        new_ent = tk.Entry(
            frame,
            textvariable=new_var,
            bg=self.bg_input,
            fg=self.fg_text,
            insertbackground="#ffffff",
            relief="flat",
            font=("Nirmala UI", 10),
        )
        new_ent.pack(side="top", fill="x", pady=(4, 4), ipady=5)

        def do_rename(event=None):
            old_lbl = old_var.get().strip()
            new_lbl = new_var.get().strip()
            if not old_lbl or not new_lbl:
                return
            pattern = re.compile(r"(?<![A-Za-z0-9_])" + re.escape(old_lbl) + r"(?![A-Za-z0-9_])")
            start_ln = 2 if "doc_heading" in self.text_box.tag_names("1.0") else 1
            count = self._replace_pattern_in_textbox(pattern, new_lbl, start_line=start_ln)
            self.status_var.set(f"Renamed {count} occurrence(s): '{old_lbl}' → '{new_lbl}'.")
            dlg.destroy()

        new_ent.bind("<Return>", do_rename)
        ttk.Button(btn_row, text="Rename All", style="Primary.TButton", command=do_rename).pack(side="right")
        ttk.Button(btn_row, text="Cancel", style="Secondary.TButton", command=dlg.destroy).pack(side="right", padx=(0, 8))

        dlg.update_idletasks()
        w = max(440, dlg.winfo_reqwidth() + 28)
        h = max(230, dlg.winfo_reqheight() + 24)
        dlg.minsize(400, 210)
        self._center_window(dlg, width=w, height=h, parent=self.root)
        dlg.deiconify()
        dlg.grab_set()
        new_ent.focus_set()

    def open_glossary_dialog(self):
        if not os.path.exists(GLOSSARY_PATH):
            starter = (
                "# EPR-IndicASR Software Custom Spelling Glossary (UTF-8)\n"
                "# Add ONE replacement per line using '=':\n"
                "#   wrong_spelling = correct_spelling\n"
                "# Lines starting with # are ignored.\n"
                "# Example:\n"
                "# தமிழ்நாடுஉ = தமிழ்நாடு\n"
            )
            try:
                with open(GLOSSARY_PATH, "w", encoding="utf-8") as f:
                    f.write(starter)
            except OSError:
                pass

        try:
            with open(GLOSSARY_PATH, "r", encoding="utf-8") as f:
                initial_text = f.read()
        except OSError:
            initial_text = ""

        dlg = tk.Toplevel(self.root)
        dlg.withdraw()
        dlg.title("Custom Spelling Glossary — EPR-IndicASR Software")
        self._apply_window_icon(dlg)
        dlg.configure(bg=self.bg_card)
        dlg.transient(self.root)

        frame = ttk.Frame(dlg, style="Card.TFrame", padding=14)
        frame.pack(fill="both", expand=True)

        btn_row = ttk.Frame(frame, style="Card.TFrame")
        btn_row.pack(side="bottom", fill="x", pady=(12, 0))

        ttk.Label(
            frame,
            text="Enter one rule per line as:  wrong_word = correct_word",
            style="CardTitle.TLabel",
        ).pack(side="top", anchor="w", pady=(0, 2))
        ttk.Label(
            frame,
            text="Saved to glossary.txt and applied automatically to future transcriptions (or right now via 'Save & Apply Now').",
            style="CardMuted.TLabel",
        ).pack(side="top", anchor="w", pady=(0, 8))

        text_wrap = ttk.Frame(frame, style="Card.TFrame")
        text_wrap.pack(side="top", fill="both", expand=True)

        g_box = tk.Text(
            text_wrap,
            wrap="word",
            height=12,
            font=("Nirmala UI", 11),
            bg=self.bg_input,
            fg=self.fg_text,
            insertbackground="#ffffff",
            relief="flat",
            padx=10,
            pady=8,
        )
        g_scroll = ttk.Scrollbar(text_wrap, command=g_box.yview)
        g_box.configure(yscrollcommand=g_scroll.set)
        g_box.pack(side="left", fill="both", expand=True)
        g_scroll.pack(side="right", fill="y")
        g_box.insert("1.0", initial_text)

        def save_glossary(apply_now=False):
            try:
                with open(GLOSSARY_PATH, "w", encoding="utf-8") as f:
                    f.write(g_box.get("1.0", "end").rstrip() + "\n")
            except OSError as exc:
                messagebox.showerror("Save Error", str(exc), parent=dlg)
                return

            rules = load_glossary_rules()
            if apply_now and not self.is_running:
                total_fixes = 0
                start_ln = 2 if "doc_heading" in self.text_box.tag_names("1.0") else 1
                for wrong, right in rules:
                    pattern = re.compile(re.escape(wrong))
                    total_fixes += self._replace_pattern_in_textbox(pattern, right, start_line=start_ln)
                self.status_var.set(f"Glossary saved ({len(rules)} rule(s)) and applied ({total_fixes} replacement(s)).")
            else:
                self.status_var.set(f"Glossary saved to glossary.txt ({len(rules)} active rule(s)).")
            dlg.destroy()

        apply_btn = ttk.Button(
            btn_row,
            text="Save & Apply Now",
            style="Primary.TButton",
            command=lambda: save_glossary(True),
            state="disabled" if self.is_running else "normal",
        )
        apply_btn.pack(side="right")
        ttk.Button(btn_row, text="Save", style="Secondary.TButton", command=lambda: save_glossary(False)).pack(side="right", padx=(0, 8))
        ttk.Button(btn_row, text="Cancel", style="Secondary.TButton", command=dlg.destroy).pack(side="right", padx=(0, 8))

        dlg.minsize(500, 340)
        self._center_window(dlg, width=640, height=460, parent=self.root)
        dlg.deiconify()
        dlg.grab_set()
        g_box.focus_set()

    def _load_offline_nllb_model(self):
        """Load cached Meta NLLB-200 model (prefers 1.3B highest accuracy, falls back to 600M)."""
        with self._model_lock:
            if self.trans_model is not None and self.trans_model_id:
                return self.trans_model_id, self.trans_model

        for model_id in NLLB_MODELS:
            try:
                mdl = AutoModelForSeq2SeqLM.from_pretrained(model_id, local_files_only=True)
                mdl.eval()
                with self._model_lock:
                    self.trans_model = mdl
                    self.trans_model_id = model_id
                return model_id, mdl
            except Exception:
                continue

        raise RuntimeError(
            "Offline translator (NLLB-200) is not downloaded yet.\n\n"
            "Connect to the internet ONCE, activate your virtual environment, and run:\n"
            "python -c \"from transformers import AutoTokenizer, AutoModelForSeq2SeqLM; "
            "AutoTokenizer.from_pretrained('facebook/nllb-200-distilled-600M'); "
            "AutoModelForSeq2SeqLM.from_pretrained('facebook/nllb-200-distilled-600M'); "
            "print('NLLB 600M ready offline')\""
        )

    def open_translate_dialog(self):
        """
        Bidirectional offline translation window (Tamil <-> English, Malayalam <-> English,
        Hindi <-> English) with thread-safe UI snapshots, automatic RAM release, and
        anti-loop beam decoding.
        """
        if self.is_running:
            messagebox.showinfo(
                "Transcription in Progress",
                "Please wait for the active transcription to finish (or click Stop) before opening Translate.",
                parent=self.root,
            )
            return

        if self._translate_dlg is not None:
            try:
                if self._translate_dlg.winfo_exists():
                    self._translate_dlg.lift()
                    self._translate_dlg.focus_set()
                    return
            except tk.TclError:
                pass
            self._translate_dlg = None

        raw_content = self.text_box.get("1.0", "end").strip()
        if not raw_content:
            messagebox.showwarning("No Script to Translate", "Please transcribe or paste a script first.")
            return

        # Release ASR models from RAM before loading NLLB-200 so RAM stays low
        self._release_asr_models()

        dlg = tk.Toplevel(self.root)
        self._translate_dlg = dlg
        dlg.withdraw()
        dlg.title("Offline Bidirectional Translation — EPR-IndicASR Software")
        self._apply_window_icon(dlg)
        dlg.configure(bg=self.bg_main)
        dlg.minsize(520, 460)
        dlg.transient(self.root)

        trans_state = {"running": False, "stop": False, "closed": False, "prog_busy": False}

        def safe_dlg_after(fn):
            if trans_state["closed"] or self._closed:
                return
            try:
                if dlg.winfo_exists():
                    dlg.after(0, fn)
            except (tk.TclError, RuntimeError):
                pass

        def set_t_prog_busy(busy=True):
            if trans_state["closed"] or self._closed:
                return
            try:
                if not dlg.winfo_exists():
                    return
            except tk.TclError:
                return
            if busy:
                if not trans_state["prog_busy"]:
                    trans_state["prog_busy"] = True
                    t_prog.configure(mode="indeterminate", style="Custom.Horizontal.TProgressbar")
                    t_prog.start(14)
            else:
                if trans_state["prog_busy"]:
                    trans_state["prog_busy"] = False
                    t_prog.stop()
                    t_prog.configure(mode="determinate", value=0)

        def close_dialog():
            trans_state["closed"] = True
            trans_state["stop"] = True
            self._translate_dlg = None
            if not trans_state["running"]:
                threading.Thread(target=self._release_trans_model, daemon=True).start()
            try:
                dlg.destroy()
            except tk.TclError:
                pass

        dlg.protocol("WM_DELETE_WINDOW", close_dialog)

        # Top control card
        top_card = self._make_bordered_card(dlg, padx=14, pady=(12, 8), inner_pad=10)

        t_row1 = ttk.Frame(top_card, style="Card.TFrame")
        t_row1.pack(side="top", fill="x")

        t_stop_btn = ttk.Button(t_row1, text="Stop", style="Stop.TButton", state="disabled")
        t_stop_btn.pack(side="right", padx=(6, 0))
        HoverTooltip(t_stop_btn, "Stop translation safely after the current block.")

        t_start_btn = ttk.Button(t_row1, text="Translate Now", style="Primary.TButton")
        t_start_btn.pack(side="right")
        HoverTooltip(t_start_btn, "Start offline translation (your original transcript remains untouched).")

        ttk.Label(t_row1, text="From:", style="CardMuted.TLabel").pack(side="left")
        default_src = self.lang_var.get()
        if default_src not in NLLB_LANG_CODES:
            default_src = "Tamil (ta)"
        default_tgt = "Tamil (ta)" if default_src == "English (en)" else "English (en)"

        src_lang_var = tk.StringVar(value=default_src)
        tgt_lang_var = tk.StringVar(value=default_tgt)

        src_cb = ttk.Combobox(
            t_row1,
            textvariable=src_lang_var,
            values=list(NLLB_LANG_CODES.keys()),
            style="Slate.TCombobox",
            state="readonly",
            width=14,
        )
        src_cb.pack(side="left", padx=(6, 10))

        ttk.Label(t_row1, text="To:", style="CardMuted.TLabel").pack(side="left")
        tgt_cb = ttk.Combobox(
            t_row1,
            textvariable=tgt_lang_var,
            values=list(NLLB_LANG_CODES.keys()),
            style="Slate.TCombobox",
            state="readonly",
            width=14,
        )
        tgt_cb.pack(side="left", padx=(6, 8))

        def on_src_changed(event=None):
            if src_lang_var.get() == tgt_lang_var.get():
                tgt_lang_var.set("Tamil (ta)" if src_lang_var.get() == "English (en)" else "English (en)")

        src_cb.bind("<<ComboboxSelected>>", on_src_changed)

        t_row2 = ttk.Frame(top_card, style="Card.TFrame")
        t_row2.pack(side="top", fill="x", pady=(8, 0))

        ttk.Label(t_row2, text="Style:", style="CardMuted.TLabel").pack(side="left")
        merge_mode_var = tk.StringVar(value="Merged Sentences (Natural Grammar)")
        style_cb = ttk.Combobox(
            t_row2,
            textvariable=merge_mode_var,
            values=[
                "Merged Sentences (Natural Grammar)",
                "Line-by-Line (All Timestamps)",
            ],
            style="Slate.TCombobox",
            state="readonly",
            width=33,
        )
        style_cb.pack(side="left", padx=(6, 10))
        HoverTooltip(
            style_cb,
            "Pair consecutive lines of the same speaker into complete sentences for natural grammar.",
        )

        # Progress bar & status
        p_frame = ttk.Frame(dlg, style="Main.TFrame", padding=(14, 0, 14, 6))
        p_frame.pack(side="top", fill="x")
        t_prog = ttk.Progressbar(p_frame, style="Custom.Horizontal.TProgressbar", mode="determinate", maximum=100)
        t_prog.pack(fill="x", pady=(0, 4))
        t_status_var = tk.StringVar(value="Choose source & target language, then click 'Translate Now' (original script stays untouched).")
        t_status_lbl = tk.Label(
            p_frame,
            textvariable=t_status_var,
            bg=self.bg_main,
            fg=self.fg_muted,
            font=("Segoe UI", 9),
            justify="left",
            anchor="w",
            wraplength=820,
        )
        t_status_lbl.pack(anchor="w", fill="x")
        p_frame.bind("<Configure>", lambda e: t_status_lbl.configure(wraplength=max(240, e.width - 28)))

        # Responsive bottom export bar
        exp_bar = ttk.Frame(dlg, style="Main.TFrame", padding=(14, 6, 14, 12))
        exp_bar.pack(side="bottom", fill="x")

        t_exp_row1 = ttk.Frame(exp_bar, style="Main.TFrame")
        t_exp_row2 = ttk.Frame(exp_bar, style="Main.TFrame")
        t_exp_row3 = ttk.Frame(exp_bar, style="Main.TFrame")

        t_exp_c1 = ttk.Frame(t_exp_row1, style="Main.TFrame")
        t_exp_c1.pack(anchor="center")
        t_exp_c2 = ttk.Frame(t_exp_row2, style="Main.TFrame")
        t_exp_c2.pack(anchor="center")
        t_exp_c3 = ttk.Frame(t_exp_row3, style="Main.TFrame")
        t_exp_c3.pack(anchor="center")

        # Translated output editor
        out_card = self._make_bordered_card(dlg, padx=14, pady=(0, 6), inner_pad=8, side="top", fill="both", expand=True)
        out_box = tk.Text(
            out_card,
            wrap="word",
            font=("Nirmala UI", 12),
            bg=self.bg_input,
            fg=self.fg_text,
            insertbackground="#ffffff",
            selectbackground="#4c6ef5",
            selectforeground="#ffffff",
            relief="flat",
            padx=14,
            pady=12,
            spacing1=4,
            spacing3=6,
            undo=True,
        )
        out_box.tag_configure("doc_heading", font=("Nirmala UI", 14, "bold"), foreground="#ffffff", justify="center")
        out_scroll = ttk.Scrollbar(out_card, command=out_box.yview)
        out_box.configure(yscrollcommand=out_scroll.set)
        out_box.pack(side="left", fill="both", expand=True)
        out_scroll.pack(side="right", fill="y")

        def copy_translated():
            txt = out_box.get("1.0", "end").strip()
            if txt:
                dlg.clipboard_clear()
                dlg.clipboard_append(txt)
                t_status_var.set("Translation copied to clipboard.")

        def export_translated(ext):
            txt = out_box.get("1.0", "end").strip()
            if not txt:
                messagebox.showwarning("Nothing to Save", "Please run translation first.", parent=dlg)
                return
            base = os.path.splitext(os.path.basename(self.media_path))[0] if self.media_path else "transcript"
            tgt_tag = tgt_lang_var.get().split("(")[-1].rstrip(")").upper()
            self._write_export_content(txt, ext, default_name=f"{base}_{tgt_tag}", parent=dlg, source_box=out_box)

        t_btn_copy = ttk.Button(exp_bar, text="Copy Translation", style="Secondary.TButton", command=copy_translated)
        t_btn_docx = ttk.Button(exp_bar, text="Download .DOCX", style="Secondary.TButton", command=lambda: export_translated("docx"))
        t_btn_md = ttk.Button(exp_bar, text="Download .MD", style="Secondary.TButton", command=lambda: export_translated("md"))
        t_btn_srt = ttk.Button(exp_bar, text="Download .SRT", style="Secondary.TButton", command=lambda: export_translated("srt"))
        t_btn_odt = ttk.Button(exp_bar, text="Download .ODT", style="Secondary.TButton", command=lambda: export_translated("odt"))

        HoverTooltip(t_btn_copy, "Copy the translated script to your clipboard.")
        HoverTooltip(t_btn_docx, "Save translated document as Microsoft Word (.docx).")
        HoverTooltip(t_btn_md, "Save translated document as Markdown (.md).")
        HoverTooltip(t_btn_srt, "Save translated subtitles (.srt) using original timestamps.")
        HoverTooltip(t_btn_odt, "Save translated document as OpenDocument Text (.odt).")

        t_exp_buttons = [t_btn_copy, t_btn_docx, t_btn_md, t_btn_srt, t_btn_odt]
        t_exp_state = {"mode": None}

        def apply_t_exp_layout(mode):
            if mode == t_exp_state["mode"]:
                return
            t_exp_state["mode"] = mode
            for btn in t_exp_buttons:
                btn.pack_forget()
            t_exp_row1.pack_forget()
            t_exp_row2.pack_forget()
            t_exp_row3.pack_forget()

            if mode == 1:
                t_exp_row1.pack(side="top", fill="x")
                for btn in t_exp_buttons:
                    btn.pack(in_=t_exp_c1, side="left", padx=4)
            elif mode == 2:
                t_exp_row1.pack(side="top", fill="x")
                t_exp_row2.pack(side="top", fill="x", pady=(6, 0))
                for btn in t_exp_buttons[:3]:
                    btn.pack(in_=t_exp_c1, side="left", padx=4)
                for btn in t_exp_buttons[3:]:
                    btn.pack(in_=t_exp_c2, side="left", padx=4)
            else:
                t_exp_row1.pack(side="top", fill="x")
                t_exp_row2.pack(side="top", fill="x", pady=(6, 0))
                t_exp_row3.pack(side="top", fill="x", pady=(6, 0))
                for btn in t_exp_buttons[:2]:
                    btn.pack(in_=t_exp_c1, side="left", padx=4)
                for btn in t_exp_buttons[2:4]:
                    btn.pack(in_=t_exp_c2, side="left", padx=4)
                t_exp_buttons[4].pack(in_=t_exp_c3, side="left", padx=4)

        def on_t_exp_resize(event):
            if event.width >= 680:
                apply_t_exp_layout(1)
            elif event.width >= 430:
                apply_t_exp_layout(2)
            else:
                apply_t_exp_layout(3)

        apply_t_exp_layout(1)
        exp_bar.bind("<Configure>", on_t_exp_resize)

        def stop_translation():
            if trans_state["running"]:
                trans_state["stop"] = True
                t_status_var.set("Stopping safely after current block...")

        def run_translation(t_cfg):
            _set_current_thread_below_normal()
            t0 = time.time()
            src_choice = t_cfg["src_choice"]
            tgt_choice = t_cfg["tgt_choice"]
            src_code = NLLB_LANG_CODES.get(src_choice, "tam_Taml")
            tgt_code = NLLB_LANG_CODES.get(tgt_choice, "eng_Latn")
            tgt_short_name = tgt_choice.split(" (")[0]
            merge_sentences = t_cfg["merge_sentences"]
            glossary_rules = load_glossary_rules()

            all_lines = [ln.strip() for ln in t_cfg["full_text"].splitlines() if ln.strip()]
            if not all_lines:
                trans_state["running"] = False
                safe_dlg_after(lambda: set_t_prog_busy(False))
                safe_dlg_after(lambda: t_start_btn.config(state="normal"))
                safe_dlg_after(lambda: t_stop_btn.config(state="disabled"))
                return

            has_heading = t_cfg["has_heading"]
            title_line = all_lines[0] if has_heading else f"{tgt_short_name} Translation"
            body_lines = all_lines[1:] if has_heading else all_lines
            blocks = build_translation_blocks(body_lines, merge_sentences=merge_sentences)

            try:
                safe_dlg_after(lambda: set_t_prog_busy(True))
                safe_dlg_after(lambda: t_status_var.set("Initializing offline translation engine..."))
                _ensure_ml_libs()

                if trans_state["stop"] or trans_state["closed"]:
                    return

                if src_code in ("tam_Taml", "mal_Mlym", "hin_Deva"):
                    sample_text = " ".join(b for _, b in blocks[:5])
                    if sample_text and not any(ch in sample_text for ch in ".?!।"):
                        safe_dlg_after(lambda: t_status_var.set("Adding punctuation to source text for better translation..."))
                        time.sleep(0.04)
                        try:
                            p_mdl = self._load_cadence_if_enabled()
                            blocks = [
                                (pfx, self._apply_punctuation_safe(b, p_mdl) if b else b)
                                for pfx, b in blocks
                            ]
                        except Exception:
                            pass
                        finally:
                            self._release_punct_model()

                if trans_state["stop"] or trans_state["closed"]:
                    return

                safe_dlg_after(lambda: t_status_var.set("Loading offline NLLB-200 translation model..."))
                time.sleep(0.04)
                model_id, mdl = self._load_offline_nllb_model()
                tok = AutoTokenizer.from_pretrained(model_id, src_lang=src_code, local_files_only=True)
                tgt_bos_id = tok.convert_tokens_to_ids(tgt_code)

                if trans_state["stop"] or trans_state["closed"]:
                    return

                short_mdl = "NLLB-1.3B" if "1.3B" in model_id else "NLLB-600M"
                safe_dlg_after(lambda: set_t_prog_busy(False))
                safe_dlg_after(
                    lambda: (
                        out_box.delete("1.0", "end"),
                        out_box.insert("1.0", f"{title_line} ({tgt_short_name})\n", "doc_heading"),
                    )
                )

                total = max(1, len(blocks))
                for idx, (prefix, body) in enumerate(blocks):
                    if trans_state["stop"] or trans_state["closed"]:
                        safe_dlg_after(
                            lambda i=idx, tot=total: t_status_var.set(
                                f"Stopped at block {i}/{tot}. Partial translation preserved."
                            )
                        )
                        break

                    pct = int((idx / total) * 100)
                    elapsed = format_clock(time.time() - t0)
                    safe_dlg_after(lambda p=pct: t_prog.configure(value=p))
                    safe_dlg_after(
                        lambda i=idx, tot=total, el=elapsed: t_status_var.set(
                            f"[{short_mdl}] Translating {i + 1} of {tot} ({src_choice} → {tgt_choice})  •  Elapsed: {el}"
                        )
                    )

                    if body:
                        inputs = tok(body, return_tensors="pt", truncation=True, max_length=320)
                        in_tokens = int(inputs["input_ids"].shape[1])
                        dyn_max_tokens = min(320, max(48, int(in_tokens * 2.2) + 20))
                        with torch.no_grad():
                            gen = mdl.generate(
                                **inputs,
                                forced_bos_token_id=tgt_bos_id,
                                max_new_tokens=dyn_max_tokens,
                                num_beams=4,
                                no_repeat_ngram_size=3,
                                repetition_penalty=1.18,
                                early_stopping=True,
                            )
                        translated_text = tok.batch_decode(gen, skip_special_tokens=True)[0].strip()
                        translated_text = clean_repeated_phrases(translated_text)
                        translated_text = apply_glossary(translated_text, glossary_rules)
                    else:
                        translated_text = ""

                    final_line = (prefix + translated_text).strip()
                    if final_line:
                        safe_dlg_after(
                            lambda ln=final_line: (out_box.insert("end-1c", "\n" + ln), out_box.see("end"))
                        )
                else:
                    elapsed = format_clock(time.time() - t0)
                    safe_dlg_after(lambda: t_prog.configure(value=100, style="Completed.Horizontal.TProgressbar"))
                    safe_dlg_after(
                        lambda tot=total, el=elapsed: t_status_var.set(
                            f"Completed! Translated {tot} block(s) ({src_choice} → {tgt_choice}) in {el} ({short_mdl})."
                        )
                    )

            except Exception as exc:
                _log_error("Offline Translation", exc)
                err_msg = str(exc)
                safe_dlg_after(lambda: set_t_prog_busy(False))
                safe_dlg_after(lambda: messagebox.showerror("Offline Translation Error", err_msg, parent=dlg))
                safe_dlg_after(lambda: t_status_var.set("Translation could not run — check message details."))
            finally:
                trans_state["running"] = False
                if trans_state["closed"]:
                    self._release_trans_model()
                else:
                    safe_dlg_after(lambda: set_t_prog_busy(False))
                    safe_dlg_after(lambda: t_start_btn.config(state="normal"))
                    safe_dlg_after(lambda: t_stop_btn.config(state="disabled"))

        def start_translation():
            if trans_state["running"]:
                return
            src_choice = src_lang_var.get()
            tgt_choice = tgt_lang_var.get()
            if src_choice == tgt_choice:
                messagebox.showwarning("Same Language", "Please choose two different languages.", parent=dlg)
                return

            full_text = self.text_box.get("1.0", "end").strip()
            if not full_text:
                messagebox.showwarning("No Script to Translate", "The transcript editor is currently empty.", parent=dlg)
                return

            lines_snap = [ln.strip() for ln in full_text.splitlines() if ln.strip()]
            t_cfg = {
                "src_choice": src_choice,
                "tgt_choice": tgt_choice,
                "merge_sentences": "Merged" in merge_mode_var.get(),
                "full_text": full_text,
                "has_heading": self._has_doc_heading(self.text_box, lines_snap),
            }

            trans_state["running"] = True
            trans_state["stop"] = False
            t_start_btn.config(state="disabled")
            t_stop_btn.config(state="normal")
            set_t_prog_busy(True)
            t_status_var.set("Preparing translation...")
            dlg.update_idletasks()
            threading.Thread(target=run_translation, args=(t_cfg,), daemon=True).start()

        t_start_btn.config(command=start_translation)
        t_stop_btn.config(command=stop_translation)

        self._center_window(dlg, width=920, height=660, parent=self.root)
        dlg.deiconify()
        dlg.lift()
        dlg.focus_set()

    def _apply_export_layout(self, mode):
        if mode == self._export_layout_mode:
            return
        self._export_layout_mode = mode
        for btn in self.export_buttons:
            btn.pack_forget()
        self.exp_row1.pack_forget()
        self.exp_row2.pack_forget()
        self.exp_row3.pack_forget()

        if mode == 1:
            self.exp_row1.pack(side="top", fill="x")
            for btn in self.export_buttons:
                btn.pack(in_=self.exp_center1, side="left", padx=4)
        elif mode == 2:
            self.exp_row1.pack(side="top", fill="x")
            self.exp_row2.pack(side="top", fill="x", pady=(6, 0))
            for btn in self.export_buttons[:3]:
                btn.pack(in_=self.exp_center1, side="left", padx=4)
            for btn in self.export_buttons[3:]:
                btn.pack(in_=self.exp_center2, side="left", padx=4)
        else:
            self.exp_row1.pack(side="top", fill="x")
            self.exp_row2.pack(side="top", fill="x", pady=(6, 0))
            self.exp_row3.pack(side="top", fill="x", pady=(6, 0))
            for btn in self.export_buttons[:2]:
                btn.pack(in_=self.exp_center1, side="left", padx=4)
            for btn in self.export_buttons[2:4]:
                btn.pack(in_=self.exp_center2, side="left", padx=4)
            self.export_buttons[4].pack(in_=self.exp_center3, side="left", padx=4)

    def _on_export_resize(self, event):
        if event.width >= 720:
            self._apply_export_layout(1)
        elif event.width >= 460:
            self._apply_export_layout(2)
        else:
            self._apply_export_layout(3)

    def _prepare_playback_worker(self, token, media_path, start_offset, boost_quiet, on_ready=None):
        """Extract 16 kHz mono playback WAV in the background without blocking the UI thread."""
        _set_current_thread_below_normal()
        ffmpeg_bin = find_ffmpeg()
        if not ffmpeg_bin:
            def _missing():
                if token == self._prep_token and not self.is_running:
                    self.is_extracting = False
                    self.status_var.set("FFmpeg missing — place ffmpeg.exe in the app folder or system PATH.")
            self._safe_after(_missing)
            return

        new_wav = self._new_temp_wav_path()
        cmd = self._build_ffmpeg_extract_cmd(ffmpeg_bin, new_wav, start_offset, boost_quiet, source_path=media_path)
        try:
            subprocess.run(cmd, check=True, creationflags=NO_WINDOW_FLAGS)
        except Exception as exc:
            _log_error("Playback WAV extraction", exc)
            if os.path.exists(new_wav):
                try:
                    os.remove(new_wav)
                except OSError:
                    pass

            def _failed():
                if token == self._prep_token and not self.is_running:
                    self.is_extracting = False
                    self.status_var.set("Media file selected. Click 'Transcribe' to start.")

            self._safe_after(_failed)
            return

        def _finish():
            if token != self._prep_token or self.is_running or self.media_path != media_path:
                if os.path.exists(new_wav):
                    try:
                        os.remove(new_wav)
                    except OSError:
                        pass
                return
            self.is_extracting = False
            self.playback_wav_meta = (media_path, start_offset, boost_quiet)
            if self._load_playback_wav(new_wav):
                self.status_var.set("Audio ready in play deck. Click 'Play' to preview or 'Transcribe' to start.")
                if callable(on_ready):
                    on_ready()

        self._safe_after(_finish)

    def clear_all_state(self):
        """Reset uploaded file, playback deck, and transcript editor back to initial startup state."""
        if self.is_running:
            self.status_var.set("Stop active transcription before clearing.")
            return

        self._prep_token += 1
        self.is_extracting = False
        self.player.stop()
        self.player.close()

        self.play_btn.config(text="▶ Play")
        self.time_lbl.config(text="00:00 / 00:00")
        self.seek_var.set(0.0)
        self.seek_scale.configure(to=100.0)

        self.media_path = ""
        self.playback_wav = ""
        self.playback_wav_meta = None
        self.autosave_path = ""
        self.start_offset_sec = 0.0
        self.start_from_var.set("00:00:00")
        self._clear_segments()

        self.file_name_lbl.config(text=INITIAL_FILE_TITLE)
        self.file_meta_lbl.config(text=INITIAL_FILE_META)

        if self.find_bar_visible:
            self.toggle_find_bar()
        self.find_var.set("")
        self.replace_var.set("")

        self.text_box.delete("1.0", "end")
        self._set_progress_busy(False)
        self.progress.configure(value=0, style="Custom.Horizontal.TProgressbar")
        self.status_var.set(INITIAL_STATUS)

        threading.Thread(target=self._cleanup_old_wavs, daemon=True).start()

    def select_file(self):
        if self.is_running:
            return
        path = filedialog.askopenfilename(
            title="Select Audio or Video Recording (Tamil, English, Malayalam, Hindi)",
            filetypes=[
                (
                    "Audio & Video Files",
                    "*.mp4 *.mkv *.mov *.avi *.webm *.flv *.wmv *.flac *.m4a *.wav *.mp3 *.ogg *.aac *.opus *.wma",
                ),
                ("Audio Recordings", "*.flac *.m4a *.wav *.mp3 *.ogg *.aac *.opus *.wma"),
                ("Video Files", "*.mp4 *.mkv *.mov *.avi *.webm *.flv *.wmv"),
                ("All Files", "*.*"),
            ],
        )
        if path:
            self._prep_token += 1
            current_token = self._prep_token

            self.player.close()
            self.play_btn.config(text="▶ Play")
            self.time_lbl.config(text="00:00 / 00:00")
            self.seek_var.set(0.0)
            self._clear_segments()
            self.playback_wav = ""
            self.playback_wav_meta = None

            self.media_path = path
            self.start_offset_sec = 0.0
            self.start_from_var.set("00:00:00")
            size_mb = os.path.getsize(path) / (1024 * 1024)
            base_title = os.path.splitext(os.path.basename(path))[0]
            self.file_name_lbl.config(text=os.path.basename(path))
            self.file_meta_lbl.config(text=f"{size_mb:.1f} MB  •  {os.path.dirname(path)}")

            self.text_box.delete("1.0", "end")
            self.text_box.insert("1.0", base_title + "\n", "doc_heading")

            self._set_progress_busy(False)
            self.progress.configure(value=0, style="Custom.Horizontal.TProgressbar")
            self.is_extracting = True
            self.status_var.set("Preparing audio for play deck...")

            threading.Thread(target=self._cleanup_old_wavs, daemon=True).start()
            threading.Thread(
                target=self._prepare_playback_worker,
                args=(current_token, path, 0.0, self.boost_quiet_var.get()),
                daemon=True,
            ).start()

    def extract_lossless_audio(self):
        """Convert & save lossless audio (.FLAC default, .WAV, or 320k .MP3) without affecting transcription."""
        if not self.media_path or not os.path.exists(self.media_path):
            messagebox.showwarning("No Media Selected", "Please select an audio or video file first.")
            return
        if self.is_saving_audio:
            self.status_var.set("Audio conversion already in progress...")
            return

        ffmpeg_bin = find_ffmpeg()
        if not ffmpeg_bin:
            messagebox.showerror(
                "FFmpeg Missing",
                "Could not find FFmpeg. Place ffmpeg.exe in the application folder or install FFmpeg into your system PATH.",
            )
            return

        base_name = os.path.splitext(os.path.basename(self.media_path))[0]
        save_path = filedialog.asksaveasfilename(
            parent=self.root,
            title="Save Extracted Audio (Lossless FLAC Recommended)",
            defaultextension=".flac",
            initialfile=f"{base_name}.flac",
            filetypes=[
                ("FLAC Lossless Audio (Recommended)", "*.flac"),
                ("WAV Uncompressed Lossless Audio", "*.wav"),
                ("MP3 High-Quality Audio (320 kbps)", "*.mp3"),
            ],
        )
        if not save_path:
            return

        ext = os.path.splitext(save_path)[1].lower()
        cmd = [ffmpeg_bin, "-hide_banner", "-loglevel", "error", "-y", "-i", self.media_path, "-vn"]
        if ext == ".wav":
            cmd.extend(["-c:a", "pcm_s16le", save_path])
        elif ext == ".mp3":
            cmd.extend(["-c:a", "libmp3lame", "-b:a", "320k", save_path])
        else:
            cmd.extend(["-c:a", "flac", "-compression_level", "5", save_path])

        self.is_saving_audio = True
        self.save_audio_btn.config(state="disabled")
        if not self.is_running:
            self.status_var.set(f"Extracting full-quality audio to {os.path.basename(save_path)}...")

        def _convert_worker():
            _set_current_thread_below_normal()
            try:
                subprocess.run(cmd, check=True, creationflags=NO_WINDOW_FLAGS)

                def _on_ok():
                    if not self.is_running:
                        self.status_var.set(f"Saved audio: {os.path.basename(save_path)}")
                    messagebox.showinfo("Audio Saved", f"Audio saved without quality loss to:\n{save_path}", parent=self.root)

                self._safe_after(_on_ok)
            except Exception as exc:
                _log_error("Audio Conversion", exc)
                err_msg = str(exc)
                self._safe_after(lambda: messagebox.showerror("Audio Conversion Error", err_msg, parent=self.root))
                if not self.is_running:
                    self._safe_after(self.status_var.set, "Audio conversion failed.")
            finally:
                self.is_saving_audio = False
                self._safe_after(lambda: self.save_audio_btn.config(state="normal"))

        threading.Thread(target=_convert_worker, daemon=True).start()

    def request_stop(self):
        if self.is_running:
            self.stop_requested = True
            self.status_var.set("Stopping safely after current step (auto-save preserved)...")

    def append_segment(self, real_start, real_end, audio_start, audio_end, line):
        clean_line = " ".join(line.splitlines()).strip()
        if not clean_line:
            return
        self.text_box.insert("end-1c", "\n" + clean_line)
        line_num = int(self.text_box.index("end-1c").split(".")[0])
        mark_name = f"epr_seg_{self._seg_counter}"
        self._seg_counter += 1
        self.text_box.mark_set(mark_name, f"{line_num}.0")
        self.text_box.mark_gravity(mark_name, "left")
        self.segments.append(
            {
                "mark": mark_name,
                "start": real_start,
                "end": real_end,
                "audio_start": audio_start,
                "audio_end": audio_end,
            }
        )
        self.text_box.see("end")

        if self.autosave_path:
            try:
                with open(self.autosave_path, "a", encoding="utf-8") as f:
                    f.write(clean_line + "\n")
            except OSError:
                pass

    def copy_all(self):
        content = self.text_box.get("1.0", "end").strip()
        if content:
            self.root.clipboard_clear()
            self.root.clipboard_append(content)
            self.status_var.set("Transcription copied to clipboard.")

    def _build_ffmpeg_extract_cmd(self, ffmpeg_bin, out_wav, start_offset, boost_quiet, source_path=None):
        src = source_path or self.media_path
        cmd = [ffmpeg_bin, "-hide_banner", "-loglevel", "error", "-y"]
        if start_offset > 0:
            cmd.extend(["-ss", f"{start_offset:.3f}"])
        cmd.extend(["-i", src, "-vn"])
        if boost_quiet:
            cmd.extend(
                [
                    "-af",
                    "highpass=f=85,lowpass=f=7600,afftdn=nf=-25:tn=1,"
                    "dynaudnorm=f=100:g=5:p=0.92:m=25.0:s=3.0:b=1,alimiter=limit=0.95:attack=5:release=50",
                ]
            )
        else:
            cmd.extend(["-af", "highpass=f=85,lowpass=f=7600"])
        cmd.extend(["-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", out_wav])
        return cmd

    def _load_playback_wav(self, wav_path):
        if not wav_path or not os.path.exists(wav_path):
            return False
        try:
            self.player.load(wav_path)
        except Exception as exc:
            _log_error("WAV playback open", exc)
            self.playback_wav = ""
            if not self.is_running:
                self.status_var.set(f"Audio deck warning: {exc}")
            return False

        self.playback_wav = wav_path
        self.seek_scale.configure(to=max(100.0, float(self.player.duration_ms)))
        total_real = (self.player.duration_ms / 1000.0) + self.start_offset_sec
        self.time_lbl.config(text=f"{format_clock(self.start_offset_sec)} / {format_clock(total_real)}")
        threading.Thread(target=self._cleanup_old_wavs, args=(wav_path,), daemon=True).start()
        return True

    def _ensure_playback_loaded(self, on_ready=None):
        """Ensure playback WAV is open; if extraction is needed, run asynchronously without freezing the UI."""
        if self.is_extracting:
            self.status_var.set("Preparing audio for play deck — please wait a moment...")
            return False
        if self.player.is_open:
            return True
        if not self.media_path:
            messagebox.showwarning("No Media Selected", "Please select an audio or video file first.")
            return False
        if self.playback_wav and os.path.exists(self.playback_wav):
            return self._load_playback_wav(self.playback_wav)

        ffmpeg_bin = find_ffmpeg()
        if not ffmpeg_bin:
            messagebox.showerror(
                "FFmpeg Missing",
                "Could not find FFmpeg. Place ffmpeg.exe in the application folder or install FFmpeg into your system PATH.",
            )
            return False

        self._prep_token += 1
        token = self._prep_token
        self.is_extracting = True
        self.status_var.set("Extracting audio track for playback...")
        threading.Thread(
            target=self._prepare_playback_worker,
            args=(token, self.media_path, self.start_offset_sec, self.boost_quiet_var.get(), on_ready),
            daemon=True,
        ).start()
        return False

    def toggle_play_pause(self):
        if self.is_extracting:
            self.status_var.set("Preparing audio for play deck — please wait a moment...")
            return
        if self.player.is_playing:
            self.player.pause()
            self.play_btn.config(text="▶ Play")
        else:
            def _start_playing():
                self.player.play()
                self.play_btn.config(text="⏸ Pause")

            if self._ensure_playback_loaded(on_ready=_start_playing):
                _start_playing()

    def seek_relative(self, delta_ms):
        """Seek audio backward (-3000 ms) or forward (+3000 ms) via Left/Right arrow keys."""
        if self.is_extracting or not self.media_path:
            return

        def _do_seek():
            cur_ms = self.player.get_position_ms()
            max_ms = max(0, self.player.duration_ms - 50)
            target_ms = max(0, min(max_ms, cur_ms + delta_ms))
            if self.player.is_playing:
                self.player.play(start_ms=target_ms)
            else:
                self.player.seek_to(target_ms)
            self.seek_var.set(float(target_ms))
            pos_s = target_ms / 1000.0
            total_s = self.player.duration_ms / 1000.0
            self.time_lbl.config(text=f"{format_clock(pos_s + self.start_offset_sec)} / {format_clock(total_s + self.start_offset_sec)}")
            self._sync_highlight_to_time(pos_s, scroll=True)

        if self._ensure_playback_loaded(on_ready=_do_seek):
            _do_seek()

    def stop_audio(self):
        self.player.stop()
        self.play_btn.config(text="▶ Play")
        self.seek_var.set(0.0)
        if self.player.is_open:
            total_s = self.player.duration_ms / 1000.0
            self.time_lbl.config(text=f"{format_clock(self.start_offset_sec)} / {format_clock(total_s + self.start_offset_sec)}")
        else:
            self.time_lbl.config(text="00:00 / 00:00")
        self._highlight_line(-1, scroll=False)

    def _get_segment_for_line(self, line_num):
        """Return matching audio segment by live mark (works even without [MM:SS]) or timestamp prefix."""
        if line_num < 1:
            return None
        line_text = self.text_box.get(f"{line_num}.0", f"{line_num}.end").strip()
        if not line_text:
            return None
        if line_num == 1 and "doc_heading" in self.text_box.tag_names("1.0") and not TS_PREFIX_RE.match(line_text):
            return None

        for seg in self.segments:
            if self._seg_line_num(seg) == line_num:
                return {**seg, "line_num": line_num}

        m = TS_PREFIX_RE.match(line_text)
        if m:
            try:
                real_s = parse_timestamp_to_sec(m.group(1))
                audio_s = max(0.0, real_s - self.start_offset_sec)
                return {
                    "line_num": line_num,
                    "start": real_s,
                    "end": real_s + 5.0,
                    "audio_start": audio_s,
                    "audio_end": audio_s + 5.0,
                }
            except ValueError:
                return None
        return None

    def play_cursor_line(self):
        if self.is_extracting:
            self.status_var.set("Preparing audio for play deck — please wait a moment...")
            return
        if not self.segments:
            self.toggle_play_pause()
            return

        cursor_line = int(self.text_box.index("insert").split(".")[0])
        target_seg = self._get_segment_for_line(cursor_line)
        if target_seg is None:
            self.status_var.set("Click on a transcript line first, or press Play.")
            return

        def _play_seg():
            start_ms = int(target_seg["audio_start"] * 1000)
            self.player.play(start_ms=start_ms)
            self.play_btn.config(text="⏸ Pause")
            self.seek_var.set(float(start_ms))
            total_s = self.player.duration_ms / 1000.0
            self.time_lbl.config(text=f"{format_clock(target_seg['start'])} / {format_clock(total_s + self.start_offset_sec)}")
            self._highlight_line(target_seg["line_num"], scroll=False)

        if self._ensure_playback_loaded(on_ready=_play_seg):
            _play_seg()

    def on_double_click_line(self, event):
        """
        Double-click plays audio on any tracked or timestamped transcript line.
        Double-clicking the top heading selects words normally.
        """
        clicked_index = self.text_box.index(f"@{event.x},{event.y}")
        clicked_line = int(clicked_index.split(".")[0])
        if self._get_segment_for_line(clicked_line) is None:
            return None
        self.text_box.mark_set("insert", clicked_index)
        self.play_cursor_line()
        return "break"

    def on_seek_press(self, event):
        self.is_seeking = True

    def on_seek_release(self, event):
        self.is_seeking = False
        if not self.media_path:
            self.seek_var.set(0.0)
            return
        target_ms = int(self.seek_var.get())

        def _apply_seek():
            self.player.seek_to(target_ms)
            pos_s = target_ms / 1000.0
            total_s = self.player.duration_ms / 1000.0
            self.time_lbl.config(text=f"{format_clock(pos_s + self.start_offset_sec)} / {format_clock(total_s + self.start_offset_sec)}")
            self._sync_highlight_to_time(pos_s, scroll=True)

        if self._ensure_playback_loaded(on_ready=_apply_seek):
            _apply_seek()

    def _highlight_line(self, line_num, scroll=True):
        if line_num == self.active_line_num:
            return
        self.text_box.tag_remove("active_line", "1.0", "end")
        self.active_line_num = line_num
        if line_num >= 1:
            try:
                self.text_box.tag_add("active_line", f"{line_num}.0", f"{line_num}.end")
                if scroll:
                    self.text_box.see(f"{line_num}.0")
            except tk.TclError:
                pass

    def _sync_highlight_to_time(self, current_audio_sec, scroll=True):
        matched_line = -1
        for seg in self.segments:
            if seg["audio_start"] <= current_audio_sec < seg["audio_end"]:
                matched_line = self._seg_line_num(seg)
                break
        self._highlight_line(matched_line, scroll=scroll)

    def _poll_audio(self):
        if self._closed:
            return
        if self.player.is_open and self.player.is_playing:
            mode = self.player.get_mode()
            pos_ms = self.player.get_position_ms()
            pos_s = pos_ms / 1000.0
            total_s = self.player.duration_ms / 1000.0

            if not self.is_seeking:
                self.seek_var.set(float(pos_ms))
                self.time_lbl.config(text=f"{format_clock(pos_s + self.start_offset_sec)} / {format_clock(total_s + self.start_offset_sec)}")

            self._sync_highlight_to_time(pos_s, scroll=True)

            if mode == "stopped" or pos_ms >= max(0, self.player.duration_ms - 80):
                self.player.is_playing = False
                self.play_btn.config(text="▶ Play")
                self._highlight_line(-1, scroll=False)

        self._poll_job = self.root.after(150, self._poll_audio)

    def _load_cadence_if_enabled(self):
        """
        Load AI4Bharat Cadence-Fast offline with an in-memory guard for transformers v5+
        where Gemma3ForTokenClassification replaces lm_head with nn.Sequential and
        requires bidirectional attention.
        """
        with self._model_lock:
            if self.punct_model is not None:
                return self.punct_model
        try:
            try:
                from Cadence import PunctuationModel
            except ImportError:
                from cadence import PunctuationModel
        except ImportError:
            raise RuntimeError(
                "Offline Indic Punctuation ('cadence-punctuation') is not installed yet.\n\n"
                "Uncheck 'Indic Punctuation' to transcribe immediately, or install AI4Bharat Cadence-Fast once while online."
            )

        local_dir = os.path.join(APP_DIR, "models", "Cadence-Fast")
        kwargs = {"model": "Cadence-Fast", "cpu": True}
        if os.path.isdir(local_dir):
            kwargs["model_path"] = local_dir

        orig_mark_tied = PreTrainedModel.mark_tied_weights_as_initialized

        def _safe_mark_tied(mdl, loading_info):
            if isinstance(getattr(mdl, "lm_head", None), torch.nn.Sequential):
                tied = getattr(mdl, "_tied_weights_keys", None)
                if isinstance(tied, dict):
                    mdl._tied_weights_keys = {
                        k: v for k, v in tied.items() if not str(k).startswith("lm_head.")
                    }
                elif isinstance(tied, (list, tuple, set)):
                    mdl._tied_weights_keys = [
                        k for k in tied if not str(k).startswith("lm_head.")
                    ]
                if "all_tied_weights_keys" in mdl.__dict__ and isinstance(mdl.__dict__["all_tied_weights_keys"], dict):
                    mdl.__dict__["all_tied_weights_keys"] = {
                        k: v for k, v in mdl.__dict__["all_tied_weights_keys"].items()
                        if not str(k).startswith("lm_head.")
                    }
            return orig_mark_tied(mdl, loading_info)

        PreTrainedModel.mark_tied_weights_as_initialized = _safe_mark_tied
        try:
            try:
                loaded = PunctuationModel(**kwargs, d_type="float32")
            except TypeError:
                loaded = PunctuationModel(**kwargs)
        finally:
            PreTrainedModel.mark_tied_weights_as_initialized = orig_mark_tied

        inner_mdl = getattr(loaded, "model", None)
        if inner_mdl is not None:
            for obj in (inner_mdl, getattr(inner_mdl, "model", None)):
                if obj is None:
                    continue
                cfg = getattr(obj, "config", None)
                if cfg is not None:
                    if hasattr(cfg, "use_bidirectional_attention"):
                        cfg.use_bidirectional_attention = True
                    if hasattr(cfg, "is_causal"):
                        cfg.is_causal = False
            for mod in inner_mdl.modules():
                if hasattr(mod, "is_causal"):
                    mod.is_causal = False

        with self._model_lock:
            self.punct_model = loaded
        return loaded

    def _apply_punctuation_safe(self, text, punct_model):
        if punct_model is None or not text:
            return text
        try:
            out = punct_model.punctuate([text], batch_size=1)
            if isinstance(out, list) and out:
                return sanitize_punctuated_text(out[0].strip())
            if isinstance(out, str):
                return sanitize_punctuated_text(out.strip())
        except Exception:
            pass
        return text

    def _prepare_speech_tensor(self, arr, sr):
        """
        Normalize active speech using 90th-percentile frame RMS + soft click limiting,
        so a mic tap/pop at the start or end of a recording never suppresses quiet speech.
        """
        clean = np.ascontiguousarray(arr, dtype=np.float32)
        if len(clean) == 0:
            return torch.zeros((1, 1), dtype=torch.float32)

        clean = clean - float(np.mean(clean))

        frame_len = max(1, int(sr * 0.05))
        n_frames = len(clean) // frame_len
        if n_frames >= 2:
            frames = clean[: n_frames * frame_len].reshape(n_frames, frame_len)
            frame_rms = np.sqrt(np.mean(frames ** 2, axis=1))
            active_rms = float(np.percentile(frame_rms, 90))
        else:
            active_rms = float(np.sqrt(np.mean(clean ** 2)))

        if active_rms > 0.0002:
            gain = min(65.0, 0.14 / active_rms)
            if gain > 1.15:
                clean = np.tanh(clean * gain).astype(np.float32)

        pk = float(np.max(np.abs(clean)))
        if 0.0004 < pk < 0.75:
            clean = (clean * (0.88 / pk)).astype(np.float32)

        return torch.from_numpy(clean).unsqueeze(0)

    def _decode_indic_chunk(self, chunk, sr, lang, decoder, indic_model):
        """
        Decode an Indic audio chunk with multi-stage CTC safety nets:
        1. RMS-based speech normalization (immune to start/end mic clicks)
        2. Automatic CTC fallback if RNN-T returns blank or drops words
        3. Two-half + sliding-window CTC rescue for stubborn opening/closing clips
        """
        def _infer_single(arr, dec_mode):
            wav_tensor = self._prepare_speech_tensor(arr, sr)
            with torch.no_grad():
                return indic_model(wav_tensor, lang, dec_mode).strip()

        rms = float(np.sqrt(np.mean(chunk ** 2))) if len(chunk) else 0.0
        peak = float(np.max(np.abs(chunk))) if len(chunk) else 0.0
        if peak < 0.0002 and rms < 0.0001:
            return ""

        text = _infer_single(chunk, decoder)
        dur_sec = len(chunk) / float(sr)

        if decoder == "rnnt" and (not text or (dur_sec >= 3.0 and len(text) < 4)):
            ctc_text = _infer_single(chunk, "ctc")
            if len(ctc_text) > len(text):
                text = ctc_text

        if not text and dur_sec >= 1.2:
            mid = len(chunk) // 2
            ov = int(sr * 0.25)
            pad = np.zeros(int(sr * 0.20), dtype=np.float32)
            part1 = np.concatenate([pad, chunk[: min(len(chunk), mid + ov)], pad])
            part2 = np.concatenate([pad, chunk[max(0, mid - ov) :], pad])
            t1 = _infer_single(part1, "ctc")
            t2 = _infer_single(part2, "ctc")
            t2 = dedupe_boundary_words(t1, t2)
            text = " ".join(p for p in (t1, t2) if p).strip()

        if not text and dur_sec >= 3.5:
            win = int(sr * 3.2)
            step = int(sr * 1.6)
            pad = np.zeros(int(sr * 0.20), dtype=np.float32)
            pieces = []
            prev_piece = ""
            for pos in range(0, len(chunk), step):
                sub = chunk[pos : min(len(chunk), pos + win)]
                if len(sub) < int(sr * 0.8):
                    break
                sub_txt = _infer_single(np.concatenate([pad, sub, pad]), "ctc")
                if sub_txt:
                    sub_txt = dedupe_boundary_words(prev_piece, sub_txt)
                    if sub_txt:
                        pieces.append(sub_txt)
                        prev_piece = sub_txt
            text = " ".join(pieces).strip()

        return text

    def _run_diarization(self, wav_path, speaker_choice):
        """Run offline Apache-2.0 CPU speaker diarization ('diarize')."""
        try:
            from diarize import diarize as run_diarize
        except ImportError:
            raise RuntimeError(
                "Multi-speaker engine ('diarize') is not installed yet.\n\n"
                "Switch Speakers to 'Single Speaker' to transcribe right now, OR install once while online:\n"
                "Activate your virtual environment and run:  pip install diarize"
            )

        num_spk = None
        m = re.match(r"^(\d+)\s+Speaker", speaker_choice)
        if m:
            num_spk = int(m.group(1))

        if num_spk is not None:
            result = run_diarize(wav_path, num_speakers=num_spk)
        else:
            result = run_diarize(wav_path)

        raw_segs = getattr(result, "segments", []) or []
        label_map = {}
        turns = []
        for s in raw_segs:
            raw_lbl = str(getattr(s, "speaker", "SPEAKER_00"))
            if raw_lbl not in label_map:
                label_map[raw_lbl] = f"Speaker {len(label_map) + 1}"
            friendly = label_map[raw_lbl]
            start_s = float(getattr(s, "start", 0.0))
            end_s = float(getattr(s, "end", start_s))
            if end_s <= start_s:
                continue
            if turns and turns[-1]["speaker"] == friendly and (start_s - turns[-1]["end"]) <= 0.8:
                turns[-1]["end"] = end_s
            else:
                turns.append({"start": start_s, "end": end_s, "speaker": friendly})
        return turns

    def _match_speaker_for_span(self, start_s, end_s, speaker_turns):
        if not speaker_turns:
            return ""
        best_spk = ""
        best_overlap = 0.0
        for turn in speaker_turns:
            ov = min(end_s, turn["end"]) - max(start_s, turn["start"])
            if ov > best_overlap:
                best_overlap = ov
                best_spk = turn["speaker"]
        if best_overlap > 0.0:
            return best_spk
        return "Speaker ?"

    def start_transcription(self):
        if self.is_running:
            return
        if not self.media_path:
            messagebox.showwarning("No Media Selected", "Please select an audio or video file first.")
            return

        if self._translate_dlg is not None:
            try:
                if self._translate_dlg.winfo_exists():
                    messagebox.showinfo(
                        "Close Translate Window",
                        "Please close the Translate window before starting a new transcription.",
                        parent=self.root,
                    )
                    self._translate_dlg.lift()
                    return
            except tk.TclError:
                self._translate_dlg = None

        try:
            offset_sec = parse_timestamp_to_sec(self.start_from_var.get())
        except ValueError as exc:
            messagebox.showwarning("Invalid Start Time", str(exc))
            return

        self._prep_token += 1

        boost_quiet = self.boost_quiet_var.get()
        reuse_wav = ""
        if (
            self.playback_wav
            and os.path.exists(self.playback_wav)
            and self.playback_wav_meta == (self.media_path, offset_sec, boost_quiet)
        ):
            reuse_wav = self.playback_wav

        self.start_offset_sec = offset_sec
        if self.player.is_playing:
            self.player.pause()
        if not reuse_wav:
            self.player.close()
            self.playback_wav = ""
            self.playback_wav_meta = None
        self.play_btn.config(text="▶ Play")
        self._clear_segments()

        self.is_running = True
        self.is_extracting = not bool(reuse_wav)
        self.stop_requested = False
        self._set_transcription_controls_state(running=True)
        self._set_progress_busy(True)
        self.status_var.set("Preparing transcription workspace...")

        existing_title = self.text_box.get("1.0", "1.end").strip()
        if not existing_title or TS_PREFIX_RE.match(existing_title):
            existing_title = os.path.splitext(os.path.basename(self.media_path))[0]
        self.text_box.delete("1.0", "end")
        self.text_box.insert("1.0", existing_title + "\n", "doc_heading")

        self.root.update_idletasks()

        cfg = {
            "media_path": self.media_path,
            "lang_choice": self.lang_var.get(),
            "use_high_quality": "RNN-T" in self.mode_var.get(),
            "include_ts": self.ts_var.get(),
            "boost_quiet": boost_quiet,
            "use_punct": self.punct_var.get(),
            "speaker_choice": self.speakers_var.get(),
            "start_offset": self.start_offset_sec,
            "existing_title": existing_title,
            "out_wav": reuse_wav or self._new_temp_wav_path(),
            "reused_wav": bool(reuse_wav),
        }
        threading.Thread(target=self.run_worker, args=(cfg,), daemon=True).start()

    def run_worker(self, cfg):
        _set_current_thread_below_normal()
        t0 = time.time()
        try:
            self._safe_after(self.status_var.set, "Initializing offline AI runtime...")
            _ensure_ml_libs()

            if self.stop_requested or self._closed:
                self._safe_after(self.status_var.set, "Transcription stopped.")
                return

            self._release_trans_model()
            if not cfg["reused_wav"]:
                self._cleanup_old_wavs(keep_path=cfg["out_wav"])

            glossary_rules = load_glossary_rules()
            safe_base = re.sub(r'[\\/:*?"<>|]+', "_", cfg["existing_title"])[:60] or "transcript"
            try:
                os.makedirs(AUTOSAVE_DIR, exist_ok=True)
                self.autosave_path = os.path.join(AUTOSAVE_DIR, f"autosave_{safe_base}.txt")
                with open(self.autosave_path, "w", encoding="utf-8") as f:
                    f.write(cfg["existing_title"] + "\n\n")
            except OSError:
                self.autosave_path = ""

            ffmpeg_bin = find_ffmpeg()
            if not ffmpeg_bin:
                raise RuntimeError(
                    "Could not find FFmpeg. Place ffmpeg.exe in the application folder or install FFmpeg into your system PATH."
                )

            lang_choice = cfg["lang_choice"]
            if "(ta)" in lang_choice:
                lang = "ta"
            elif "(en)" in lang_choice:
                lang = "en"
            elif "(ml)" in lang_choice:
                lang = "ml"
            else:
                lang = "hi"

            # Free the inactive speech engine when switching between English and Indic
            with self._model_lock:
                released_other = False
                if lang == "en":
                    if self.indic_model is not None or self.punct_model is not None:
                        self.indic_model = None
                        self.punct_model = None
                        released_other = True
                else:
                    if self.en_model is not None:
                        self.en_model = None
                        released_other = True
                    if not cfg["use_punct"] and self.punct_model is not None:
                        self.punct_model = None
                        released_other = True
            if released_other:
                gc.collect()

            media_path = cfg["media_path"]
            start_offset = cfg["start_offset"]
            boost_quiet = cfg["boost_quiet"]
            include_ts = cfg["include_ts"]
            use_high_quality = cfg["use_high_quality"]
            speaker_choice = cfg["speaker_choice"]
            out_wav = cfg["out_wav"]
            use_diarize = speaker_choice != "Single Speaker"

            if not cfg["reused_wav"]:
                prep_msg = "Extracting & boosting quiet voices (16 kHz mono)..." if boost_quiet else "Extracting clean 16 kHz mono audio..."
                if start_offset > 0:
                    prep_msg = f"Resuming from {format_clock(start_offset)} — " + prep_msg
                self._safe_after(self.status_var.set, prep_msg)
                time.sleep(0.04)

                cmd = self._build_ffmpeg_extract_cmd(
                    ffmpeg_bin, out_wav, start_offset, boost_quiet, source_path=media_path
                )
                subprocess.run(cmd, check=True, creationflags=NO_WINDOW_FLAGS)

                def _finish_extract():
                    self.is_extracting = False
                    self.playback_wav_meta = (media_path, start_offset, boost_quiet)
                    self._load_playback_wav(out_wav)

                self._safe_after(_finish_extract)
                time.sleep(0.04)
            else:
                self._safe_after(lambda: setattr(self, "is_extracting", False))

            if self.stop_requested or self._closed:
                self._safe_after(self.status_var.set, "Transcription stopped.")
                return

            audio, sr = sf.read(out_wav, dtype="float32")
            if getattr(audio, "ndim", 1) > 1:
                audio = np.mean(audio, axis=1).astype(np.float32)
            if len(audio) == 0:
                raise RuntimeError("No audio found after the specified Start From timestamp.")
            total_sec = len(audio) / sr
            real_total_sec = total_sec + start_offset

            speaker_turns = []
            if use_diarize:
                self._safe_after(self.status_var.set, f"Scanning full audio to identify speakers offline ({speaker_choice})...")
                time.sleep(0.04)
                speaker_turns = self._run_diarization(out_wav, speaker_choice)
                if not speaker_turns:
                    self._safe_after(self.status_var.set, "No distinct speaker turns detected; continuing with full audio...")

            if self.stop_requested or self._closed:
                self._safe_after(self.status_var.set, "Transcription stopped.")
                return

            if lang == "en":
                try:
                    from faster_whisper import WhisperModel
                except ImportError:
                    raise RuntimeError(
                        "English offline engine ('faster-whisper') is not installed.\n\n"
                        "Connect to the internet once, activate your virtual environment, and run:\n"
                        "pip install faster-whisper"
                    )

                with self._model_lock:
                    en_mdl = self.en_model
                if en_mdl is None:
                    self._safe_after(self.status_var.set, "Loading offline English model (small.en)...")
                    time.sleep(0.04)
                    en_mdl = WhisperModel(
                        "small.en",
                        device="cpu",
                        compute_type="int8",
                        cpu_threads=CPU_THREADS,
                        local_files_only=True,
                    )
                    with self._model_lock:
                        self.en_model = en_mdl

                if self.stop_requested or self._closed:
                    self._safe_after(self.status_var.set, "Transcription stopped.")
                    return

                beam = 5 if use_high_quality else 1
                self._safe_after(self._set_progress_busy, False)
                self._safe_after(self.status_var.set, "Transcribing English audio offline...")
                time.sleep(0.04)
                en_audio = np.ascontiguousarray(audio, dtype=np.float32)
                seg_iter, _ = en_mdl.transcribe(
                    en_audio,
                    language="en",
                    beam_size=beam,
                    vad_filter=True,
                    vad_parameters={"min_silence_duration_ms": 400},
                )

                rendered_idx = 0
                prev_clean_text = ""
                for seg in seg_iter:
                    if self.stop_requested or self._closed:
                        self._safe_after(
                            self.status_var.set,
                            f"Stopped at {format_clock(seg.start + start_offset)}. Partial transcript & auto-save preserved.",
                        )
                        break

                    pct = min(99, int((seg.end / max(0.1, total_sec)) * 100))
                    elapsed = format_clock(time.time() - t0)
                    self._safe_after(lambda p=pct: self.progress.configure(value=p))
                    self._safe_after(
                        self.status_var.set,
                        f"Transcribing English ({format_clock(seg.end + start_offset)} / {format_clock(real_total_sec)})  •  Elapsed: {elapsed}",
                    )

                    text = apply_glossary(seg.text.strip(), glossary_rules)
                    text = dedupe_boundary_words(prev_clean_text, text)
                    if text:
                        prev_clean_text = text
                        spk = self._match_speaker_for_span(seg.start, seg.end, speaker_turns) if speaker_turns else ""
                        prefix_parts = []
                        if include_ts:
                            prefix_parts.append(f"[{format_clock(seg.start + start_offset)}]")
                        if spk:
                            prefix_parts.append(f"{spk}:")
                        formatted = (" ".join(prefix_parts) + " " + text) if prefix_parts else text
                        self._safe_after(
                            self.append_segment,
                            seg.start + start_offset,
                            seg.end + start_offset,
                            seg.start,
                            seg.end,
                            formatted,
                        )
                        rendered_idx += 1
                else:
                    elapsed = format_clock(time.time() - t0)
                    self._safe_after(lambda: self.progress.configure(value=100, style="Completed.Horizontal.TProgressbar"))
                    if rendered_idx == 0:
                        self._safe_after(self.status_var.set, f"Completed in {elapsed} — no speech detected in this audio range.")
                    else:
                        self._safe_after(
                            self.status_var.set,
                            f"Completed! Transcribed {format_clock(total_sec)} English audio in {elapsed} (saved in autosaves\\).",
                        )

            else:
                punct_model = None
                if cfg["use_punct"]:
                    self._safe_after(self.status_var.set, "Loading AI4Bharat Cadence-Fast punctuation model offline...")
                    time.sleep(0.04)
                    punct_model = self._load_cadence_if_enabled()

                if self.stop_requested or self._closed:
                    self._safe_after(self.status_var.set, "Transcription stopped.")
                    return

                with self._model_lock:
                    indic_mdl = self.indic_model
                if indic_mdl is None:
                    self._safe_after(self.status_var.set, "Loading IIT Madras IndicConformer-600M offline...")
                    time.sleep(0.04)
                    indic_mdl = AutoModel.from_pretrained(
                        "ai4bharat/indic-conformer-600m-multilingual",
                        trust_remote_code=True,
                        local_files_only=True,
                    )
                    indic_mdl.eval()
                    with self._model_lock:
                        self.indic_model = indic_mdl

                if self.stop_requested or self._closed:
                    self._safe_after(self.status_var.set, "Transcription stopped.")
                    return

                ranges = build_continuous_chunks(
                    audio,
                    sr,
                    speaker_turns=speaker_turns,
                    min_sec=4.0,
                    max_sec=11.0,
                )

                decoder = "rnnt" if use_high_quality else "ctc"
                total_chunks = max(1, len(ranges))
                pad_samples = int(sr * 0.05)  # 50 ms margin protects word edges without repeating whole words
                edge_silence = np.zeros(int(sr * 0.20), dtype=np.float32)

                self._safe_after(self._set_progress_busy, False)

                rendered_idx = 0
                prev_clean_text = ""
                for idx, (s_samp, e_samp) in enumerate(ranges):
                    if self.stop_requested or self._closed:
                        self._safe_after(
                            self.status_var.set,
                            f"Stopped at phrase {idx}/{total_chunks} ({format_clock((s_samp / sr) + start_offset)}). Auto-save preserved.",
                        )
                        break

                    rel_start = s_samp / sr
                    rel_end = e_samp / sr
                    real_start = rel_start + start_offset
                    real_end = rel_end + start_offset
                    pct = int((idx / total_chunks) * 100)
                    elapsed = format_clock(time.time() - t0)

                    self._safe_after(lambda p=pct: self.progress.configure(value=p))
                    self._safe_after(
                        self.status_var.set,
                        f"Transcribing phrase {idx + 1} of {total_chunks} ({format_clock(real_start)} / {format_clock(real_total_sec)})  •  Elapsed: {elapsed}",
                    )

                    padded_start = max(0, s_samp - pad_samples)
                    padded_end = min(len(audio), e_samp + pad_samples)
                    chunk = audio[padded_start:padded_end]
                    if len(chunk) < int(sr * 0.25):
                        continue

                    pieces = []
                    if padded_start == 0:
                        pieces.append(edge_silence)
                    pieces.append(chunk)
                    if padded_end >= len(audio):
                        pieces.append(edge_silence)
                    if len(pieces) > 1:
                        chunk = np.concatenate(pieces)

                    text = self._decode_indic_chunk(chunk, sr, lang, decoder, indic_mdl)
                    if text:
                        text = apply_glossary(text, glossary_rules)
                        text = dedupe_boundary_words(prev_clean_text, text)
                        if not text:
                            continue
                        prev_clean_text = text
                        if punct_model is not None:
                            text = self._apply_punctuation_safe(text, punct_model)
                        spk = self._match_speaker_for_span(rel_start, rel_end, speaker_turns) if speaker_turns else ""
                        prefix_parts = []
                        if include_ts:
                            prefix_parts.append(f"[{format_clock(real_start)}]")
                        if spk:
                            prefix_parts.append(f"{spk}:")
                        formatted = (" ".join(prefix_parts) + " " + text) if prefix_parts else text
                        self._safe_after(
                            self.append_segment,
                            real_start,
                            real_end,
                            rel_start,
                            rel_end,
                            formatted,
                        )
                        rendered_idx += 1
                else:
                    elapsed = format_clock(time.time() - t0)
                    self._safe_after(lambda: self.progress.configure(value=100, style="Completed.Horizontal.TProgressbar"))
                    if rendered_idx == 0:
                        self._safe_after(self.status_var.set, f"Completed in {elapsed} — no speech detected in this audio range.")
                    else:
                        self._safe_after(
                            self.status_var.set,
                            f"Completed! Transcribed {format_clock(total_sec)} audio in {elapsed} (saved in autosaves\\).",
                        )

        except Exception as exc:
            _log_error("Transcription Worker", exc)
            err_msg = str(exc)
            self._safe_after(self._set_progress_busy, False)
            self._safe_after(lambda: messagebox.showerror("Transcription Error", err_msg))
            self._safe_after(self.status_var.set, "Error occurred during transcription (details saved to error.log).")
        finally:
            self.is_running = False
            self._safe_after(lambda: setattr(self, "is_extracting", False))
            self._safe_after(self._set_progress_busy, False)
            self._safe_after(self._set_transcription_controls_state, False)

    def _write_export_content(self, content, ext, default_name="transcript", parent=None, source_box=None):
        save_path = filedialog.asksaveasfilename(
            parent=parent or self.root,
            defaultextension=f".{ext}",
            initialfile=f"{default_name}.{ext}",
            filetypes=[(f"{ext.upper()} File", f"*.{ext}")],
        )
        if not save_path:
            return

        lines = [ln.strip() for ln in content.splitlines() if ln.strip()]
        box = source_box or self.text_box
        has_heading = self._has_doc_heading(box, lines)

        try:
            if ext == "docx":
                from docx import Document
                from docx.shared import Pt
                from docx.enum.text import WD_ALIGN_PARAGRAPH

                doc = Document()
                normal_style = doc.styles["Normal"]
                normal_style.font.name = "Nirmala UI"
                normal_style.font.size = Pt(12)
                for idx, ln in enumerate(lines):
                    p = doc.add_paragraph()
                    run = p.add_run(ln)
                    if idx == 0 and has_heading:
                        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                        run.bold = True
                        run.font.size = Pt(15)
                doc.save(save_path)
            elif ext == "md":
                if has_heading:
                    md_body = f"# {lines[0]}\n\n" + "\n\n".join(lines[1:]) + "\n"
                else:
                    md_body = "\n\n".join(lines) + "\n"
                with open(save_path, "w", encoding="utf-8") as f:
                    f.write(md_body)
            elif ext == "srt":
                srt_blocks = []
                body_lines = lines[1:] if has_heading else lines

                if self.segments and len(self.segments) == len(body_lines) and box is self.text_box:
                    cue_num = 1
                    for seg, ln in zip(self.segments, body_lines):
                        clean_txt = TS_PREFIX_RE.sub("", ln).strip()
                        if not clean_txt:
                            continue
                        srt_blocks.append(
                            f"{cue_num}\n{format_srt_time(seg['start'])} --> {format_srt_time(seg['end'])}\n{clean_txt}"
                        )
                        cue_num += 1
                else:
                    parsed_cues = []
                    for ln in body_lines:
                        m = TS_PREFIX_RE.match(ln)
                        if m:
                            try:
                                start_s = parse_timestamp_to_sec(m.group(1))
                            except ValueError:
                                start_s = None
                            clean_txt = TS_PREFIX_RE.sub("", ln).strip()
                            if clean_txt:
                                parsed_cues.append((start_s, clean_txt))
                        elif ln.strip():
                            parsed_cues.append((None, ln.strip()))

                    if any(s is not None for s, _ in parsed_cues):
                        last_known_end = self.segments[-1]["end"] if self.segments else 0.0
                        cue_num = 1
                        for i, (start_s, clean_txt) in enumerate(parsed_cues):
                            if start_s is None:
                                prev_start = parsed_cues[i - 1][0] if i > 0 and parsed_cues[i - 1][0] is not None else (i * 5.0)
                                start_s = prev_start + 4.0
                            next_start = None
                            for j in range(i + 1, len(parsed_cues)):
                                if parsed_cues[j][0] is not None:
                                    next_start = parsed_cues[j][0]
                                    break
                            if next_start is not None and next_start > start_s:
                                end_s = next_start
                            elif last_known_end > start_s:
                                end_s = last_known_end
                            else:
                                end_s = start_s + 5.0
                            end_s = max(start_s + 1.0, end_s)
                            srt_blocks.append(
                                f"{cue_num}\n{format_srt_time(start_s)} --> {format_srt_time(end_s)}\n{clean_txt}"
                            )
                            cue_num += 1
                    elif self.segments and box is self.text_box:
                        cue_num = 1
                        for seg in self.segments:
                            ln_num = self._seg_line_num(seg)
                            if ln_num < 1:
                                continue
                            raw_txt = box.get(f"{ln_num}.0", f"{ln_num}.end").strip()
                            clean_txt = TS_PREFIX_RE.sub("", raw_txt).strip()
                            if not clean_txt:
                                continue
                            srt_blocks.append(
                                f"{cue_num}\n{format_srt_time(seg['start'])} --> {format_srt_time(seg['end'])}\n{clean_txt}"
                            )
                            cue_num += 1
                    else:
                        cue_num = 1
                        for i, (_, clean_txt) in enumerate(parsed_cues):
                            srt_blocks.append(
                                f"{cue_num}\n{format_srt_time(i * 5.0)} --> {format_srt_time((i + 1) * 5.0)}\n{clean_txt}"
                            )
                            cue_num += 1

                with open(save_path, "w", encoding="utf-8") as f:
                    f.write("\n\n".join(srt_blocks) + ("\n" if srt_blocks else ""))
            elif ext == "odt":
                from odf.opendocument import OpenDocumentText
                from odf.text import P, H

                doc = OpenDocumentText()
                for idx, ln in enumerate(lines):
                    if idx == 0 and has_heading:
                        doc.text.addElement(H(outlinelevel=1, text=ln))
                    else:
                        doc.text.addElement(P(text=ln))
                doc.save(save_path)
            else:
                with open(save_path, "w", encoding="utf-8") as f:
                    f.write("\n".join(lines) + "\n")
        except Exception as exc:
            _log_error(f"Export .{ext}", exc)
            messagebox.showerror(
                "Export Failed",
                f"Could not save '{os.path.basename(save_path)}'.\n"
                "Make sure the file is not currently open in another app.\n\n"
                f"Details: {exc}",
                parent=parent or self.root,
            )
            return

        self.status_var.set(f"Saved: {os.path.basename(save_path)}")
        messagebox.showinfo("Export Complete", f"Saved successfully to:\n{save_path}", parent=parent or self.root)

    def export_file(self, ext):
        content = self.text_box.get("1.0", "end").strip()
        if not content:
            messagebox.showwarning("Nothing to Save", "Please transcribe an audio or video file first.")
            return
        default_name = os.path.splitext(os.path.basename(self.media_path))[0] if self.media_path else "transcript"
        self._write_export_content(content, ext, default_name=default_name, parent=self.root, source_box=self.text_box)

    def on_close(self):
        self._save_window_state()
        self._closed = True
        self.stop_requested = True
        self._prep_token += 1
        if self._poll_job is not None:
            try:
                self.root.after_cancel(self._poll_job)
            except Exception:
                pass
            self._poll_job = None
        self.player.close()
        self._cleanup_old_wavs()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    EPRIndicASRApp(root)
    root.mainloop()