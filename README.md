# EPR-IndicASR Software

**100% Offline Audio & Video Transcriber, Speaker Diarizer, and Bidirectional Translator for Windows**  
Supports **Tamil (`ta`)**, **English (`en`)**, **Malayalam (`ml`)**, and **Hindi (`hi`)** with zero cloud uploads or API keys.

<img width="1235" height="976" alt="image" src="https://github.com/user-attachments/assets/68fecaf0-adda-414f-85ba-cf4c8d066b9d" /> <img width="1237" height="971" alt="image" src="https://github.com/user-attachments/assets/92d06c17-a31a-409c-a562-0baab666b877" />




---

## Key Features

- **100% Offline Speech-to-Text:**
  - **Tamil, Malayalam & Hindi:** Powered by AI4Bharat **IndicConformer-600M** with both **Maximum Quality (RNN-T)** and **Standard Fast (CTC)** modes, continuous breath-pause chunking, and automatic CTC fallback.
  - **English:** Powered by **faster-whisper (`small.en`)** with INT8 CPU quantization and Silero VAD filtering.
- **Offline Punctuation Restoration:** Restores periods, commas, and question marks for Tamil, Malayalam, and Hindi using AI4Bharat **Cadence-Fast**.
- **Multi-Speaker Diarization:** Detects and labels multiple speakers (`Auto (2–6)` or fixed `2–6 Speakers`) offline using **diarize / WeSpeaker**, with one-click **Rename Speaker**.
- **Bidirectional Offline Translation:** Translates transcripts offline between Tamil, English, Malayalam, and Hindi using Meta **NLLB-200** (`600M` or `1.3B`), with merged-sentence or line-by-line modes.
- **Built-in Proofreading Play Deck:**
  - Line-synced audio playback via native Windows `winmm.dll` (double-click any transcript line or click **▶ Play Line** to jump directly to that timestamp).
  - **Boost Quiet Voices** FFmpeg filter chain (`highpass`, `lowpass`, `afftdn`, `dynaudnorm`, `alimiter`).
  - Extract and save lossless audio (`.FLAC`, `.WAV`, or 320 kbps `.MP3`).
- **Proofreading & Export Tools:**
  - Custom spelling **Glossary** (`glossary.txt`), **Find/Replace**, **Start From (`HH:MM:SS`)** resume support, crash-safe **autosaves**, and export to **`.DOCX`**, **`.MD`**, **`.SRT`**, and **`.ODT`**.
  - Responsive split-screen layout that remembers your window size, screen position, and maximized state.

---

## Keyboard Shortcuts

| Shortcut | Action |
| :--- | :--- |
| `Ctrl + Space` | Play / Pause audio |
| `Left` / `Right` Arrow | Seek backward `-3s` / forward `+3s` |
| `Up` / `Down` Arrow | Scroll transcript editor |
| `Alt + Arrow Keys` | Move text cursor inside the editor |
| `Double-Click` a line | Play audio from that line's timestamp |
| `Ctrl + F` | Open Find & Replace bar |

---

## Project Structure

```text
EPR-IndicASR/
├── EPR_IndicASR_v1.py      # Main Tkinter desktop application
├── setup.bat               # One-click Windows virtual environment & dependency installer
├── launch.bat              # Portable console-free launcher (uses pythonw.exe)
├── download_models.py      # One-time online script to cache AI models for offline use
├── requirements.txt        # Python package dependencies
├── ffmpeg.exe              # (User-provided) Static Windows FFmpeg binary
├── assets/
│   └── logo.ico            # (Optional) Custom window & taskbar icon
├── glossary.txt            # (Optional) Custom word replacements (wrong = correct)
├── autosaves/              # Auto-generated recovery transcripts (gitignored)
└── LICENSE                 # MIT License
```

---

## Installation & Setup (Windows)

### Prerequisites
- **Windows 10 / 11 (64-bit)**
- **Python 3.10 or 3.11** (ensure *"Add Python to PATH"* is checked during installation)
- **`ffmpeg.exe`:** Download a Windows static build of FFmpeg and place `ffmpeg.exe` directly inside the `EPR-IndicASR` folder (or add it to your Windows `PATH`).

### Step 1: Install Dependencies
Double-click **`setup.bat`** (or run it from Command Prompt inside the project folder). It creates a local `venv` folder and installs all required Python packages from `requirements.txt`.

### Step 2: Cache AI Models Once (Requires Internet Once)
Activate your virtual environment and run the model downloader script once while connected to the internet:

```bat
venv\Scripts\activate
python download_models.py
```

*(Note: `ai4bharat/indic-conformer-600m-multilingual` is a gated Hugging Face model—make sure you have accepted its terms on Hugging Face and logged in once via `huggingface-cli login` before running `download_models.py`.)*

### Step 3: Launch Offline
Double-click **`launch.bat`** (or create a Desktop shortcut pointing to `venv\Scripts\pythonw.exe` with `EPR_IndicASR_v1.py`). From this point forward, **no internet connection is required**.

---

## Open-Source Credits & Licenses

- **AI4Bharat IndicConformer-600M & Cadence** (IIT Madras) — MIT License
- **faster-whisper & OpenAI Whisper** (SYSTRAN / OpenAI) — MIT License
- **Meta NLLB-200** — CC-BY-NC 4.0 (Non-Commercial Research License; check Meta's model license before commercial deployment)
- **diarize / WeSpeaker** — Apache 2.0 License
- **FFmpeg**, **PyTorch**, **Hugging Face Transformers**, **NumPy**, **SoundFile**, **python-docx**, **odfpy**

## Development Note

This project was architected, tested, and refined by **PainthamizhRaja** with AI-assisted coding support.
