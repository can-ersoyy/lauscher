# Lauscher

An audio-first, local desktop study companion overlay (`lauscher`) that listens to system audio while you watch lectures and surfaces live, high-signal insights (analogies, verbal caveats, exam hints, formal definitions, and jargon unpacking) plus grounded Q&A.

Designed to run completely locally within a **4 GB VRAM** budget and enter a **dormant sleep state** (0 MB active inference VRAM, near-0% CPU) when no speech is playing.

![Lauscher demo: the launcher dot opens the overlay, then live transcript, insight cards, and a grounded quick-ask answer](assets/demo.gif)

---

## Architecture Overview

Lauscher follows a **Hexagonal (Ports & Adapters)** architecture separating OS-specific audio/windowing, the AI inference pipeline, and the floating UI:

```text
src/
├── core/
│   ├── interfaces.py   # ABC ports: AudioLoopbackProvider, OverlayWindowManager
│   ├── config.py       # AppSettings (pydantic-settings: env > .env > config.toml)
│   ├── models.py       # Domain models (TranscriptSegment, InsightCard, QAMessage, SessionInfo)
│   └── storage.py      # Async SQLite persistence (aiosqlite)
├── pipeline/
│   ├── vad.py          # Silero VAD speech gate + chunker + silence sleep timer
│   ├── transcriber.py  # Faster-Whisper STT with explicit VRAM load/unload lifecycle
│   ├── memory.py       # Rolling transcript window + hierarchical summary folding
│   ├── reasoner.py     # Local LLM client (Ollama /api/chat) for insights & Q&A
│   └── engine.py       # UI-agnostic LectureEngine orchestrating capture -> VAD -> STT -> LLM
├── platform/
│   ├── linux/
│   │   ├── audio.py    # LinuxAudioLoopbackProvider (parec / pactl monitor tracking)
│   │   └── window.py   # QtOverlayWindowManager (X11 xcb & Wayland support)
│   ├── windows/        # Stubs: WindowsAudioLoopbackProvider, WindowsOverlayWindowManager
│   └── macos/          # Stubs: MacOSAudioLoopbackProvider, MacOSOverlayWindowManager
├── ui/
│   ├── overlay.py      # Floating, collapsible PySide6 study overlay
│   ├── widgets.py      # StatusPill, InsightFeed, QuickAskDrawer
│   └── theme.py        # Translucent dark styling and layout constants
└── main.py             # Application entrypoint & qasync Qt/asyncio wiring
```

### Audio-Only Pipeline Flow

1. **System Audio Loopback:** Captures desktop output audio in memory as **16 kHz, 16-bit mono PCM** (no temporary WAV files written to disk).
2. **VAD Gate (`silero-vad`):** Runs lightweight CPU/ONNX voice activity detection to segment speech into bounded chunks and trigger dormant sleep after `silence_sleep_sec` of silence.
3. **Transcription (`faster-whisper`):** Transcribes queued speech chunks on GPU (`small.en` with `int8_float16` by default) and unloads the model on sleep to free VRAM.
4. **Rolling Memory & Reasoning:** Maintains a bounded transcript window with periodic summary folding, extracts structured `InsightCard` items every `insight_interval_sec`, and answers follow-up questions grounded in the lecture context.

---

## System Dependencies (Linux)

- **Python:** `>= 3.11`
- **Audio (PipeWire or PulseAudio):**
  - `parec` and `pactl` (provided by `pulseaudio-utils` on Debian/Ubuntu/Fedora or `libpulse` / `pipewire-pulse` on Arch-based distros) for monitor-sink loopback capture.
  - PipeWire users should ensure `pipewire-pulse` is active so `pactl get-default-sink` and `parec` work seamlessly.
- **Qt6 / PySide6:**
  - `PySide6` bundles Qt6 wheels, though minimal Linux environments may need standard X11/Wayland/OpenGL system libraries (e.g., `libxcb-cursor0`, `libegl1`, `libxkbcommon0`, `libdbus-1-3`).
- **GPU (Optional but recommended):** NVIDIA CUDA runtime for `whisper_device = "cuda"` and Ollama GPU acceleration.

---

## Installation with `uv`

1. Install [`uv`](https://docs.astral.sh/uv/) if you do not already have it:
   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

2. Clone the repository and enter it:
   ```bash
   git clone git@github.com:can-ersoyy/lauscher.git
   cd lauscher
   ```

3. Sync dependencies and create the virtual environment:
   ```bash
   uv sync
   ```

4. Run the application from the project root:
   ```bash
   uv run python -m src.main
   ```

> **Tip (Wayland & X11 Shortcut):** Send `SIGUSR1` to toggle overlay visibility (e.g., bind a desktop shortcut to `pkill -USR1 -f src.main`). On X11 (`xcb`), always-on-top and click-through are supported programmatically; on Wayland, use your compositor's window menu to pin the `lauscher-overlay` window if desired.

---

## Ollama Model Setup

Lauscher communicates with a local Ollama server (`http://127.0.0.1:11434` by default) via `/api/chat`.

1. Install [Ollama](https://ollama.com/) and start the server:
   ```bash
   ollama serve
   ```

2. Pull a compact model that fits comfortably alongside `faster-whisper` within **4 GB VRAM** (for example `qwen3:4b`, `gemma4:e4b`, or the default `qwen2.5:3b-instruct-q4_K_M`):
   ```bash
   ollama pull qwen3:4b
   # or
   ollama pull gemma4:e4b
   ```

3. Set `llm_model` in `config.toml` (or `LLM_MODEL` in `.env`) to match the model you pulled:
   ```toml
   llm_model = "qwen3:4b"
   ```

---

## Configuration Options

Settings are loaded by `AppSettings` in `src/core/config.py` with precedence:
**Environment variables > `.env` > `config.toml` > defaults**.

Copy `.env.example` to `.env` or edit `config.toml` directly:

| Option (`config.toml`) | Env Var | Default | Description |
| --- | --- | --- | --- |
| `whisper_model` | `WHISPER_MODEL` | `"small.en"` | Faster-Whisper model name or local path |
| `whisper_device` | `WHISPER_DEVICE` | `"cuda"` | Inference device (`"cuda"`, `"cpu"`, `"auto"`) |
| `whisper_compute_type` | `WHISPER_COMPUTE_TYPE` | `"int8_float16"` | CTranslate2 compute precision |
| `llm_base_url` | `LLM_BASE_URL` | `"http://127.0.0.1:11434"` | Local LLM server base URL |
| `llm_model` | `LLM_MODEL` | `"qwen2.5:3b-instruct-q4_K_M"` | Ollama model identifier |
| `llm_num_ctx` | `LLM_NUM_CTX` | `4096` | Context window size in tokens (`>= 512`) |
| `insight_interval_sec` | `INSIGHT_INTERVAL_SEC` | `20.0` | Seconds between background insight passes |
| `silence_sleep_sec` | `SILENCE_SLEEP_SEC` | `45.0` | Seconds of VAD silence before unloading models |
| `db_path` | `DB_PATH` | `"data/lauscher.db"` | SQLite database file path |

Additional runtime environment variables:
- `LAUSCHER_AUDIO_SOURCE`: Pin a specific PulseAudio/PipeWire monitor source name and disable automatic default-sink tracking.
- `LAUSCHER_LOG`: Set log level (e.g., `DEBUG`, `INFO`, `WARNING`; default `INFO`).

---

## Implementing Windows & macOS Platform Adapters

Cross-platform support requires implementing two abstract base classes defined in `src/core/interfaces.py`:

1. **`AudioLoopbackProvider`**
   - Must stream **16 kHz, 16-bit signed little-endian mono PCM** in memory (`stream_chunks(chunk_samples=512)`) without writing temporary files to disk.
   - Implement `is_running`, `get_default_source_name()`, `start()`, `stop()`, and `stream_chunks()`.
   - Raise `AudioCaptureError` on unrecoverable capture failures.

2. **`OverlayWindowManager`**
   - Manages floating window behavior (`attach()`, `show()`, `hide()`, `set_always_on_top()`, `set_click_through()`, `set_focusable()`, `set_position()`, `is_visible`, `supports_native_pinning`).

### Stubs & Wiring

Clean starter stubs already exist for both platforms:
- **Windows:**
  - `src/platform/windows/audio.py` (`WindowsAudioLoopbackProvider` — intended for WASAPI loopback via e.g. `PyAudioWPatch` or `soundcard`)
  - `src/platform/windows/window.py` (`WindowsOverlayWindowManager` — Win32 `HWND_TOPMOST`, `WS_EX_TRANSPARENT`, `WS_EX_NOACTIVATE` / Qt window flags)
- **macOS:**
  - `src/platform/macos/audio.py` (`MacOSAudioLoopbackProvider` — CoreAudio process tap on macOS 14.2+ or ScreenCaptureKit audio-only stream)
  - `src/platform/macos/window.py` (`MacOSOverlayWindowManager` — AppKit `NSFloatingWindowLevel`, `ignoresMouseEvents`, `NSWindowCollectionBehaviorCanJoinAllSpaces`)

Once implemented, update `src/main.py` to select the appropriate `AudioLoopbackProvider` and `OverlayWindowManager` based on `sys.platform`.

---

## Development & Testing

Run the full test suite:

```bash
uv run pytest
```
