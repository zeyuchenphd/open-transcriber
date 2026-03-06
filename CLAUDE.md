# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Open Transcriber is a Windows system-tray application for real-time speech-to-text. Hold Ctrl+Win to record from the microphone, release to transcribe, and the text is automatically pasted at the cursor position. It supports two transcription backends: local (faster-whisper) and cloud (Groq Whisper API).

## Running

```bash
pip install -r requirements.txt
# Additional packages not in requirements.txt but needed:
pip install keyboard pyperclip pyautogui pillow pystray
python transcriber.py
```

Requires a `.env` file with `GROQ_API_KEY=...` for Groq mode. Optionally set `WHISPER_PROMPT=...` for custom vocabulary hints (passed to the LLM proofreader, no length limit). Local mode uses faster-whisper with the "small" model on CPU (int8).

## Architecture

Single-file app (`transcriber.py`) built around the `TrayTranscriber` class:

- **System tray icon** (pystray): Green=ready, red=recording, orange=processing, grey=loading. Right-click menu switches between Local/Groq modes and provides "Set API Key..." dialog for managing the Groq key at runtime.
- **Audio capture** (sounddevice): Continuous InputStream at 16kHz mono. Audio buffered in `audio_buffer` (max 120s) only while `recording=True`.
- **Hotkey detection** (keyboard): Global key hook tracks Ctrl+Win held state. Recording starts when both held, stops on release.
- **Transcription**: Local mode lazy-loads faster-whisper model on first use. Groq mode sends WAV via REST API with automatic language detection (supports English, Chinese, and mixed-language audio). Transcription runs in a daemon thread. After Whisper transcription and OpenCC t2s conversion, an LLM proofreading step (`_proofread()`) calls Groq Chat Completions (`llama-3.3-70b-versatile`) to fix obvious transcription errors without paraphrasing. Custom vocabulary terms are included in the prompt. On failure, raw text passes through unchanged.
- **Context-aware paste** (pyperclip + pyautogui): Checks for selected text and character before cursor to decide spacing/capitalization. Preserves and restores the clipboard.
- **Settings dialogs** (tkinter): "Set API Key..." and "Custom Vocabulary..." dialogs accessed from tray menu. Both persist to `.env` via `_save_env_var`. The vocabulary dialog shows a multi-line editor with a live character counter. Must spawn tkinter in a separate thread from pystray callbacks on Windows.

## Key Constants

- `SAMPLE_RATE = 16000` — mic sample rate
- `SILENCE_THRESHOLD = 0.002` — minimum audio level to trigger transcription
- `MAX_BUFFER_SECS = 120` — max recording duration
- `HOTKEY_KEYS = {'ctrl', 'left windows'}` — hold-to-record key combo
