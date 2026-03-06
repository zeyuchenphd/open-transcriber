import ctypes
import io
import os
import re
import sys
import threading
import time
import tkinter as tk
from tkinter import simpledialog
import wave

import numpy as np
import requests
import sounddevice as sd
import keyboard
import pyperclip
import pyautogui
from dotenv import load_dotenv
from PIL import Image, ImageDraw
from opencc import OpenCC
from pystray import Icon, Menu, MenuItem

SAMPLE_RATE = 16000
SILENCE_THRESHOLD = 0.002
MAX_BUFFER_SECS = 120
# Hotkey: hold both Ctrl and Win to record
HOTKEY_KEYS = {'ctrl', 'left windows'}


def _make_icon_image(color="#4CAF50"):
    """Create a simple colored circle icon for the tray."""
    img = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw.ellipse([8, 8, 56, 56], fill=color)
    # small mic-like rectangle in center
    draw.rectangle([26, 18, 38, 42], fill="white")
    draw.rounded_rectangle([22, 36, 42, 52], radius=6, outline="white", width=2)
    return img


class TrayTranscriber:
    def __init__(self):
        load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))
        self.recording = False
        self.processing = False
        self.lock = threading.Lock()
        self.audio_buffer = np.empty(0, dtype=np.float32)
        self._stream = None
        self._icon = None
        self._keys_held = set()
        self._groq_api_key = os.getenv("GROQ_API_KEY", "")
        self._whisper_prompt = os.getenv("WHISPER_PROMPT", "")
        self._t2s = OpenCC('t2s')  # Traditional → Simplified Chinese converter

    def _audio_callback(self, indata, frames, time_info, status):
        if self.recording:
            with self.lock:
                self.audio_buffer = np.concatenate(
                    [self.audio_buffer, indata[:, 0].copy()]
                )
                max_samples = int(SAMPLE_RATE * MAX_BUFFER_SECS)
                if len(self.audio_buffer) > max_samples:
                    self.audio_buffer = self.audio_buffer[-max_samples:]

    def _ensure_mic_stream(self):
        """Start the mic input stream if not already running."""
        if self._stream is None:
            self._stream = sd.InputStream(
                samplerate=SAMPLE_RATE, channels=1,
                dtype="float32", callback=self._audio_callback,
                blocksize=1024,
            )
            self._stream.start()

    def _on_key_event(self, event):
        """Track Ctrl and Win key state for hold-to-record."""
        name = event.name.lower() if event.name else ""
        if name not in ('ctrl', 'left windows', 'right windows'):
            return

        # Normalize right windows to left windows for matching
        if name == 'right windows':
            name = 'left windows'

        if event.event_type == 'down':
            self._keys_held.add(name)
        elif event.event_type == 'up':
            self._keys_held.discard(name)

        all_held = HOTKEY_KEYS.issubset(self._keys_held)

        if all_held and not self.recording and not self.processing and self._groq_api_key:
            self._start_recording()
        elif not all_held and self.recording:
            self._stop_recording()

    def _start_recording(self):
        with self.lock:
            self.audio_buffer = np.empty(0, dtype=np.float32)
        self._ensure_mic_stream()
        self.recording = True
        self._icon.icon = _make_icon_image("#F44336")  # red while recording
        print("Recording...")

    def _close_mic_stream(self):
        """Stop and close the mic stream to release the microphone."""
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None

    def _stop_recording(self):
        self.recording = False
        self._close_mic_stream()
        self.processing = True
        self._icon.icon = _make_icon_image("#FFA000")  # orange while processing
        print("Processing...")
        threading.Thread(target=self._transcribe, daemon=True).start()

    def _transcribe(self):
        try:
            with self.lock:
                audio_snap = self.audio_buffer.copy()
                self.audio_buffer = np.empty(0, dtype=np.float32)

            if (
                len(audio_snap) > SAMPLE_RATE // 4
                and np.abs(audio_snap).mean() > SILENCE_THRESHOLD
            ):
                full_text = self._transcribe_groq(audio_snap)

                if full_text:
                    print(f"Transcribed: {full_text}")
                    self._paste_text(full_text)
                else:
                    print("No speech detected.")
            else:
                print("Audio too short or silent.")
        finally:
            self.processing = False
            self._icon.icon = _make_icon_image("#4CAF50")  # green = ready

    def _transcribe_groq(self, audio_data):
        """Send audio to Groq's Whisper API and return transcribed text."""
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)  # 16-bit
            wf.setframerate(SAMPLE_RATE)
            pcm = (audio_data * 32767).astype(np.int16)
            wf.writeframes(pcm.tobytes())
        buf.seek(0)

        resp = requests.post(
            "https://api.groq.com/openai/v1/audio/transcriptions",
            headers={"Authorization": f"Bearer {self._groq_api_key}"},
            files={"file": ("audio.wav", buf, "audio/wav")},
            data=self._build_groq_data(),
            timeout=30,
        )
        resp.raise_for_status()
        text = resp.json().get("text", "").strip()
        text = self._t2s.convert(text)
        return self._proofread(text)

    def _proofread(self, text):
        """Use an LLM to fix transcription errors without paraphrasing."""
        if not text or not self._groq_api_key:
            return text
        vocab_hint = ""
        if self._whisper_prompt:
            vocab_hint = (
                f"\n\nThe user has provided a list of vocabulary terms that the speech "
                "recognizer often gets wrong. If a word in the transcription sounds like "
                "one of these terms, correct it. Do NOT insert these terms unless they "
                "replace a misrecognized word already present in the text. "
                f"Vocabulary: {self._whisper_prompt}"
            )
        try:
            resp = requests.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {self._groq_api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": "llama-3.3-70b-versatile",
                    "messages": [
                        {
                            "role": "system",
                            "content": (
                                "You are a transcription proofreader. Fix obvious transcription "
                                "errors (wrong words, bad punctuation, spacing issues). Do NOT "
                                "paraphrase, rewrite, add new content, or change the meaning. "
                                "Never add words that were not spoken. If the transcription "
                                "is already correct, return it exactly as-is. Output only the "
                                "corrected text with no explanation."
                                + vocab_hint
                            ),
                        },
                        {"role": "user", "content": text},
                    ],
                    "temperature": 0,
                },
                timeout=10,
            )
            resp.raise_for_status()
            return resp.json()["choices"][0]["message"]["content"].strip()
        except Exception as e:
            print(f"Proofreading skipped: {e}")
            return text

    def _build_groq_data(self):
        """Build the data dict for the Groq API request."""
        return {"model": "whisper-large-v3"}

    @staticmethod
    def _is_console_window():
        """Check if the foreground window is a console/terminal."""
        user32 = ctypes.windll.user32
        hwnd = user32.GetForegroundWindow()
        class_name = ctypes.create_unicode_buffer(256)
        user32.GetClassNameW(hwnd, class_name, 256)
        console_classes = {'ConsoleWindowClass', 'CASCADIA_HOSTING_WINDOW_CLASS',
                           'PseudoConsoleWindow'}
        return class_name.value in console_classes

    @staticmethod
    def _paste_text(text):
        """Context-aware paste: checks for selected text and the character
        before the cursor to decide spacing, capitalization, and punctuation."""
        # In console/terminal windows, type text directly to avoid Ctrl+C killing processes
        if TrayTranscriber._is_console_window():
            keyboard.write(text)
            return

        # Save current clipboard
        old_clip = pyperclip.paste()

        # Check if there's a selection by copying it
        pyperclip.copy('')
        pyautogui.hotkey('ctrl', 'c')
        time.sleep(0.05)
        selection = pyperclip.paste()

        if selection:
            # There's a selection — just replace it directly (Ctrl+V replaces selections)
            pyperclip.copy(text)
            time.sleep(0.02)
            pyautogui.hotkey('ctrl', 'v')
        else:
            # No selection — do context-aware insert
            # Grab the character before the cursor
            pyautogui.hotkey('shift', 'left')
            time.sleep(0.02)
            pyautogui.hotkey('ctrl', 'c')
            time.sleep(0.02)
            char_before = pyperclip.paste()
            pyautogui.press('right')
            time.sleep(0.02)

            if len(char_before) == 1:
                if char_before in '.!?':
                    text = ' ' + text
                elif char_before == ' ':
                    text = text[0].lower() + text[1:] if text else text
                    text = text.rstrip('.')
                else:
                    text = ' ' + text[0].lower() + text[1:] if text else text
                    text = text.rstrip('.')

            pyperclip.copy(text)
            time.sleep(0.02)
            pyautogui.hotkey('ctrl', 'v')

        # Restore original clipboard
        time.sleep(0.1)
        pyperclip.copy(old_clip)

    def _quit(self, icon, item):
        print("Quitting...")
        keyboard.unhook_all()
        self._close_mic_stream()
        icon.stop()

    def _manage_api_key(self, icon, item):
        """Show a dialog to set the Groq API key."""
        def _show_dialog():
            root = tk.Tk()
            root.withdraw()
            root.attributes("-topmost", True)
            root.update()
            new_key = simpledialog.askstring(
                "Set API Key",
                "Groq API Key:",
                initialvalue=self._groq_api_key,
                parent=root,
            )
            root.destroy()
            if new_key is not None:
                self._groq_api_key = new_key
                self._save_env_var("GROQ_API_KEY", new_key)
                print("API key updated.")
        threading.Thread(target=_show_dialog, daemon=True).start()

    def _manage_vocabulary(self, icon, item):
        """Show a dialog to manage custom vocabulary phrases with a table view."""

        def _show_dialog():
            root = tk.Tk()
            root.title("Custom Vocabulary")
            root.attributes("-topmost", True)
            root.resizable(False, True)
            root.minsize(400, 300)

            tk.Label(root, text="Vocabulary terms for proofreading:").pack(
                anchor="w", padx=10, pady=(10, 4)
            )

            # Table frame with scrollbar
            table_frame = tk.Frame(root)
            table_frame.pack(fill="both", expand=True, padx=10, pady=(0, 4))

            scrollbar = tk.Scrollbar(table_frame)
            scrollbar.pack(side="right", fill="y")

            listbox = tk.Listbox(
                table_frame, yscrollcommand=scrollbar.set,
                font=("Segoe UI", 10), selectmode="extended",
            )
            listbox.pack(side="left", fill="both", expand=True)
            scrollbar.config(command=listbox.yview)

            # Populate with existing phrases
            if self._whisper_prompt:
                for phrase in self._whisper_prompt.split(", "):
                    phrase = phrase.strip()
                    if phrase:
                        listbox.insert("end", phrase)

            # Add entry + button
            add_frame = tk.Frame(root)
            add_frame.pack(fill="x", padx=10, pady=(0, 4))

            entry = tk.Entry(add_frame, font=("Segoe UI", 10))
            entry.pack(side="left", fill="x", expand=True, padx=(0, 4))

            def _persist():
                items = [listbox.get(i).strip() for i in range(listbox.size())]
                prompt = ", ".join(item for item in items if item)
                self._whisper_prompt = prompt
                self._save_env_var("WHISPER_PROMPT", prompt)
                print(f"Vocabulary updated ({listbox.size()} terms).")

            def _add_term():
                term = entry.get().strip()
                if term:
                    listbox.insert("end", term)
                    entry.delete(0, "end")
                    _persist()
                entry.focus_set()

            tk.Button(add_frame, text="Add", width=8, command=_add_term).pack(side="right")
            entry.bind("<Return>", lambda e: _add_term())

            # Remove button
            def _remove_selected():
                for i in reversed(listbox.curselection()):
                    listbox.delete(i)
                _persist()

            action_frame = tk.Frame(root)
            action_frame.pack(fill="x", padx=10, pady=(0, 8))

            tk.Button(action_frame, text="Remove Selected", command=_remove_selected).pack(
                side="left"
            )

            # Close
            tk.Button(action_frame, text="Close", width=8, command=root.destroy).pack(
                side="right"
            )

            entry.focus_set()
            root.mainloop()

        threading.Thread(target=_show_dialog, daemon=True).start()

    def _save_env_var(self, var_name, value):
        """Persist an environment variable to the .env file."""
        env_path = os.path.join(os.path.dirname(__file__), ".env")
        if os.path.exists(env_path):
            with open(env_path, "r") as f:
                content = f.read()
            pattern = rf"^{re.escape(var_name)}=.*$"
            if re.search(pattern, content, re.MULTILINE):
                content = re.sub(
                    pattern, f"{var_name}={value}", content, flags=re.MULTILINE
                )
            else:
                content = content.rstrip("\n") + f"\n{var_name}={value}\n"
        else:
            content = f"{var_name}={value}\n"
        with open(env_path, "w") as f:
            f.write(content)

    def run(self):
        # Register global key hook
        keyboard.hook(self._on_key_event)

        menu = Menu(
            MenuItem("Set API Key...", self._manage_api_key),
            MenuItem("Custom Vocabulary...", self._manage_vocabulary),
            Menu.SEPARATOR,
            MenuItem("Quit", self._quit),
        )

        ready_color = "#4CAF50" if self._groq_api_key else "#888888"
        ready_text = "ready" if self._groq_api_key else "no API key"
        self._icon = Icon(
            "Open Transcriber",
            _make_icon_image(ready_color),
            f"Open Transcriber ({ready_text})",
            menu,
        )

        self._icon.run()  # blocks until quit


if __name__ == "__main__":
    # Prevent multiple instances using a Windows named mutex
    mutex = ctypes.windll.kernel32.CreateMutexW(None, True, "Global\\OpenTranscriberSingleInstance")
    if ctypes.windll.kernel32.GetLastError() == 183:  # ERROR_ALREADY_EXISTS
        ctypes.windll.kernel32.CloseHandle(mutex)
        sys.exit(0)

    app = TrayTranscriber()
    app.run()
