# Open Transcriber

**Talk anywhere you type.** Open Transcriber is a lightweight Windows system-tray app that turns your voice into text in real time — hold a hotkey, speak, release, and your words appear at the cursor. No window switching, no copy-pasting, no friction.

It works everywhere: text editors, chat apps, terminals, browser fields, IDEs. Just hold **Ctrl+Win**, say what you want, and it's typed for you.

## Why This Exists

Voice typing tools either lock you into a single app, require clunky UI interaction, or don't handle real-world speech well. Open Transcriber is designed to disappear into your workflow:

- **Zero UI** — lives in the system tray, activated by hotkey alone
- **Context-aware paste** — automatically handles spacing, capitalization, and punctuation based on surrounding text
- **LLM proofreading** — a language model silently fixes transcription errors before pasting, so you get clean text without post-editing
- **Multilingual** — handles English, Chinese, and mixed-language audio with automatic Traditional-to-Simplified Chinese conversion
- **Custom vocabulary** — teach it proper nouns, jargon, and technical terms your domain needs

## How It Works

1. **Hold Ctrl+Win** — the tray icon turns red, recording starts
2. **Speak** — audio is captured from your microphone (up to 2 minutes)
3. **Release** — audio is sent to Groq's Whisper API for transcription
4. An LLM proofreader fixes any obvious errors
5. The corrected text is pasted at your cursor position

The entire pipeline — record, transcribe, proofread, paste — typically completes in under 2 seconds.

## Setup

### Requirements

- Windows 10/11
- Python 3.10+
- A [Groq API key](https://console.groq.com/) (free tier works)

### Install

```bash
git clone https://github.com/zeyuchenphd/open-transcriber.git
cd open-transcriber
pip install -r requirements.txt
pip install keyboard pyperclip pyautogui pillow pystray opencc-python-reimplemented
```

Create a `.env` file in the project root:

```
GROQ_API_KEY=your_key_here
```

### Run

```bash
python transcriber.py
```

A microphone icon appears in the system tray. Right-click it to set your API key or manage custom vocabulary.

## Tray Icon Colors

| Color | State |
|-------|-------|
| Green | Ready — hold Ctrl+Win to record |
| Red | Recording — speak now |
| Orange | Processing — transcribing and proofreading |
| Grey | No API key configured |

## Custom Vocabulary

Right-click the tray icon and select **Custom Vocabulary** to add terms the speech recognizer struggles with — names, acronyms, technical jargon. These are fed to the LLM proofreader to correct misheard words.

## License

MIT
