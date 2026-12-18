# WriterNet 1.1 — Handwriting OCR + Multilingual Reader (Revised)

This update keeps the original WriterNet 1.1 checkpoint, line segmentation, and handwriting clustering unchanged. It adds Microsoft TrOCR for English handwriting, retains Tesseract as fallback, lets you override unreliable language detection, caches translation, and adds continuous gTTS for fewer network calls.

## Install on Windows (PowerShell, inside the folder containing app.py)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Tesseract must still be installed separately. **TrOCR base-handwritten downloads a large pretrained model on first use** (roughly 1.3 GB) and requires internet; afterward its cached files can be reused offline. English handwritten line recognition is its intended use, not guaranteed perfect transcription. For a lighter model, change `load_trocr`'s checkpoint to `microsoft/trocr-small-handwritten` (availability and quality may vary). CPU inference may be slow.

## Workflow

1. Upload one document and analyze handwriting changes.
2. OCR tab: select **TrOCR** and click Extract; correct mistakes manually.
3. Audio tab: choose **English** as source for English handwriting, choose target language and translate. Translation is cached by source text, target and source language.
4. If rate-limited, paste a manually translated version in the fallback box.
5. Speech uses edge-tts (real word timestamps, no FFmpeg); gTTS is a continuous fallback without word timing. See the root README.

## Important limitations

- GoogleTranslator and gTTS are unofficial/online integrations subject to rate limits. The app does not automatically bypass those limits.
- The word-aligned mode uses independently generated word segments, not alignment of natural continuous speech.
- TrOCR may misread ornate cursive and cut-off lines. Always edit the OCR result.
- WriterNet writer groups are experimental, not confirmed author identities or forensic conclusions.
- Translation and online speech send document text to third-party services.

Run tests: `.\.venv\Scripts\python.exe -m pytest -q`.
