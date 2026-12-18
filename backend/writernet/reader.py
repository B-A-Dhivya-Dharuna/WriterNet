"""Shared language table and small text helpers.

The previous contents of this module (per-word gTTS + FFmpeg subprocess
decoding, pyttsx3, deep-translator wrapper, Tesseract fallback) were replaced by
ocr.py, translate.py and speech.py. Helpers kept here retain their behaviour.
"""
from __future__ import annotations
import re
from typing import Optional

LANGUAGES = {'en': 'English', 'ta': 'Tamil', 'hi': 'Hindi', 'kn': 'Kannada', 'te': 'Telugu', 'ml': 'Malayalam',
             'fr': 'French', 'es': 'Spanish', 'de': 'German', 'ar': 'Arabic', 'bn': 'Bengali', 'ja': 'Japanese'}


def split_spoken_words(text: str):
    return re.findall(r'\S+', text)


def detect_language(text: str) -> Optional[str]:
    if len(text.strip()) < 12:
        return None
    try:
        from langdetect import detect, DetectorFactory
        DetectorFactory.seed = 0
        return detect(text)
    except Exception:
        return None
