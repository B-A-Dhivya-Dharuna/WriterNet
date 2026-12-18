"""Automatic multilingual translation.

Primary: local NLLB-200 distilled (facebook/nllb-200-distilled-600M) via
transformers, no per-request network, no rate limits. NOTE: these weights are
licensed CC-BY-NC-4.0 (non-commercial). Override TRANSLATION_MODEL to use a
different NLLB-compatible checkpoint.

No online fallback, API key, or per-request internet access. Model weights must
be downloaded once. Failures raise TranslationError rather than echoing the source.
"""
from __future__ import annotations
import os
import re
import threading
from .runtime import configure_torch

NLLB_CODES = {'en': 'eng_Latn', 'ta': 'tam_Taml', 'hi': 'hin_Deva', 'kn': 'kan_Knda', 'te': 'tel_Telu',
              'ml': 'mal_Mlym', 'fr': 'fra_Latn', 'es': 'spa_Latn', 'de': 'deu_Latn', 'ar': 'arb_Arab',
              'bn': 'ben_Beng', 'ja': 'jpn_Jpan'}
DEFAULT_MODEL = 'facebook/nllb-200-distilled-600M'


class TranslationError(RuntimeError):
    pass


def split_sentences(text: str, max_chars: int = 400) -> list[str]:
    """Split on line breaks, then sentence enders; hard-wrap overlong pieces at spaces.
    Empty strings mark preserved blank lines."""
    pieces: list[str] = []
    for line in text.split('\n'):
        if not line.strip():
            pieces.append(''); continue
        for s in re.split(r'(?<=[.!?।॥。])\s+', line.strip()):
            while len(s) > max_chars:
                cut = s.rfind(' ', 0, max_chars)
                cut = cut if cut > 40 else max_chars
                pieces.append(s[:cut].strip()); s = s[cut:].strip()
            if s:
                pieces.append(s)
        pieces.append('\n')            # line-break marker
    if pieces and pieces[-1] == '\n':
        pieces.pop()
    return pieces


def rejoin(pieces: list[str], translated: dict[int, str]) -> str:
    out, buf = [], []
    for i, p in enumerate(pieces):
        if p == '\n':
            out.append(' '.join(buf)); buf = []
        elif p == '':
            out.append(''); buf = []
        else:
            buf.append(translated[i])
    out.append(' '.join(buf))
    return '\n'.join(out)


class Translator:
    def __init__(self, model_name: str | None = None, device: str | None = None):
        self.model_name = model_name or os.getenv('TRANSLATION_MODEL', DEFAULT_MODEL)
        self._device_pref = device
        self._model = None; self._tok = None
        self._lock = threading.Lock()
        self._inference_lock = threading.Lock()
        self.load_error: str | None = None

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def load(self):
        if self._model is not None:
            return
        with self._lock:
            if self._model is not None:
                return
            import torch
            configure_torch(torch)
            from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
            self._torch = torch
            self._device = torch.device(self._device_pref or ('cuda' if torch.cuda.is_available() else 'cpu'))
            self._tok = AutoTokenizer.from_pretrained(self.model_name)
            m = AutoModelForSeq2SeqLM.from_pretrained(self.model_name).eval()
            if os.getenv('TRANSLATION_QUANTIZE') == '1' and self._device.type == 'cpu':
                m = torch.quantization.quantize_dynamic(m, {torch.nn.Linear}, dtype=torch.qint8)
            self._model = m.to(self._device)

    def _local(self, text: str, source: str, target: str) -> str:
        self.load()
        with self._inference_lock:
            return self._decode(text, source, target)

    def _local_quality(self, text, source, target):
        self.load()
        with self._inference_lock:
            return self._decode(text, source, target, beams=4)

    def _decode(self, text, source, target, beams=None):
        torch, tok, model = self._torch, self._tok, self._model
        pieces = split_sentences(text)
        idx = [i for i, p in enumerate(pieces) if p not in ('', '\n')]
        done: dict[int, str] = {}
        tok.src_lang = NLLB_CODES[source]
        forced = tok.convert_tokens_to_ids(NLLB_CODES[target])
        # Sort by length so batches pad little; keep a map back to original positions.
        order = sorted(idx, key=lambda i: len(pieces[i]))
        for b in range(0, len(order), 8):
            ids = order[b:b + 8]
            enc = tok([pieces[i] for i in ids], return_tensors='pt', padding=True, truncation=False).to(self._device)
            with torch.inference_mode():
                out = model.generate(**enc, forced_bos_token_id=forced, num_beams=beams or max(1, int(os.getenv('TRANSLATION_BEAMS', '1'))), use_cache=True, do_sample=False,
                                     max_new_tokens=min(320, int(enc['input_ids'].shape[1] * 2.5) + 16))
            for i, t in zip(ids, tok.batch_decode(out, skip_special_tokens=True)):
                done[i] = t.strip()
        return rejoin(pieces, done)

    def translate(self, text: str, target: str, source: str = 'en', quality: bool = False) -> tuple[str, str]:
        """Returns (translation, provider). Raises TranslationError, never echoes source."""
        if not text.strip():
            raise TranslationError('No text to translate. Extract or type some text first.')
        source = 'en' if source in ('auto', '', None) else source
        if source not in NLLB_CODES or target not in NLLB_CODES:
            raise TranslationError(f'Unsupported language pair {source}->{target}.')
        if source == target:
            return text, 'none (same language)'
        try:
            out = (self._local_quality if quality else self._local)(text, source, target)
        except Exception as exc:
            self.load_error = f'{type(exc).__name__}: {exc}'
            raise TranslationError(
                'Offline translation model could not run. Ensure the NLLB model is downloaded '
                'and that torch, transformers, and sentencepiece are installed. '
                f'Details: {self.load_error}'
            ) from exc
        if not out.strip():
            raise TranslationError('Offline translation model returned empty output.')
        return out, f'offline NLLB ({self.model_name})'
