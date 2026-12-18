"""Text-to-speech with real word timestamps; no FFmpeg / ffprobe / pydub.

Engine: edge-tts (Microsoft Edge neural voices; unofficial online service, free,
needs internet). It streams MP3 bytes *and* word-boundary events produced by the
synthesizer itself, so timestamps correspond to the generated audio (nothing is
estimated by dividing duration). MP3 duration is read with pure-Python mutagen.

Alignment modes returned to the UI:
  'word'      >= 90% of words matched to engine word-boundary events
  'partial'   some words matched; unmatched words are interpolated between
              matched neighbours and flagged exact=False
  'sentence'  engine only emitted sentence boundaries -> clickable sentences
  'none'      no timing available (gTTS continuous fallback) -> plain player
"""
from __future__ import annotations
import asyncio
import difflib
import io
import re
import time
import unicodedata
from dataclasses import dataclass, field

VOICES = {'en': 'en-US-AriaNeural', 'ta': 'ta-IN-PallaviNeural', 'hi': 'hi-IN-SwaraNeural',
          'kn': 'kn-IN-SapnaNeural', 'te': 'te-IN-ShrutiNeural', 'ml': 'ml-IN-SobhanaNeural',
          'fr': 'fr-FR-DeniseNeural', 'es': 'es-ES-ElviraNeural', 'de': 'de-DE-KatjaNeural',
          'ar': 'ar-SA-ZariyahNeural', 'bn': 'bn-IN-TanishaaNeural', 'ja': 'ja-JP-NanamiNeural'}
TICKS = 1e7  # edge-tts offsets/durations are in 100-nanosecond units


class SpeechError(RuntimeError):
    pass


@dataclass
class SpeechResult:
    audio: bytes
    mime: str
    words: list = field(default_factory=list)       # [{'text','start','end','exact'}]
    segments: list = field(default_factory=list)    # sentence-level fallback
    duration: float = 0.0
    engine: str = ''
    mode: str = 'none'
    voice: str = ''
    timings_ms: dict = field(default_factory=dict)
    notice: str = ''


def split_spoken_words(text: str):
    return re.findall(r'\S+', text)


def _norm(tok: str) -> str:
    tok = unicodedata.normalize('NFKC', tok).lower()
    return re.sub(r'[^\w]', '', tok, flags=re.UNICODE)


def align_tokens(text: str, events: list[dict], total_duration: float):
    """Map display tokens (whitespace split) to engine word-boundary events.

    events: [{'text', 'start', 'end'}] in seconds, in spoken order.
    Matching uses difflib on normalised strings, so merged/split tokens only
    affect the tokens involved. Unmatched tokens are interpolated between the
    nearest matched neighbours and flagged exact=False. Returns (words, mode).
    """
    tokens = split_spoken_words(text)
    if not tokens:
        return [], 'none'
    ev = [e for e in events if _norm(e['text'])]
    if not ev:
        return [], 'none'
    a = [_norm(t) for t in tokens]
    b = [_norm(e['text']) for e in ev]
    words = [{'text': t, 'start': None, 'end': None, 'exact': False} for t in tokens]
    sm = difflib.SequenceMatcher(a=a, b=b, autojunk=False)
    for blk in sm.get_matching_blocks():
        for k in range(blk.size):
            w, e = words[blk.a + k], ev[blk.b + k]
            w['start'], w['end'], w['exact'] = e['start'], e['end'], True
    # Also pair un-matched tokens positionally inside "replace" regions when counts agree
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == 'replace' and (i2 - i1) == (j2 - j1):
            for k in range(i2 - i1):
                w, e = words[i1 + k], ev[j1 + k]
                w['start'], w['end'], w['exact'] = e['start'], e['end'], True
    exact = sum(w['exact'] for w in words)
    if exact == 0:
        return [], 'none'
    # Interpolate unmatched tokens between neighbours (flagged, not exact)
    i = 0
    while i < len(words):
        if words[i]['start'] is None:
            j = i
            while j < len(words) and words[j]['start'] is None:
                j += 1
            lo = words[i - 1]['end'] if i > 0 else 0.0
            hi = words[j]['start'] if j < len(words) else total_duration
            n = j - i
            for k in range(n):
                words[i + k]['start'] = round(lo + (hi - lo) * k / n, 3)
                words[i + k]['end'] = round(lo + (hi - lo) * (k + 1) / n, 3)
            i = j
        else:
            i += 1
    for w in words:
        w['start'] = round(float(w['start']), 3); w['end'] = round(float(w['end']), 3)
    return words, ('word' if exact / len(words) >= 0.9 else 'partial')


_voice_cache: list | None = None


async def _resolve_voice(lang: str) -> str:
    """Use the configured voice if the service offers it; else any voice for the language."""
    global _voice_cache
    want = VOICES.get(lang)
    try:
        import edge_tts
        if _voice_cache is None:
            _voice_cache = await edge_tts.list_voices()
        names = {v['ShortName'] for v in _voice_cache}
        if want in names:
            return want
        for v in _voice_cache:
            if v['Locale'].lower().startswith(lang.lower()):
                return v['ShortName']
    except Exception:
        pass
    if want:
        return want
    raise SpeechError(f'No voice configured for language "{lang}".')


async def synthesize_edge(text: str, lang: str) -> SpeechResult:
    start = time.perf_counter()
    voice = VOICES.get(lang)
    if voice is None:
        voice = await _resolve_voice(lang)
    try:
        result = await _synthesize_edge_voice(text, voice)
    except SpeechError as primary:
        alternative = await _resolve_voice(lang)
        if alternative == voice:
            raise primary
        result = await _synthesize_edge_voice(text, alternative)
    # Include any fallback voice discovery in synthesis timing.
    result.timings_ms['synthesis'] = max(0, round((time.perf_counter() - start) * 1000) - result.timings_ms['alignment'])
    return result


async def _synthesize_edge_voice(text: str, voice: str) -> SpeechResult:
    try:
        import edge_tts
    except ImportError as e:
        raise SpeechError('edge-tts is not installed (pip install edge-tts).') from e
    t0 = time.perf_counter()
    try:
        comm = edge_tts.Communicate(text, voice, boundary='WordBoundary')
    except TypeError:                      # older edge-tts: word boundaries are the default
        comm = edge_tts.Communicate(text, voice)
    audio = bytearray(); words, sents = [], []
    try:
        async for chunk in comm.stream():
            kind = chunk.get('type')
            if kind == 'audio':
                audio += chunk['data']
            elif kind in ('WordBoundary', 'SentenceBoundary'):
                item = {'text': chunk.get('text', ''), 'start': chunk['offset'] / TICKS,
                        'end': (chunk['offset'] + chunk['duration']) / TICKS}
                (words if kind == 'WordBoundary' else sents).append(item)
    except Exception as e:
        raise SpeechError(f'edge-tts request failed: {type(e).__name__}: {e}') from e
    if not audio:
        raise SpeechError('edge-tts returned no audio (no network, blocked, or unsupported voice).')
    t_syn = time.perf_counter()
    try:
        from mutagen.mp3 import MP3
        duration = float(MP3(io.BytesIO(bytes(audio))).info.length)
    except Exception:
        last = (words or sents or [{'end': 0.0}])[-1]['end']
        duration = float(last)
    aligned, mode = align_tokens(text, words, duration)
    segments = []
    if mode == 'none' and sents:
        mode = 'sentence'
        segments = [{'text': s['text'], 'start': round(s['start'], 3), 'end': round(s['end'], 3)} for s in sents]
    t_al = time.perf_counter()
    notice = {'word': 'Word timings come from the speech engine for this exact audio.',
              'partial': 'Some word timings are interpolated between engine-timed words (marked).',
              'sentence': 'This voice only reports sentence timings; click a sentence to seek.',
              'none': 'No timing information available for this audio.'}[mode]
    return SpeechResult(bytes(audio), 'audio/mpeg', aligned, segments, round(duration, 3), 'edge-tts', mode, voice,
                        {'synthesis': round((t_syn - t0) * 1000), 'alignment': round((t_al - t_syn) * 1000)}, notice)


def synthesize_gtts(text: str, lang: str) -> SpeechResult:
    """Continuous fallback; no word timing (gTTS exposes none)."""
    from gtts import gTTS
    t0 = time.perf_counter()
    buf = io.BytesIO()
    try:
        gTTS(text=text, lang=lang, slow=False).write_to_fp(buf)
    except Exception as e:
        raise SpeechError(f'gTTS request failed: {type(e).__name__}: {e}') from e
    data = buf.getvalue()
    try:
        from mutagen.mp3 import MP3
        dur = float(MP3(io.BytesIO(data)).info.length)
    except Exception:
        dur = 0.0
    return SpeechResult(data, 'audio/mpeg', [], [], round(dur, 3), 'gTTS (fallback)', 'none', lang,
                        {'synthesis': round((time.perf_counter() - t0) * 1000), 'alignment': 0},
                        'Fallback engine: continuous audio with NO word timings (subtitles are not synchronised).')


async def synthesize(text: str, lang: str) -> SpeechResult:
    if not text.strip():
        raise SpeechError('Nothing to speak.')
    try:
        return await synthesize_edge(text, lang)
    except SpeechError as primary:
        try:
            return await asyncio.get_running_loop().run_in_executor(None, synthesize_gtts, text, lang)
        except Exception as fallback:
            raise SpeechError(f'{primary} | fallback: {fallback}') from fallback
