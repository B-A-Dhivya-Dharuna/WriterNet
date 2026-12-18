import os
from writernet import translate as T

def test_sentence_split_and_rejoin_roundtrip():
    text = 'Hello there. How are you?\n\nSecond line!'
    pieces = T.split_sentences(text)
    done = {i: p.upper() for i, p in enumerate(pieces) if p not in ('', '\n')}
    assert T.rejoin(pieces, done) == 'HELLO THERE. HOW ARE YOU?\n\nSECOND LINE!'

def test_long_sentence_is_wrapped():
    assert all(len(p) <= 400 for p in T.split_sentences('word ' * 500))

def test_required_languages_have_nllb_codes():
    for c in ('en', 'ta', 'hi', 'kn', 'te', 'ml'):
        assert c in T.NLLB_CODES

def test_failure_never_echoes_source():
    tr = T.Translator()
    def boom(*a, **k): raise RuntimeError('model unavailable')
    tr._local = boom
    try:
        tr.translate('Hello world', 'ta')
        assert False, 'should have raised'
    except T.TranslationError as e:
        assert 'model unavailable' in str(e)

def test_same_language_is_explicit_noop():
    out, provider = T.Translator().translate('Hi', 'en', 'en')
    assert out == 'Hi' and 'same language' in provider

def test_empty_text_rejected():
    try:
        T.Translator().translate('  ', 'ta'); assert False
    except T.TranslationError:
        pass


def test_offline_success_and_provider():
    tr = T.Translator()
    tr._local = lambda text, source, target: 'வணக்கம்'
    out, provider = tr.translate('Hello', 'ta')
    assert out == 'வணக்கம்'
    assert 'offline NLLB' in provider

def test_no_online_fallback_on_failure():
    tr = T.Translator()
    tr._local = lambda *args: (_ for _ in ()).throw(RuntimeError('model unavailable'))
    try:
        tr.translate('Hello', 'hi')
        assert False, 'must raise'
    except T.TranslationError as exc:
        assert 'model unavailable' in str(exc)
