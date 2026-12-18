import asyncio, sys, types
from writernet import speech
from writernet.speech import align_tokens

def ev(*items):  # (text,start,end)
    return [{'text': t, 'start': s, 'end': e} for t, s, e in items]

def test_exact_alignment_uses_engine_times():
    words, mode = align_tokens('Hello, world!', ev(('Hello', .1, .5), ('world', .6, 1.0)), 1.2)
    assert mode == 'word' and [w['start'] for w in words] == [.1, .6] and all(w['exact'] for w in words)

def test_not_equal_split_of_duration():
    # uneven real timings must be preserved (not total/len)
    words, _ = align_tokens('a bb ccc', ev(('a', 0, .1), ('bb', .1, .9), ('ccc', .9, 1.0)), 1.0)
    assert [w['end'] - w['start'] for w in words] != [1 / 3] * 3

def test_missing_event_is_interpolated_and_flagged():
    words, mode = align_tokens('one two three four', ev(('one', 0, .4), ('three', 1.0, 1.4), ('four', 1.4, 2.0)), 2.0)
    assert mode == 'partial' and words[1]['exact'] is False and .4 <= words[1]['start'] <= 1.0

def test_no_events_means_none():
    assert align_tokens('hello', [], 1.0) == ([], 'none')

def test_unicode_tokens():
    words, mode = align_tokens('வணக்கம் உலகம்', ev(('வணக்கம்', 0, .5), ('உலகம்', .5, 1)), 1)
    assert mode == 'word' and words[0]['text'] == 'வணக்கம்'

def _fake_edge(events, audio=b'ID3fakeaudio', boundary_kw=True):
    mod = types.ModuleType('edge_tts')
    async def list_voices(): return [{'ShortName': 'ta-IN-PallaviNeural', 'Locale': 'ta-IN'}, {'ShortName': 'en-US-AriaNeural', 'Locale': 'en-US'}]
    class Communicate:
        def __init__(self, text, voice, boundary='SentenceBoundary'): self.boundary = boundary
        async def stream(self):
            yield {'type': 'audio', 'data': audio}
            for e in events: yield e
    mod.list_voices, mod.Communicate = list_voices, Communicate
    return mod

def test_edge_stream_parsing_word_events():
    sys.modules['edge_tts'] = _fake_edge([
        {'type': 'WordBoundary', 'offset': 1_000_000, 'duration': 4_000_000, 'text': 'Hello'},
        {'type': 'WordBoundary', 'offset': 6_000_000, 'duration': 4_000_000, 'text': 'world'}])
    speech._voice_cache = None
    r = asyncio.run(speech.synthesize_edge('Hello world', 'en'))
    assert r.mode == 'word' and r.words[1]['start'] == 0.6 and r.engine == 'edge-tts' and r.mime == 'audio/mpeg'

def test_edge_sentence_only_is_labeled_not_faked():
    sys.modules['edge_tts'] = _fake_edge([{'type': 'SentenceBoundary', 'offset': 0, 'duration': 20_000_000, 'text': 'Hello world'}])
    speech._voice_cache = None
    r = asyncio.run(speech.synthesize_edge('Hello world', 'en'))
    assert r.mode == 'sentence' and r.words == [] and len(r.segments) == 1

def test_speech_module_has_no_external_executable_dependency():
    import ast
    tree = ast.parse(open(speech.__file__, encoding="utf-8").read())
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import): imported |= {a.name.split(".")[0] for a in node.names}
        if isinstance(node, ast.ImportFrom) and node.module: imported.add(node.module.split(".")[0])
    assert not imported & {"subprocess", "pydub", "imageio_ffmpeg", "pyttsx3", "shutil"}
