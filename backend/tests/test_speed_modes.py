from pathlib import Path
from types import SimpleNamespace
import asyncio
import math
import torch
from PIL import Image
from writernet.ocr import OcrEngine, StripResult, greedy_confidences, ocr_pages
from writernet.translate import Translator
from writernet import speech

SAMPLE = Path(__file__).resolve().parents[1] / 'eval_data/sample_01.jpg'


def test_greedy_confidence_ignores_padding_after_eos():
    # row 0 ends at step 1, row 1 at step 2. Pad has no influence.
    logits = torch.log(torch.tensor([[.1, .8, .1], [.1, .2, .7]]))
    second = torch.log(torch.tensor([[.001, .998, .001], [.1, .8, .1]]))
    gen = SimpleNamespace(sequences=torch.tensor([[0, 1, 0], [0, 2, 1]]), scores=[logits, second])
    c = greedy_confidences(torch, gen, 1)
    assert math.isclose(c[0], .8, rel_tol=1e-6)
    assert math.isclose(c[1], math.sqrt(.7 * .8), rel_tol=1e-6)


def test_fast_and_quality_modes_restore_strip_order():
    import threading
    engine = OcrEngine.__new__(OcrEngine)
    engine.device = torch.device('cpu'); engine._torch = torch
    engine._lock = threading.Lock(); engine.batch_size = 4; engine.beams = 1; engine.retry_beams = 2
    calls = []
    class Model:
        generation_config = SimpleNamespace(eos_token_id=1)
        def generate(self, pixel, **opts):
            calls.append(opts)
            n = len(pixel)
            seq = torch.stack([torch.zeros(n, dtype=torch.long), pixel.long()], dim=1)
            if opts['num_beams'] == 1:
                return SimpleNamespace(sequences=seq, scores=[torch.ones(n, 100)])
            return SimpleNamespace(sequences=seq, sequences_scores=torch.full((n,), -0.3))
    class Processor:
        def __call__(self, images, **kwargs):
            return SimpleNamespace(pixel_values=torch.tensor([im.width for im in images]))
        def batch_decode(self, sequences, **kwargs):
            return [str(int(row[-1])) for row in sequences]
    engine.model = Model(); engine.processor = Processor()
    strips = [Image.new('RGB', (w, 20), 'white') for w in (50, 20, 30)]
    assert [r.text for r in engine.recognize(strips)] == ['56', '26', '36']
    engine.recognize(strips, 'raw'); engine.recognize_quality(strips)
    assert [c['num_beams'] for c in calls] == [1, 2, 4]
    assert all(c['use_cache'] for c in calls)
    assert 'early_stopping' not in calls[0]


def test_quality_ocr_compares_both_variants():
    class Engine:
        checkpoint = 'fake'; device = 'cpu'
        def recognize(self, *args): raise AssertionError('fast path used in quality mode')
        def recognize_quality(self, strips, variant):
            return [StripResult(variant, .8 if variant == 'raw' else .7, variant) for _ in strips]
    r = ocr_pages([Image.open(SAMPLE).convert('RGB')], Engine(), compare_variants=True)
    assert r.strip_count > 0 and r.retry_count == r.strip_count
    assert all(c['variant'] == 'raw' for line in r.lines for c in line['chunks'])
    assert {'first_pass', 'retry', 'recognition', 'segmentation'} <= r.timings_ms.keys()


def test_translation_quality_path():
    tr = Translator()
    tr._local = lambda *args: 'fast'
    tr._local_quality = lambda *args: 'quality'
    assert tr.translate('hello', 'ta')[0] == 'fast'
    assert tr.translate('hello', 'ta', quality=True)[0] == 'quality'


def test_speech_does_not_fetch_voice_list_on_success(monkeypatch):
    async def discovery(*args): raise AssertionError('unnecessary network lookup')
    async def synthesis(text, voice):
        assert voice == speech.VOICES['en']
        return speech.SpeechResult(b'audio', 'audio/mpeg', timings_ms={'synthesis': 5, 'alignment': 0})
    monkeypatch.setattr(speech, '_resolve_voice', discovery)
    monkeypatch.setattr(speech, '_synthesize_edge_voice', synthesis)
    assert asyncio.run(speech.synthesize_edge('Hello', 'en')).audio == b'audio'
