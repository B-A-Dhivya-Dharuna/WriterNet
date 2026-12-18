"""Wiring test with a stand-in engine: verifies segmentation->strips->line
assembly plumbing on real pixels. It does NOT measure recognition accuracy."""
from pathlib import Path
from PIL import Image
from writernet.ocr import ocr_pages, StripResult, clean_text

class FakeEngine:
    checkpoint = 'fake'; device = 'cpu'
    def __init__(self): self.calls = []
    def recognize(self, strips, variant='normalized'):
        self.calls.append(len(strips))
        assert all(isinstance(s, Image.Image) and s.height >= 20 for s in strips)
        return [StripResult(f'w{i}', 0.9, variant) for i in range(len(strips))]

SAMPLE = Path(__file__).resolve().parents[1] / 'eval_data' / 'sample_01.jpg'

def test_pipeline_batches_all_strips_once_and_builds_lines():
    eng = FakeEngine()
    res = ocr_pages([Image.open(SAMPLE).convert('RGB')], eng)
    assert len(eng.calls) == 1 and len(res.lines) == 3
    assert res.text.count('\n') == 2 and res.timings_ms['segmentation'] >= 0

def test_compare_variants_decodes_twice():
    eng = FakeEngine()
    ocr_pages([Image.open(SAMPLE).convert('RGB')], eng, compare_variants=True)
    assert len(eng.calls) == 2

def test_clean_text_fixes_detached_punctuation():
    assert clean_text('hello , world .') == 'hello, world.'
