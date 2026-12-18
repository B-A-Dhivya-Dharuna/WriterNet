from pathlib import Path
from PIL import Image
from writernet import linefinder as lf
from writernet.ocr import ocr_pages, StripResult

SAMPLE = Path(__file__).resolve().parents[1] / 'eval_data/sample_01.jpg'

def test_blank_page():
    strips, lines, _ = lf.extract_ocr_strips(Image.new('RGB', (800, 600), 'white'))
    assert strips == lines == []

def test_cached_detection_and_single_normalization(monkeypatch):
    page = Image.open(SAMPLE).convert('RGB')
    detection = lf.detect_page(page)
    work, lines, _ = lf.prepare_lines(page, detection)
    original = lf.normalize_background
    calls = []
    def counted(raw):
        calls.append(1)
        return original(raw)
    monkeypatch.setattr(lf, 'normalize_background', counted)
    assert len(lf.render_strips(work, lines)) == 3
    assert len(calls) == 1

def test_empty_chunk_retries_raw():
    class Engine:
        checkpoint = 'fake'; device = 'cpu'
        def recognize(self, strips, variant):
            return [StripResult('' if variant == 'normalized' else 'recovered', .2 if variant == 'normalized' else .8, variant) for _ in strips]
    result = ocr_pages([Image.open(SAMPLE).convert('RGB')], Engine())
    assert len(result.lines) == 3 and 'recovered' in result.text
    assert all(c['variant'] == 'raw' for l in result.lines for c in l['chunks'])
