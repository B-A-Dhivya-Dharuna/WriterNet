"""Tests for the curve-tolerant line finder (no ML dependencies)."""
import importlib.util, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

_p = Path(__file__).resolve().parents[1] / 'writernet' / 'linefinder.py'
_spec = importlib.util.spec_from_file_location('linefinder', _p)
lf = importlib.util.module_from_spec(_spec); sys.modules['linefinder'] = lf; _spec.loader.exec_module(lf)


def _curved_page(rows=3, words=5, arch=25, spacing=70, w=1100, h=330):
    img = Image.new('RGB', (w, h), (190, 190, 185)); d = ImageDraw.Draw(img)
    for r in range(rows):
        for k in range(words):
            x = 40 + k * 205
            y0 = 60 + r * spacing + arch * ((x + 80 - w / 2) / (w / 2)) ** 2
            for j in range(6):  # a "word": 6 connected-looking strokes
                xx = x + j * 25
                d.line([(xx, y0), (xx + 12, y0 + 22), (xx + 22, y0 + 4)], fill=(30, 20, 120), width=4)
            d.line([(x, y0 + 14), (x + 150, y0 + 14)], fill=(30, 20, 120), width=3)
    return img


def test_curved_rows_are_separated():
    page = _curved_page()
    strips, lines, info = lf.extract_ocr_strips(page)
    assert len(lines) == 3, info
    assert all(len(L.words) == 5 for L in lines)


def test_strips_have_ocr_friendly_aspect():
    strips, _, _ = lf.extract_ocr_strips(_curved_page())
    for line in strips:
        for s in line:
            assert 1.0 <= s.width / s.height <= 14.0


def test_real_camera_photo_lines():
    f = list(Path('/mnt/user-data/uploads').glob('*WhatsApp*jpeg'))
    if not f:  # only meaningful where the sample photo is present
        return
    strips, lines, _ = lf.extract_ocr_strips(Image.open(f[0]).convert('RGB'))
    assert len(lines) == 3  # three handwritten lines


# ---- regression tests on the supplied camera photo (kept in eval_data/) ----
_SAMPLE = Path(__file__).resolve().parents[1] / 'eval_data' / 'sample_01.jpg'


def _words(img):
    _, lines, info = lf.extract_ocr_strips(img)
    return [len(L.words) for L in lines], info


def test_sample_is_resolution_invariant():
    im = Image.open(_SAMPLE).convert('RGB')
    for w in (800, 1280, 2560, 5120):
        counts, _ = _words(im.resize((w, round(im.height * w / im.width)), Image.LANCZOS))
        assert len(counts) == 3, (w, counts)
        assert 17 <= sum(counts) <= 21, (w, counts)


def test_sample_survives_camera_tilt():
    im = Image.open(_SAMPLE).convert('RGB')
    for ang in (-6, -3, 3, 6):
        r = im.rotate(ang, expand=True, resample=Image.BICUBIC, fillcolor=(175, 175, 170))
        counts, info = _words(r)
        assert len(counts) == 3 and sum(counts) >= 17, (ang, counts)
        assert abs(info['derotated_deg']) > 0 or abs(ang) < 3


def test_large_photo_is_fast():
    import time
    im = Image.open(_SAMPLE).convert('RGB').resize((4000, 1153), Image.BICUBIC)
    t = time.perf_counter(); lf.extract_ocr_strips(im)
    assert time.perf_counter() - t < 3.0
