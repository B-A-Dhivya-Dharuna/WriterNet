"""Curvature-tolerant handwriting word/line finder for OCR input.

Why this exists: horizontal density bands (document.segment_lines) cut strokes
when text is curved or tilted. Here we (1) normalise the background, (2) find
ink blobs, (3) merge letters into word boxes, (4) track words left-to-right
into lines that may rise or fall, and (5) re-stitch each line's word crops
onto a straight strip. This file is OCR-only; the WriterNet writer model keeps
using document.segment_lines unchanged.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
import cv2
from PIL import Image


@dataclass
class Word:
    box: tuple  # x0, y0, x1, y1 in source-image pixels
    @property
    def cx(self): return (self.box[0] + self.box[2]) / 2
    @property
    def cy(self): return (self.box[1] + self.box[3]) / 2
    @property
    def h(self): return self.box[3] - self.box[1]
    @property
    def w(self): return self.box[2] - self.box[0]


@dataclass
class TextLine:
    words: list = field(default_factory=list)


def _background(gray: np.ndarray, work: int = 640) -> np.ndarray:
    """Large-scale paper-brightness estimate, computed on a downscaled copy so the
    cost is independent of photo resolution (a full-res closing with a
    min(h,w)/8 kernel would take seconds on a 12 MP phone photo)."""
    h, w = gray.shape
    scale = min(1.0, work / max(h, w))
    small = cv2.resize(gray, (max(8, int(w * scale)), max(8, int(h * scale))), interpolation=cv2.INTER_AREA) if scale < 1 else gray
    k = max(9, (min(small.shape) // 6) | 1)
    bg = cv2.morphologyEx(small, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    bg = cv2.GaussianBlur(bg, (k | 1, k | 1), 0)
    if scale < 1:
        bg = cv2.resize(bg, (w, h), interpolation=cv2.INTER_LINEAR)
    return bg


def ink_mask(rgb: np.ndarray) -> np.ndarray:
    """Binary ink mask robust to shadows: divide by an estimated background."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    bg = _background(gray)
    norm = np.clip(gray.astype(np.float32) / np.maximum(bg, 1) * 255, 0, 255).astype(np.uint8)
    t, mask = cv2.threshold(norm, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    # After flat-field correction paper is ~230-255 and pen ink is well below 150.
    # Otsu can degenerate on near-binary pages, so clamp it to a sane range.
    t = float(np.clip(t, 150, 200))
    mask = (norm <= t).astype(np.uint8) * 255
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))


def normalize_background(rgb: np.ndarray) -> np.ndarray:
    """Divide each channel by a large-scale background estimate (flat-field
    correction) so shadows/gradients become uniform white paper."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    bg = _background(gray).astype(np.float32)
    out = rgb.astype(np.float32) / np.maximum(bg, 1)[..., None] * 255
    return np.clip(out, 0, 255).astype(np.uint8)


def find_words(rgb: np.ndarray, gap_factor: float = 0.55):
    mask = ink_mask(rgb)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    comps = [(s[0], s[1], s[0] + s[2], s[1] + s[3], s[4]) for s in stats[1:] if s[4] >= 12]
    if not comps:
        return [], mask
    heights = np.array([c[3] - c[1] for c in comps])
    ref = float(np.percentile(heights, 75))  # typical letter/word height
    kx = max(3, int(ref * gap_factor))
    ky = max(1, int(ref * 0.15))
    merged = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_RECT, (kx, ky)))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(merged, connectivity=8)
    words = []
    for s in stats[1:]:
        x, y, w, h, area = s
        ink = int((mask[y:y + h, x:x + w] > 0).sum())
        if ink < 15 or h < 4:
            continue
        words.append(Word((int(x), int(y), int(x + w), int(y + h))))
    return words, mask


def estimate_curve(words, img_w, img_h):
    """Find y = s*xn + c*xn^2 (xn in [-1,1]) that makes word centres collapse into
    horizontal bands. Objective: pairwise Gaussian-kernel agreement of corrected
    y-positions, sum_ij w_i w_j exp(-(y'_i - y'_j)^2 / 2 sigma^2), minus a small
    curvature penalty. Smooth in (s, c) (no bin-edge artefacts); coarse-to-fine grid.
    Returns (f, (s, c))."""
    cx = np.array([w.cx for w in words]); cy = np.array([w.cy for w in words])
    wt = np.array([w.w for w in words], dtype=np.float64)
    if len(words) > 150:                               # cap O(n^2) cost deterministically
        keep = np.argsort(-wt)[:150]; cx, cy, wt = cx[keep], cy[keep], wt[keep]
    med_h = float(np.median([w.h for w in words]))
    xn = (cx - img_w / 2) / (img_w / 2)
    sigma = 0.25 * med_h
    W2 = wt[:, None] * wt[None, :]
    rng = max(1.2 * med_h, 0.1 * img_h)
    norm = float(W2.sum())

    def score(s, c):
        yp = cy - (s * xn + c * xn ** 2)
        d = yp[:, None] - yp[None, :]
        return float((W2 * np.exp(-d * d / (2 * sigma ** 2))).sum()) - 0.01 * norm * (c * c) / (rng * rng)

    # Stage 1: global tilt only (c=0), up to +-15 degrees, fine 1-D scan.
    s_max = np.tan(np.radians(15)) * (img_w / 2)
    best = (-1e18, 0.0, 0.0)
    for s in np.linspace(-s_max, s_max, 151):
        v = score(s, 0.0)
        if v > best[0]: best = (v, s, 0.0)
    # Stage 2: curvature + tilt refinement around the tilt estimate.
    s0 = best[1]
    for s in np.linspace(s0 - rng, s0 + rng, 17):
        for c in np.linspace(-rng, rng, 17):
            v = score(s, c)
            if v > best[0]: best = (v, s, c)
    step = rng / 8
    for s in np.linspace(best[1] - step, best[1] + step, 9):
        for c in np.linspace(best[2] - step, best[2] + step, 9):
            v = score(s, c)
            if v > best[0]: best = (v, s, c)
    _, s, c = best
    f = lambda x: s * ((x - img_w / 2) / (img_w / 2)) + c * ((x - img_w / 2) / (img_w / 2)) ** 2
    return f, (float(s), float(c))


def cluster_bands(yp, wt, med_h, gap_factor=0.45):
    """1-D split of straightened y-positions: a gap larger than ~0.45 word heights
    starts a new line (measured on the sample, inter-line gaps ~0.5 h and the
    largest within-line scatter ~0.38 h)."""
    order = np.argsort(yp)
    thr = gap_factor * med_h
    groups, cur = [], [order[0]]
    for i, j in zip(order[:-1], order[1:]):
        if yp[j] - yp[i] > thr:
            groups.append(cur); cur = []
        cur.append(j)
    groups.append(cur)
    return [float(np.average(yp[g], weights=wt[g])) for g in groups]


def find_lines(rgb):
    """Returns (lines, info). Each line = list of word boxes in reading order,
    plus a per-line ink mask so neighbours' strokes can be blanked in crops."""
    H, W = rgb.shape[:2]
    words, mask = find_words(rgb)
    if not words:
        return [], {}
    med_h = float(np.median([w.h for w in words]))
    big = [w for w in words if w.w >= 0.8 * med_h] or words  # ignore dots/specks when fitting
    f, params = estimate_curve(words, W, H)
    yp_w = np.array([w.cy - f(w.cx) for w in big]); wt = np.array([w.w for w in big], float)
    centers = cluster_bands(yp_w, wt, med_h)
    n, lab, stats, cent = cv2.connectedComponentsWithStats(mask, connectivity=8)
    comp_line = np.full(n, -1, int)
    for k in range(1, n):
        if stats[k, 4] < 12:
            continue
        yp = cent[k][1] - f(cent[k][0])
        d = np.abs(np.array(centers) - yp); j = int(np.argmin(d))
        if d[j] <= 1.1 * med_h:
            comp_line[k] = j
    lines = []
    ref = float(np.percentile([w.h for w in words], 75))
    kx = max(3, int(ref * 0.55)); ky = max(1, int(ref * 0.15))
    for j in np.argsort(centers):
        lm = (comp_line[lab] == j).astype(np.uint8) * 255
        mg = cv2.dilate(lm, cv2.getStructuringElement(cv2.MORPH_RECT, (kx, ky)))
        n2, l2, st2, _ = cv2.connectedComponentsWithStats(mg, connectivity=8)
        ws = []
        for s in st2[1:]:
            x, y, w, h, _a = s
            if int((lm[y:y + h, x:x + w] > 0).sum()) >= 15 and h >= 4:
                ws.append(Word((int(x), int(y), int(x + w), int(y + h))))
        if ws:
            ws.sort(key=lambda w: w.cx)
            lines.append(TextLine(ws))
            lines[-1].mask = lm
    return lines, {'curve': params, 'bands': centers, 'med_h': med_h}


def foreign_ink(mask, line_mask):
    kernel = np.ones((3, 3), np.uint8)
    return cv2.dilate(cv2.bitwise_and(mask, cv2.bitwise_not(cv2.dilate(line_mask, kernel))), kernel) > 0


def stitch_line(page: Image.Image, line: TextLine, target_h=64, pad=0.25, gap_px=None, normalize=True, prepared=None):
    """Crop each word (blanking other lines' ink), normalise height, and paste
    onto one straight strip."""
    if prepared is None:
        raw = np.asarray(page.convert('RGB'))
        arr = normalize_background(raw) if normalize else raw
        bgc = np.array([255, 255, 255], np.uint8) if normalize else np.median(raw.reshape(-1, 3), axis=0).astype(np.uint8)
        foreign = foreign_ink(ink_mask(raw), line.mask)
    else:
        arr, bgc, foreign = prepared
    H, W = arr.shape[:2]
    crops = []
    for w in line.words:
        x0, y0, x1, y1 = w.box
        p = int(pad * w.h)
        a, b, c, d = max(0, x0 - p), max(0, y0 - p), min(W, x1 + p), min(H, y1 + p)
        patch = arr[b:d, a:c].copy()
        patch[foreign[b:d, a:c]] = bgc
        crops.append(Image.fromarray(patch))
    med = float(np.median([c.height for c in crops]))
    resized = []
    for c in crops:
        s = target_h / med
        s = min(s, target_h * 1.6 / c.height)
        s = max(s, 24 / c.height)
        resized.append(c.resize((max(1, round(c.width * s)), max(1, round(c.height * s))), Image.Resampling.LANCZOS))
    gap = gap_px or int(target_h * 0.5)
    Wt = sum(r.width for r in resized) + gap * (len(resized) - 1)
    Ht = int(max(r.height for r in resized))
    strip = Image.new('RGB', (Wt, Ht), tuple(int(v) for v in bgc))
    x = 0
    for r in resized:
        strip.paste(r, (x, (Ht - r.height) // 2)); x += r.width + gap
    return strip


def chunk_line(line, max_aspect=12.0, target_h=64):
    """Split a line into word groups so each stitched strip keeps a moderate
    aspect ratio (avoids 20:1 squashing in the 384x384 TrOCR input)."""
    chunks, cur, cur_w = [], [], 0.0
    med = float(np.median([w.h for w in line.words]))
    for w in line.words:
        sw = w.w * (target_h / med) + 0.5 * target_h
        if cur and (cur_w + sw) / target_h > max_aspect:
            chunks.append(cur); cur, cur_w = [], 0.0
        cur.append(w); cur_w += sw
    if cur: chunks.append(cur)
    out = []
    for ws in chunks:
        t = TextLine(ws); t.mask = line.mask; out.append(t)
    return out


WORK_MAX_SIDE = 1600  # detection works at a canonical size; TrOCR only sees 384x384 anyway


CANON_LETTER_H = 24.0  # target 75th-percentile letter-blob height (px) for detection


def prepare(page: Image.Image, max_side: int = WORK_MAX_SIDE):
    """Bring any photo to a canonical, content-relative size: first cap the long
    side (cheap), then rescale so the typical ink-blob height is CANON_LETTER_H.
    This makes absolute-pixel thresholds behave identically for scans and phone
    photos of any resolution. Returns (page, scale_vs_original)."""
    page = page.convert('RGB')
    scale = min(1.0, max_side / max(page.size))
    if scale < 1.0:
        page = page.resize((max(1, round(page.width * scale)), max(1, round(page.height * scale))), Image.Resampling.BOX)
    m = ink_mask(np.asarray(page))
    n, _lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    min_area = max(8, 4e-5 * page.width * page.height)
    hs = [st[k, 3] for k in range(1, n) if st[k, 4] >= min_area]
    if len(hs) >= 5:
        f = min(max_side / max(page.size), float(np.clip(CANON_LETTER_H / float(np.percentile(hs, 75)), 0.4, 2.5)))
        if abs(f - 1) > 0.06:
            interp = Image.Resampling.BOX if f < 1 else Image.Resampling.LANCZOS
            page = page.resize((max(1, round(page.width * f)), max(1, round(page.height * f))), interp)
            scale *= f
    return page, scale


def _derotate(work: Image.Image, info: dict, min_deg: float = 1.5, max_deg: float = 16.0):
    """If the fitted global tilt is significant, rotate the working image level.
    Text descending to the right (dy/dx > 0) is rotated counter-clockwise."""
    s = info.get('curve', (0, 0))[0]
    deg = float(np.degrees(np.arctan(s / (work.width / 2))))
    if not (min_deg <= abs(deg) <= max_deg):
        return work, 0.0
    bg = tuple(int(v) for v in np.median(np.asarray(work).reshape(-1, 3), axis=0))
    return work.rotate(deg, expand=True, resample=Image.Resampling.BICUBIC, fillcolor=bg), deg


def prepare_lines(page, detection=None):
    work, scale, lines, info = detection if detection is not None else detect_page(page)
    info = dict(info)
    work2, deg = _derotate(work, info)
    if deg:
        lines2, info2 = find_lines(np.asarray(work2))
        if lines2:
            work, lines, info = work2, lines2, info2
        else:
            deg = 0.0
    info['scale'] = scale; info['derotated_deg'] = deg
    return work, lines, info


def detect_page(page):
    work, scale = prepare(page)
    lines, info = find_lines(np.asarray(work))
    return work, scale, lines, info


def render_strips(work, lines, normalize=True):
    if not lines:
        return []
    raw = np.asarray(work.convert('RGB'))
    arr = normalize_background(raw) if normalize else raw
    bg = np.array([255, 255, 255], np.uint8) if normalize else np.median(raw.reshape(-1, 3), axis=0).astype(np.uint8)
    mask = ink_mask(raw)
    result = []
    for line in lines:
        prepared = (arr, bg, foreign_ink(mask, line.mask))
        result.append([stitch_line(work, c, normalize=normalize, prepared=prepared) for c in chunk_line(line)])
    return result


def extract_ocr_strips(page: Image.Image, normalize: bool = True):
    work, lines, info = prepare_lines(page)
    return render_strips(work, lines, normalize), lines, info


def line_box(line: TextLine):
    """Union bounding box of a line's words (working coordinates)."""
    return (min(w.box[0] for w in line.words), min(w.box[1] for w in line.words),
            max(w.box[2] for w in line.words), max(w.box[3] for w in line.words))


def detect_line_boxes(page: Image.Image, detection=None):
    """Line boxes mapped back to ORIGINAL image coordinates (for overlays)."""
    work, scale, lines, info = detection if detection is not None else detect_page(page)
    out = []
    for L in lines:
        x0, y0, x1, y1 = line_box(L)
        out.append(tuple(int(round(v / scale)) for v in (x0, y0, x1, y1)))
    return out, info
