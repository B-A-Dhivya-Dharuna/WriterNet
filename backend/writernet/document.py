"""Heuristic handwriting-line segmentation for scanned pages (no OCR)."""
from dataclasses import dataclass
import io
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageOps

@dataclass
class LineRegion:
    page: int
    box: tuple
    image: Image.Image


def load_document(data: bytes, filename: str, dpi: int = 150, max_pages: int = 20):
    suffix = filename.lower().rsplit('.', 1)[-1]
    if suffix == 'pdf':
        import fitz
        pages = []
        with fitz.open(stream=data, filetype='pdf') as pdf:
            if pdf.page_count > max_pages:
                raise ValueError(f'PDF has {pdf.page_count} pages; maximum is {max_pages}.')
            for page in pdf:
                pix = page.get_pixmap(matrix=fitz.Matrix(dpi / 72, dpi / 72), alpha=False)
                pages.append(Image.frombytes('RGB', (pix.width, pix.height), pix.samples))
        return pages
    if suffix in ('png', 'jpg', 'jpeg', 'tif', 'tiff', 'bmp', 'webp'):
        with Image.open(io.BytesIO(data)) as im:
            return [ImageOps.exif_transpose(im).convert('RGB')]
    raise ValueError('Supported formats: PDF, PNG, JPG, TIFF, BMP, WEBP.')


def segment_lines(page_image: Image.Image, page_number=1, min_ink_pixels=12):
    """Estimate line bands from horizontal ink-density peaks (no OCR).

    Works best for one-column, approximately horizontal handwritten lines.
    Rule lines, touching ascenders and descenders, and skew remain limitations.
    """
    from scipy.ndimage import gaussian_filter1d
    from scipy.signal import find_peaks

    rgb = np.asarray(page_image.convert('RGB'))
    h, w = rgb.shape[:2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    mask = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY_INV, 35, 13)
    # Remove long horizontal rules before finding handwriting density peaks.
    horizontal = cv2.morphologyEx(mask, cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (max(40, w // 4), 1)))
    mask = cv2.subtract(mask, horizontal)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))

    density = (mask > 0).sum(axis=1).astype(np.float32)
    smoothed = gaussian_filter1d(density, sigma=max(2, h / 180))
    # Remove local background/noise floor, especially on ruled paper.
    baseline = float(np.percentile(smoothed, 20))
    prominence = max(8.0, float(smoothed.max() - baseline) * 0.20)
    min_spacing = max(14, int(h * 0.055))
    peaks, _ = find_peaks(smoothed, prominence=prominence, distance=min_spacing)
    peaks = sorted(int(v) for v in peaks if smoothed[v] > baseline + prominence)

    if not peaks:
        return []

    # Split adjacent handwriting rows at the lowest ink-density valley.
    cuts = [0]
    for p1, p2 in zip(peaks[:-1], peaks[1:]):
        valley = p1 + int(np.argmin(smoothed[p1:p2 + 1]))
        cuts.append(valley)
    cuts.append(h)

    output = []
    for i, peak in enumerate(peaks):
        top, bottom = cuts[i], cuts[i + 1]
        if bottom - top < 8:
            continue
        roi = mask[top:bottom]
        ys, xs = np.where(roi > 0)
        if len(xs) < max(30, w * .015):
            continue
        # The vertical band comes from density valleys; do not expand it into
        # the next line. Horizontal padding preserves handwriting endpoints.
        left = max(0, int(xs.min()) - 8)
        right = min(w, int(xs.max()) + 9)
        if right - left < max(35, int(w * .08)):
            continue
        box = (left, int(top), right, int(bottom))
        output.append(LineRegion(page_number, box, page_image.crop(box)))
    return output

def annotate_page(page: Image.Image, regions, labels):
    colors = ['#e63946', '#2563eb', '#16a34a', '#a855f7', '#f59e0b', '#0891b2', '#db2777', '#65a30d']
    output = page.convert('RGB').copy()
    draw = ImageDraw.Draw(output)
    line_width = max(2, output.width // 450)
    for region, label in zip(regions, labels):
        color = colors[int(label) % len(colors)]
        draw.rectangle(region.box, outline=color, width=line_width)
        x, y, _, _ = region.box
        text = f'Group {int(label)+1}'
        bounds = draw.textbbox((x, max(0, y - 17)), text)
        draw.rectangle(bounds, fill=color)
        draw.text((x, max(0, y - 17)), text, fill='white')
    return output
