"""Handwriting OCR: curve-aware line/word finding -> batched TrOCR decoding.

Pipeline
  page -> linefinder (flat-field, word blobs, curve fit, per-line strips)
       -> batched TrOCR decoding over strips
       -> text per line (strips joined by spaces), lines joined by newlines.

Confidence is the geometric-mean generated-token probability (greedy) or
exp(sequences_scores) (beam search, length_penalty=1).
It is the model's own belief, NOT a measured accuracy; accuracy is measured by
scripts/eval_ocr.py against ground-truth transcriptions.
"""
from __future__ import annotations
import math
import os
import re
import threading
import time
from dataclasses import dataclass, field

from PIL import Image

from .linefinder import prepare_lines, render_strips
from .runtime import configure_torch

DEFAULT_MODEL = 'microsoft/trocr-base-handwritten'


@dataclass
class StripResult:
    text: str
    confidence: float
    variant: str = 'normalized'


@dataclass
class OcrResult:
    lines: list = field(default_factory=list)   # [{'line':int,'text':str,'confidence':float,'chunks':[...]}]
    text: str = ''
    timings_ms: dict = field(default_factory=dict)
    model: str = ''
    device: str = ''
    strip_count: int = 0
    retry_count: int = 0


def _pad(img: Image.Image, frac=0.08) -> Image.Image:
    """White margin so first/last strokes never touch the crop edge."""
    p = max(3, int(img.height * frac))
    canvas = Image.new('RGB', (img.width + 2 * p, img.height + 2 * p), (255, 255, 255))
    canvas.paste(img.convert('RGB'), (p, p))
    return canvas


def clean_text(text: str) -> str:
    text = re.sub(r'\s+([,.;:!?])', r'\1', text.strip())   # TrOCR often emits " ," / " ."
    return re.sub(r'\s{2,}', ' ', text)


def greedy_confidences(torch, gen, eos_token_id):
    """Average log probability up to and including the first EOS, not padding."""
    n = len(gen.scores)
    if not n:
        return [float('nan')] * gen.sequences.shape[0]
    tokens = gen.sequences[:, -n:]
    eos = [] if eos_token_id is None else ([eos_token_id] if isinstance(eos_token_id, int) else eos_token_id)
    active = torch.ones(tokens.shape[0], dtype=torch.bool, device=tokens.device)
    sums = torch.zeros(tokens.shape[0], device=tokens.device)
    counts = torch.zeros_like(sums)
    for j, logits in enumerate(gen.scores):
        token = tokens[:, j]
        lp = torch.log_softmax(logits.float(), dim=-1).gather(1, token[:, None]).squeeze(1)
        sums += torch.where(active, lp, 0.0)
        counts += active
        for e in eos:
            active = active & (token != e)
    return torch.exp(sums / counts.clamp_min(1)).cpu().tolist()


class OcrEngine:
    """Loads TrOCR once; thread-safe batched inference."""

    def __init__(self, checkpoint: str | None = None, device: str | None = None,
                 beams: int | None = None, batch_size: int | None = None, quantize: bool | None = None):
        import torch
        configure_torch(torch)
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel
        self.checkpoint = checkpoint or os.getenv('TROCR_MODEL', DEFAULT_MODEL)
        self.device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        self.beams = beams or max(1, int(os.getenv('TROCR_BEAMS', '1')))
        self.retry_beams = max(1, int(os.getenv('TROCR_RETRY_BEAMS', '2')))
        self.retry_threshold = float(os.getenv('TROCR_RETRY_THRESHOLD', '0.30'))
        self.batch_size = batch_size or max(1, int(os.getenv('TROCR_BATCH', '4' if self.device.type == 'cpu' else '8')))
        self.processor = TrOCRProcessor.from_pretrained(self.checkpoint)
        model = VisionEncoderDecoderModel.from_pretrained(self.checkpoint)
        model.eval()
        # Optional int8 dynamic quantisation for CPU speed; may cost accuracy, so opt-in only.
        if (quantize if quantize is not None else os.getenv('TROCR_QUANTIZE') == '1') and self.device.type == 'cpu':
            model = torch.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
        self.model = model.to(self.device)
        self._lock = threading.Lock()
        self._torch = torch

    def recognize_quality(self, strips, variant='normalized'):
        return self.recognize(strips, variant, beams=4)

    def recognize(self, strips: list, variant: str = 'normalized', beams=None) -> list[StripResult]:
        torch = self._torch
        out = {}
        # Similar-width strips tend to need similar token counts, so fewer finished
        # sequences sit idle waiting for the longest one. Restore original order.
        order = sorted(range(len(strips)), key=lambda j: strips[j].width / max(1, strips[j].height))
        beams = beams or (self.retry_beams if variant == 'raw' else self.beams)
        for i in range(0, len(strips), self.batch_size):
            ids = order[i:i + self.batch_size]
            batch = [_pad(strips[j]) for j in ids]
            pixel = self.processor(images=batch, return_tensors='pt').pixel_values.to(self.device)
            options = dict(num_beams=beams, max_new_tokens=96, use_cache=True,
                           output_scores=True, return_dict_in_generate=True, do_sample=False)
            if beams > 1:
                options.update(length_penalty=1.0, early_stopping=True)
            with self._lock, torch.inference_mode():
                gen = self.model.generate(pixel, **options)
                if beams == 1:
                    scores = greedy_confidences(torch, gen, self.model.generation_config.eos_token_id)
                else:
                    scores = [math.exp(v) for v in gen.sequences_scores.detach().cpu().tolist()]
            texts = self.processor.batch_decode(gen.sequences, skip_special_tokens=True)
            for j, t, conf in zip(ids, texts, scores):
                out[j] = StripResult(clean_text(t), conf, variant)
        return [out[j] for j in range(len(strips))]


def ocr_pages(pages, engine: OcrEngine, compare_variants: bool = False, detections=None) -> OcrResult:
    """Run the full OCR pipeline over document pages.

    compare_variants=True decodes both the background-normalised and the raw
    strips and keeps, per strip, the hypothesis with the higher model
    confidence. Whether that beats the single-variant default is an empirical
    question answered by scripts/eval_ocr.py --compare-variants; it is off by default.
    """
    t0 = time.perf_counter()
    all_strips, line_index = [], []
    raw_strips = []
    n_line = 0
    prepared_pages = []
    for i, page in enumerate(pages):
        work, detected, _info = prepare_lines(page, detections.get(i) if detections else None)
        prepared_pages.append((work, detected))
        strips = render_strips(work, detected, normalize=True)
        raws = render_strips(work, detected, normalize=False) if compare_variants else None
        for li, chunks in enumerate(strips):
            n_line += 1
            for ci, s in enumerate(chunks):
                all_strips.append(s); line_index.append(n_line)
                if raws is not None:
                    raw_strips.append(raws[li][ci])
    t_seg = time.perf_counter()
    recognize = getattr(engine, 'recognize_quality', engine.recognize) if compare_variants else engine.recognize
    res = recognize(all_strips, 'normalized') if all_strips else []
    t_first = time.perf_counter()
    retry_count = 0
    if compare_variants and raw_strips:
        retry_count = len(raw_strips)
        alt = recognize(raw_strips, 'raw')
        res = [b if b.text.strip() and (not a.text.strip() or b.confidence > a.confidence) else a for a, b in zip(res, alt)]
    if not compare_variants and res:
        # Retry only empty or low-confidence chunks on the original ink appearance.
        retry = [i for i, r in enumerate(res) if not r.text.strip() or (math.isfinite(r.confidence) and r.confidence < getattr(engine, 'retry_threshold', 0.45))]
        if retry:
            retry_count = len(retry)
            raw_all = []
            for work, detected in prepared_pages:
                raw_all.extend(s for line in render_strips(work, detected, normalize=False) for s in line)
            alternatives = engine.recognize([raw_all[i] for i in retry], 'raw')
            for i, alt in zip(retry, alternatives):
                if alt.text.strip() and (not res[i].text.strip() or alt.confidence > res[i].confidence):
                    res[i] = alt
    t_ocr = time.perf_counter()
    by_line: dict[int, list[StripResult]] = {}
    for ln, r in zip(line_index, res):
        by_line.setdefault(ln, []).append(r)
    lines = []
    for ln in sorted(by_line):
        rs = by_line[ln]
        text = clean_text(' '.join(r.text for r in rs if r.text))
        confs = [r.confidence for r in rs if r.confidence == r.confidence]
        lines.append({'line': ln, 'text': text,
                      'confidence': round(sum(confs) / len(confs), 3) if confs else None,
                      'chunks': [{'text': r.text, 'confidence': None if r.confidence != r.confidence else round(r.confidence, 3),
                                  'variant': r.variant} for r in rs]})
    return OcrResult(lines=lines, text='\n'.join(l['text'] for l in lines if l['text']),
                     timings_ms={'segmentation': round((t_seg - t0) * 1000), 'recognition': round((t_ocr - t_seg) * 1000), 'first_pass': round((t_first - t_seg) * 1000), 'retry': round((t_ocr - t_first) * 1000)},
                     model=engine.checkpoint, device=str(engine.device), strip_count=len(all_strips), retry_count=retry_count)
