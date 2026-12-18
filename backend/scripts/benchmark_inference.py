"""Measure uncached, real model inference and accuracy on your own hardware.

The comparison is a four-beam reference on the *same* pipeline, not a timing
of the previous ZIP. Model download/loading is measured separately. No speech
requests or external translation services are used.
"""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from PIL import Image
from writernet.ocr import OcrEngine, ocr_pages
from writernet.metrics import wer, cer
from writernet.translate import Translator, NLLB_CODES
from writernet.linefinder import detect_page


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('image', type=Path)
    parser.add_argument('--reference', type=Path, help='Ground-truth text file (default: same filename with .txt)')
    parser.add_argument('--runs', type=int, default=2)
    parser.add_argument('--lang', choices=NLLB_CODES, default=None, help='Also compare local translation')
    parser.add_argument('--json', type=Path, help='Save measured results')
    args = parser.parse_args()
    if args.runs < 1:
        parser.error('--runs must be at least 1')
    with Image.open(args.image) as im:
        page = im.convert('RGB')
    refpath = args.reference or args.image.with_suffix('.txt')
    ref = refpath.read_text(encoding='utf-8').strip() if refpath.is_file() else None
    if args.reference and ref is None:
        parser.error('Reference file does not exist')
    t0 = time.perf_counter(); engine = OcrEngine(); load = time.perf_counter() - t0
    print(f'OCR model: {engine.checkpoint} | device: {engine.device} | model download/load: {load:.2f}s', flush=True)
    print(f'CPU threads: {engine._torch.get_num_threads()} | batch size: {engine.batch_size}', flush=True)
    defaults = engine.beams, engine.retry_beams, engine.retry_threshold
    # Detection is outside the measured model load, and shared across modes.
    detection = {0: detect_page(page)}
    rows = []
    outputs = {}
    for i in range(args.runs):
        # Reverse order on alternate runs to reduce warm-up bias.
        modes = ['fast', 'four-beam reference'] if i % 2 == 0 else ['four-beam reference', 'fast']
        for mode in modes:
            engine.beams, engine.retry_beams, engine.retry_threshold = defaults if mode == 'fast' else (4, 4, .45)
            start = time.perf_counter(); r = ocr_pages([page], engine, detections=detection)
            row = {'mode': mode, 'run': i + 1, 'elapsed_s': round(time.perf_counter() - start, 3),
                   'timings_ms': r.timings_ms, 'strips': r.strip_count, 'retries': r.retry_count, 'text': r.text}
            if ref is not None:
                w, c = wer(ref, r.text), cer(ref, r.text)
                row['wer'] = (w['S'] + w['D'] + w['I']) / max(1, w['ref_words'])
                row['cer'] = (c['S'] + c['D'] + c['I']) / max(1, c['ref_chars'])
            rows.append(row); outputs[mode] = r.text
            print(json.dumps(row, ensure_ascii=True), flush=True)
    for mode in outputs:
        print(f'{mode}: median {statistics.median(r["elapsed_s"] for r in rows if r["mode"] == mode):.2f}s', flush=True)
    translation = []
    if args.lang and args.lang != 'en' and outputs['fast'].strip():
        # Same text in both modes so OCR differences do not confound the comparison.
        source = outputs['fast']; tr = Translator()
        t0 = time.perf_counter(); tr.load(); print(f'Translation model load: {time.perf_counter() - t0:.2f}s', flush=True)
        for quality in (False, True):
            t0 = time.perf_counter(); text, _ = tr.translate(source, args.lang, quality=quality)
            row = {'quality': quality, 'elapsed_s': round(time.perf_counter() - t0, 3), 'text': text}
            translation.append(row); print(json.dumps(row, ensure_ascii=True), flush=True)
    if args.json:
        args.json.write_text(json.dumps({'model': engine.checkpoint, 'device': str(engine.device), 'load_s': load, 'ocr': rows, 'translation': translation}, ensure_ascii=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
