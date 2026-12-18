"""Measure OCR accuracy against ground truth. Prints WER, word accuracy and CER.

Dataset layout (eval_data/): image files (jpg/png/...) each with a same-named .txt
containing the reference transcription.

  python scripts/eval_ocr.py                       # new pipeline
  python scripts/eval_ocr.py --legacy              # ALSO score the old pipeline (horizontal bands + per-line TrOCR)
  python scripts/eval_ocr.py --compare-variants    # ALSO score confidence-based variant selection
  python scripts/eval_ocr.py --data D --json out.json

Word accuracy = 1 - WER, WER = (S + D + I) / reference words. Aggregates are
micro-averaged (summed errors / summed reference length), not per-sample means.
Nothing here is mocked: it loads the real TrOCR model.
"""
import argparse, json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from PIL import Image
from writernet.metrics import wer, cer
from writernet.ocr import OcrEngine, ocr_pages

ROOT = Path(__file__).resolve().parents[1]


def legacy_text(img, engine):
    """The previous pipeline: horizontal density bands, one whole-line crop at a time."""
    from writernet.document import segment_lines
    regions = segment_lines(img, 1)
    return '\n'.join(r.text for r in engine.recognize([r.image for r in regions])) if regions else ''


def score(label, refs, hyps):
    tot = {'S': 0, 'D': 0, 'I': 0, 'N': 0}; cs = {'e': 0, 'n': 0}
    for r, h in zip(refs, hyps):
        w, c = wer(r, h), cer(r, h)
        for k in 'SDI': tot[k] += w[k]
        tot['N'] += w['ref_words']; cs['e'] += c['S'] + c['D'] + c['I']; cs['n'] += c['ref_chars']
    W = (tot['S'] + tot['D'] + tot['I']) / max(1, tot['N']); C = cs['e'] / max(1, cs['n'])
    return {'label': label, 'WER': round(W, 4), 'word_accuracy': round(1 - W, 4), 'CER': round(C, 4),
            'S': tot['S'], 'D': tot['D'], 'I': tot['I'], 'ref_words': tot['N'], 'samples': len(refs)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default=str(ROOT / 'eval_data')); ap.add_argument('--legacy', action='store_true')
    ap.add_argument('--compare-variants', action='store_true'); ap.add_argument('--json')
    a = ap.parse_args()
    items = [(p, p.with_suffix('.txt')) for p in sorted(Path(a.data).iterdir())
             if p.suffix.lower() in {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'} and p.with_suffix('.txt').exists()]
    if not items: sys.exit(f'No image+.txt pairs found in {a.data}')
    t0 = time.perf_counter(); engine = OcrEngine(); print(f'model {engine.checkpoint} on {engine.device}, loaded in {time.perf_counter() - t0:.1f}s')
    refs = [t.read_text(encoding='utf-8').strip() for _, t in items]
    imgs = [Image.open(p).convert('RGB') for p, _ in items]
    runs = {'new pipeline': [ocr_pages([im], engine).text.replace('\n', ' ') for im in imgs]}
    if a.compare_variants: runs['new + variant selection'] = [ocr_pages([im], engine, True).text.replace('\n', ' ') for im in imgs]
    if a.legacy: runs['legacy pipeline'] = [legacy_text(im, engine).replace('\n', ' ') for im in imgs]
    out = []
    for name, hyps in runs.items():
        s = score(name, refs, hyps); out.append(s)
        print(f"\n== {name}: WER {s['WER']:.1%} | word accuracy {s['word_accuracy']:.1%} | CER {s['CER']:.1%} "
              f"(S={s['S']} D={s['D']} I={s['I']} over {s['ref_words']} words, {s['samples']} samples)")
        for (p, _), r, h in zip(items, refs, hyps):
            print(f'  {p.name}\n    REF: {r}\n    HYP: {h}')
    verdict = 'MET' if out[0]['word_accuracy'] >= 0.85 else 'NOT MET'
    print(f"\n85% word-accuracy target {verdict} by the new pipeline on this dataset ({out[0]['samples']} samples; "
          'a handful of samples cannot establish general accuracy).')
    if a.json: Path(a.json).write_text(json.dumps(out, indent=2), encoding='utf-8')


if __name__ == '__main__': main()
