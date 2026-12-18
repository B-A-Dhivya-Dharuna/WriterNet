"""WriterNet 2 full-stack API.

Unchanged: WriterNet 1.1 checkpoint, line segmentation + clustering used by /api/analyze.
New: curve-aware OCR pipeline, local multilingual translation with cache, edge-tts
speech with real word timestamps. Models load once at startup (background thread).
"""
from __future__ import annotations
import base64, hashlib, io, os, time, threading
from collections import OrderedDict
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from writernet.document import load_document, segment_lines
from writernet.core import WriterNetService, CLUSTER_THRESHOLD, PAIR_THRESHOLD
from writernet.linefinder import detect_line_boxes, detect_page
from writernet.ocr import OcrEngine, ocr_pages
from writernet.translate import Translator, TranslationError
from writernet.speech import synthesize, SpeechError, VOICES
from writernet.reader import LANGUAGES
from writernet.runtime import configure_torch
import torch
configure_torch(torch)

ROOT = Path(__file__).resolve().parent
DOCUMENTS: dict = {}
LOCK = threading.Lock()
MAX_BYTES = 16 * 1024 * 1024
READY = {'writer': False, 'ocr': False, 'translation': False}
LOAD_ERRORS: dict = {}


class LRU:
    """Small thread-safe LRU used for translation and speech caches."""
    def __init__(self, size): self.size, self.d, self.lock = size, OrderedDict(), threading.Lock()
    def get(self, k):
        with self.lock:
            if k in self.d: self.d.move_to_end(k); return self.d[k]
    def put(self, k, v):
        with self.lock:
            self.d[k] = v; self.d.move_to_end(k)
            while len(self.d) > self.size: self.d.popitem(last=False)


TRANSLATION_CACHE, SPEECH_CACHE = LRU(256), LRU(24)
TRANSLATOR = Translator()
_ocr_lock = threading.Lock(); _OCR: list = []


def encoded(im):
    b = io.BytesIO(); im.save(b, format='PNG', compress_level=1); return 'data:image/png;base64,' + base64.b64encode(b.getvalue()).decode()


def getdoc(doc_id):
    doc = DOCUMENTS.get(doc_id)
    if not doc: raise HTTPException(404, 'Document not found. Upload it again.')
    return doc


@lru_cache(maxsize=1)
def writer_model():
    m = WriterNetService(ROOT / 'models' / 'writernet_v1_1.pth'); READY['writer'] = True; return m


def get_ocr() -> OcrEngine:
    with _ocr_lock:
        if not _OCR:
            try:
                _OCR.append(OcrEngine())
            except Exception as e:
                LOAD_ERRORS['ocr'] = f'{type(e).__name__}: {e}'
                raise HTTPException(503, 'Could not load the TrOCR model (first run needs internet to download ~1.3 GB, '
                                         f'then it is cached). Details: {LOAD_ERRORS["ocr"]}')
            READY['ocr'] = True
        return _OCR[0]


def _warmup():
    """Preload models without running expensive OCR on a blank image."""
    steps = [('writer', lambda: writer_model().embed(Image.new('RGB', (512, 128), 'white'))),
             ('ocr', get_ocr),
             ('translation', lambda: (TRANSLATOR.load(), setattr(TRANSLATOR, '_warm', True)))]
    for name, fn in steps:
        try:
            fn(); READY[name] = True
        except Exception as e:
            LOAD_ERRORS[name] = f'{type(e).__name__}: {e}'


@asynccontextmanager
async def lifespan(_app):
    if os.getenv('WRITERNET_WARMUP', '1') != '0':
        threading.Thread(target=_warmup, daemon=True, name='warmup').start()
    yield


app = FastAPI(title='WriterNet 2.0 API', version='2.1.0', lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=['http://localhost:5173', 'http://127.0.0.1:5173'], allow_methods=['*'], allow_headers=['*'])


def stages(page, contrast=1.3, threshold=145, blur=3):
    rgb = np.array(page.convert('RGB')); gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    adjusted = cv2.convertScaleAbs(gray, alpha=contrast, beta=0)
    k = max(1, int(blur) // 2 * 2 + 1)
    smoothed = cv2.GaussianBlur(adjusted, (k, k), 0)
    _, binary = cv2.threshold(smoothed, int(threshold), 255, cv2.THRESH_BINARY)
    foreground = np.column_stack(np.where(binary < 128))
    deskew = Image.fromarray(binary); angle = 0.0
    if len(foreground) > 100:
        pts = np.column_stack([foreground[:, 1], foreground[:, 0]]).astype(np.float32)
        a = cv2.minAreaRect(pts)[-1]
        angle = (90 + a) if a < -45 else a
        if abs(angle) > 12 or abs(angle) < 0.3: angle = 0.0
        if angle:
            h, w = binary.shape; matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1)
            deskew = Image.fromarray(cv2.warpAffine(binary, matrix, (w, h), borderValue=255))
    return [page, Image.fromarray(gray), Image.fromarray(adjusted), Image.fromarray(smoothed), Image.fromarray(binary), deskew], angle


@app.get('/api/health')
def health():
    return {'ok': True, 'writer_checkpoint': (ROOT / 'models' / 'writernet_v1_1.pth').exists(), 'languages': LANGUAGES,
            'voices': VOICES, 'cluster_threshold': CLUSTER_THRESHOLD, 'pair_threshold': PAIR_THRESHOLD,
            'ready': READY, 'load_errors': LOAD_ERRORS, 'ocr_model': os.getenv('TROCR_MODEL', 'microsoft/trocr-base-handwritten'),
            'translation_model': TRANSLATOR.model_name, 'cuda_available': torch.cuda.is_available(), 'cpu_threads': torch.get_num_threads()}


@app.post('/api/upload')
async def upload(file: UploadFile = File(...), dpi: int = Form(150)):
    start = time.perf_counter(); data = await file.read()
    if len(data) > MAX_BYTES: raise HTTPException(413, 'Maximum file size is 16 MB.')
    try: pages = load_document(data, file.filename or 'upload.png', dpi=dpi, max_pages=5)
    except Exception as e: raise HTTPException(400, str(e))
    if any(p.width * p.height > 14_000_000 for p in pages): raise HTTPException(400, 'Image is too large (14 MP max per page).')
    key = hashlib.sha256(data + str(dpi).encode()).hexdigest()[:24]
    with LOCK:
        if key not in DOCUMENTS:
            DOCUMENTS[key] = {'pages': pages, 'name': file.filename, 'regions': None, 'vectors': None, 'labels': None, 'ocr': {}, 'detections': {}, 'previews': LRU(2)}
        if len(DOCUMENTS) > 12:
            for old in list(DOCUMENTS)[:-12]: DOCUMENTS.pop(old, None)
    return {'id': key, 'name': file.filename, 'pages': len(pages), 'preview': encoded(pages[0]), 'elapsed_ms': round((time.perf_counter() - start) * 1000)}


class PreprocessReq(BaseModel):
    id: str
    contrast: float = Field(1.3, ge=0.5, le=3)
    threshold: int = Field(145, ge=0, le=255)
    blur: int = Field(3, ge=1, le=15)


@app.post('/api/preprocess')
def preprocess(req: PreprocessReq):
    start = time.perf_counter(); doc = getdoc(req.id); page = doc['pages'][0]
    cache_key = (req.contrast, req.threshold, req.blur)
    cached = doc['previews'].get(cache_key)
    if cached is not None:
        return {**cached, 'elapsed_ms': round((time.perf_counter() - start) * 1000), 'cached': True}
    preview = page.copy(); preview.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
    images, angle = stages(preview, req.contrast, req.threshold, req.blur)
    if 0 not in doc['detections']:
        doc['detections'][0] = detect_page(page)
    boxes, info = detect_line_boxes(page, doc['detections'][0])           # curve-aware, same detector the OCR uses
    annotated = preview.copy().convert('RGB'); draw = ImageDraw.Draw(annotated)
    colors = ['#3b82f6', '#10b981', '#f59e0b', '#a855f7']
    for i, b in enumerate(boxes): draw.rectangle(tuple(round(v * (preview.width / page.width if j % 2 == 0 else preview.height / page.height)) for j, v in enumerate(b)), outline=colors[i % len(colors)], width=max(2, preview.width // 400))
    names = ['Original', 'Grayscale', 'Contrast', 'Gaussian smoothing', 'Thresholding', 'Deskew']
    payload = {'stages': [{'name': n, 'image': encoded(im)} for n, im in zip(names, images)], 'final': encoded(annotated),
            'line_boxes': [{'box': list(b), 'line': i + 1} for i, b in enumerate(boxes)], 'angle': round(angle, 3),
            'curve_px': [round(v, 2) for v in info.get('curve', (0, 0))], 'preview_size': list(preview.size)}
    doc['previews'].put(cache_key, payload)
    return {**payload, 'elapsed_ms': round((time.perf_counter() - start) * 1000), 'cached': False}


class DocReq(BaseModel): id: str


@app.post('/api/analyze')          # unchanged behaviour: original WriterNet 1.1 segmentation + clustering
def analyze(req: DocReq):
    start = time.perf_counter(); doc = getdoc(req.id)
    if doc['regions'] is None:
        regions = []
        for i, p in enumerate(doc['pages'], 1): regions.extend(segment_lines(p, i))
        if not regions: raise HTTPException(422, 'No handwriting lines detected. Try a clearer image.')
        if len(regions) > 100: raise HTTPException(422, 'Too many lines; maximum 100.')
        doc['regions'] = regions
    if doc['vectors'] is None:
        labels, vectors = writer_model().cluster([r.image for r in doc['regions']]); doc['labels'] = labels; doc['vectors'] = vectors
    labels, vectors, regions = doc['labels'], doc['vectors'], doc['regions']
    lines = [{'line': i + 1, 'page': r.page, 'box': list(r.box), 'group': int(labels[i]) + 1, 'image': encoded(r.image)} for i, r in enumerate(regions)]
    distances = np.clip(1 - np.asarray(vectors) @ np.asarray(vectors).T, 0, 2).round(4).tolist()
    return {'lines': lines, 'distances': distances, 'groups': len(set(labels)), 'elapsed_ms': round((time.perf_counter() - start) * 1000), 'threshold': CLUSTER_THRESHOLD}


class ExtractReq(BaseModel):
    id: str
    force: bool = False
    compare_variants: bool = False


@app.post('/api/extract')
def extract(req: ExtractReq):
    start = time.perf_counter(); doc = getdoc(req.id)
    key = bool(req.compare_variants)
    if not req.force and key in doc['ocr']:
        return {**doc['ocr'][key], 'cached': True, 'elapsed_ms': round((time.perf_counter() - start) * 1000)}
    cold = not READY['ocr']
    engine = get_ocr()
    load_ms = round((time.perf_counter() - start) * 1000)
    try: res = ocr_pages(doc['pages'], engine, compare_variants=req.compare_variants, detections=doc['detections'])
    except HTTPException: raise
    except Exception as e: raise HTTPException(500, f'OCR failed: {type(e).__name__}: {e}')
    if not res.lines: raise HTTPException(422, 'No handwriting found. Try a clearer, better-lit photo.')
    payload = {'text': res.text, 'lines': res.lines, 'model': res.model, 'device': res.device, 'timings_ms': {**res.timings_ms, 'model_wait': load_ms}, 'strip_count': res.strip_count, 'retry_count': res.retry_count,
               'variants_compared': req.compare_variants}
    doc['ocr'][key] = payload
    return {**payload, 'cached': False, 'cold_start': cold, 'elapsed_ms': round((time.perf_counter() - start) * 1000)}


class TranslateReq(BaseModel):
    text: str = Field(min_length=1, max_length=12000)
    target: str
    source: str = 'en'
    quality: bool = False


@app.post('/api/translate')
def translate(req: TranslateReq):
    start = time.perf_counter()
    if req.target not in LANGUAGES: raise HTTPException(422, 'Unsupported target language.')
    key = (req.text, req.source, req.target, TRANSLATOR.model_name, req.quality)
    hit = TRANSLATION_CACHE.get(key)
    if hit: return {**hit, 'cached': True, 'elapsed_ms': round((time.perf_counter() - start) * 1000)}
    try: text, provider = TRANSLATOR.translate(req.text, req.target, req.source, quality=req.quality)
    except TranslationError as e: raise HTTPException(503, str(e))
    out = {'text': text, 'provider': provider, 'source': req.source, 'target': req.target, 'quality': req.quality}
    TRANSLATION_CACHE.put(key, out)
    return {**out, 'cached': False, 'elapsed_ms': round((time.perf_counter() - start) * 1000)}


class SpeechReq(BaseModel):
    text: str = Field(min_length=1, max_length=3000)
    lang: str = 'en'
    aligned: bool = True        # kept for backward compatibility; alignment is always attempted


@app.post('/api/speech')
async def speech(req: SpeechReq):
    start = time.perf_counter()
    if req.lang not in LANGUAGES: raise HTTPException(422, 'Unsupported speech language.')
    key = (req.text, req.lang)
    hit = SPEECH_CACHE.get(key)
    if hit: return {**hit, 'cached': True, 'elapsed_ms': round((time.perf_counter() - start) * 1000)}
    try: r = await synthesize(req.text, req.lang)
    except SpeechError as e: raise HTTPException(503, f'Speech synthesis unavailable: {e}')
    out = {'audio': 'data:' + r.mime + ';base64,' + base64.b64encode(r.audio).decode(), 'words': r.words, 'segments': r.segments,
           'duration': r.duration, 'engine': r.engine, 'mode': r.mode, 'voice': r.voice, 'notice': r.notice, 'timings_ms': r.timings_ms,
           'lang': req.lang}
    SPEECH_CACHE.put(key, out)
    return {**out, 'cached': False, 'elapsed_ms': round((time.perf_counter() - start) * 1000)}
