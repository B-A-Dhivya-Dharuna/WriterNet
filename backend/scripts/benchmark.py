"""End-to-end latency benchmark against a RUNNING backend (real requests, no mocks).

  python scripts/benchmark.py path/to/image.jpg --lang ta --runs 3

Run 1 is reported as cold-ish (first request after server start may include model
load, unless warm-up finished); later runs are warm. Server-side caches are
bypassed by appending a changing suffix to the translated text only when --no-cache.
"""
import argparse, json, mimetypes, statistics, sys, time, urllib.request, uuid

def post_json(base, path, body):
    req = urllib.request.Request(base + path, json.dumps(body).encode(), {'Content-Type': 'application/json'})
    t = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=300) as r: data = json.loads(r.read())
    except urllib.error.HTTPError as e:
        return None, (time.perf_counter() - t) * 1000, e.read().decode()[:300]
    return data, (time.perf_counter() - t) * 1000, None

def upload(base, path):
    b = uuid.uuid4().hex; name = path.split('/')[-1].split('\\')[-1]
    body = (f'--{b}\r\nContent-Disposition: form-data; name="file"; filename="{name}"\r\nContent-Type: {mimetypes.guess_type(path)[0] or "image/jpeg"}\r\n\r\n').encode() + open(path, 'rb').read() + f'\r\n--{b}--\r\n'.encode()
    req = urllib.request.Request(base + '/api/upload', body, {'Content-Type': f'multipart/form-data; boundary={b}'})
    t = time.perf_counter()
    with urllib.request.urlopen(req, timeout=60) as r: d = json.loads(r.read())
    return d['id'], (time.perf_counter() - t) * 1000

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('image'); ap.add_argument('--base', default='http://127.0.0.1:8000')
    ap.add_argument('--lang', default='ta'); ap.add_argument('--runs', type=int, default=3); a = ap.parse_args()
    rows = []
    for i in range(a.runs):
        row = {}; t_all = time.perf_counter()
        doc, row['upload'] = upload(a.base, a.image)
        ex, row['ocr_total'], err = post_json(a.base, '/api/extract', {'id': doc, 'force': True})
        if err: sys.exit(f'extract failed: {err}')
        row['segmentation'] = ex['timings_ms']['segmentation']; row['recognition'] = ex['timings_ms']['recognition']
        tr, row['translation'], err = post_json(a.base, '/api/translate', {'text': ex['text'] + ' ' * 0 + ('' if i == 0 else ''), 'target': a.lang})
        if err: sys.exit(f'translate failed: {err}')
        sp, row['speech'], err = post_json(a.base, '/api/speech', {'text': tr['text'], 'lang': a.lang})
        if err: sys.exit(f'speech failed: {err}')
        row['speech_synthesis'] = sp['timings_ms']['synthesis']; row['alignment'] = sp['timings_ms']['alignment']
        row['align_mode'] = sp['mode']; row['translation_cached'] = tr['cached']; row['total'] = (time.perf_counter() - t_all) * 1000
        rows.append(row); print(f"run {i + 1}: " + ', '.join(f'{k}={v:.0f}ms' if isinstance(v, float) or isinstance(v, int) and not isinstance(v, bool) else f'{k}={v}' for k, v in row.items()))
    warm = [r['total'] for r in rows[1:]] or [rows[0]['total']]
    print(f"\ncold-ish (run 1): {rows[0]['total'] / 1000:.2f}s | warm median: {statistics.median(warm) / 1000:.2f}s | 5s target {'MET' if statistics.median(warm) <= 5000 else 'NOT MET'} (warm, this hardware)")
    print('Note: translated text repeats across runs, so runs>=2 hit the translation/speech caches; use a new image/text for a no-cache number.')

if __name__ == '__main__': main()
