# WriterNet — inference speed update

This update builds on WriterNet_Optimized.zip. It targets model inference, not
only OpenCV preprocessing. The trained WriterNet checkpoint and original
preprocessing/curvature, style analysis, offline translation, speech/subtitle
and playback controls remain in place.

## Changes

- Fast OCR: one-beam greedy decoding, explicit decoder KV cache, CPU batches
  of four (GPU eight), similar-aspect strips grouped and original order restored.
  Empty/very low-confidence strips retry on the raw ink version with two beams.
  Greedy confidence excludes padding after EOS. Confidence is not accuracy.
- `Retry for accuracy (slower)` uses the same checkpoint, four beams, both raw
  and normalized strips. Results have a separate cache entry. This is a
  best-effort quality mode, not a guarantee of correct transcription.
- The translation default is greedy decoding; `Retry translation (slower)`
  retains four-beam decoding and has a separate cache entry. Translation remains
  local NLLB; the source text is no longer silently truncated at 256 tokens.
- Repeated extraction and identical uploads reuse document OCR results while
  the backend stays running; timings explicitly identify cached responses.
- OCR reports model wait, segmentation, first-pass decoding, retry time and
  strip/retry counts. The health endpoint reports CPU threads and CUDA support.
- CPU threads default to at most four and inter-op to one where possible.
  The startup worker no longer decodes a blank image just to warm OCR.
- Narration starts with the configured voice, querying the online voice catalog
  only if necessary. The same timestamp-based subtitles and fallback remain.

## Run on Windows

Use the same Python environment/dependencies as before. Stop both previous
servers, extract the new ZIP, start the backend and frontend from the new folder.
If you want to reuse the old virtual environment, run its Python executable by
absolute path while your working directory is the new backend folder. Avoid
moving a Windows virtual environment to a new path. Hugging Face model downloads
are normally shared through the user cache.

Backend (PowerShell, from the inner project folder):

    cd backend
    python -m uvicorn api:app --host 127.0.0.1 --port 8000

Frontend (separate PowerShell):

    cd frontend
    npm install
    npm run dev

Wait until model readiness is reported at http://127.0.0.1:8000/api/health before
measuring warm inference. First use may download/load the model(s).

## Benchmark your hardware

In the backend folder, with the API stopped to avoid competing for RAM/CPU:

    python scripts/benchmark_inference.py eval_data/sample_01.jpg --runs 2 --lang ta

For your problematic photo replace the path with the actual path. Optionally
provide --reference path/to/transcription.txt to measure CER/WER. The script
loads real weights and compares uncached fast and four-beam reference decoding
on the same optimized preprocessing pipeline. It is NOT a comparison with a
freshly executed copy of the original ZIP. First runs can still include kernel
warm-up. The optional translation comparison uses the same source text.

## Optional tuning (restart backend after changing)

Defaults retain the base TrOCR checkpoint and full precision. In PowerShell,
set these only if needed and evaluate on your own images:

    $env:WRITERNET_CPU_THREADS = '4'
    $env:TROCR_BATCH = '4'
    $env:TROCR_BEAMS = '1'
    $env:TROCR_RETRY_BEAMS = '2'
    $env:TRANSLATION_BEAMS = '1'

Optional CPU int8 (may reduce quality or even run slower on some CPUs; test):

    $env:TROCR_QUANTIZE = '1'
    $env:TRANSLATION_QUANTIZE = '1'

Optional smaller TrOCR checkpoint (new download, potentially lower accuracy):

    $env:TROCR_MODEL = 'microsoft/trocr-small-handwritten'

Remove optional variables to restore defaults, e.g.
`Remove-Item Env:TROCR_MODEL`. Use a compatible CUDA-enabled PyTorch build if
your PC has an NVIDIA GPU; the app already chooses CUDA when available.

## Validation and limitations

The backend regression suite passes (45 tests at the time of this note,
including tests with mocked decoding and speech and a real WriterNet checkpoint
embedding test). TrOCR and NLLB weights and the Transformers package are not
available in the editing environment, so real inference wall time and OCR
CER/WER have NOT been measured here. Fast mode can trade accuracy for speed;
quality mode is deliberately slower. Full live speech/translation and browser
checks are pending. No fixed seconds or accuracy improvement is guaranteed.
The cloud-hosting requirements have not been changed or validated. Speech still
uses an online service. TrOCR is primarily English handwriting recognition;
translation and narration support the languages listed in the existing UI.
