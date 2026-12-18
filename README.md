# WriterNet 2.1 — Handwriting Analysis & Accessible Document Reader

WriterNet is a full-stack research prototype that combines handwriting style analysis, curve-aware document preprocessing, handwritten text recognition, multilingual translation and interactive speech playback. It separates the visual style of handwriting from its textual content, allowing users to explore changes in writing style while reading or listening to the extracted text.

## Features

- Image and PDF input with a visual preprocessing gallery.
- Background normalization, ink segmentation, deskewing and quadratic handwriting-line straightening.
- Handwriting style embeddings, pairwise cosine similarity, distance heatmaps and agglomerative clustering.
- TrOCR-based handwritten text extraction with editable transcription and confidence indicators.
- Fast recognition by default and an optional accuracy-focused retry mode.
- Local multilingual translation after model download, with no translation API key required.
- Speech narration with timestamp-based clickable subtitles, seeking and adjustable playback speed.
- Cached preprocessing and recognition, model readiness indicators and stage-level timings.

## Architecture

```mermaid
flowchart TD
    A[Image or PDF] --> B[Document input]
    B --> C[Preprocessing and line segmentation]
    B --> D[Style-analysis line segmentation]
    C --> E[Curve-aware strips]
    E --> F[TrOCR recognition]
    F --> G[Editable transcription]
    G --> H[NLLB translation]
    G --> I[Speech synthesis]
    H --> I
    I --> J[Audio and clickable subtitles]
    D --> K[WriterNet ResNet-18 encoder]
    K --> L[128-D normalized embeddings]
    L --> M[Cosine distance and clustering]
```

The style-analysis branch intentionally retains its original segmentation and trained checkpoint; the recognition branch uses curve-aware segmentation. The application is a React/TypeScript frontend connected to a FastAPI backend.

## Performance optimization

The following timings were reported by the project owner before and after the fast-inference update. The updated extraction was labelled a cold start. Hardware, input and cache conditions were not independently controlled, so these are illustrative application timings, not a reproducible benchmark or a claim about recognition accuracy.

| Stage | Before | After | Reduction |
| --- | ---: | ---: | ---: |
| Extract | 155.74 s | 16.40 s | 89.5% |
| Translate | 25.32 s | 7.80 s | 69.2% |
| Narrate | 8.54 s | 3.13 s | 63.3% |
| **Total** | **189.60 s** | **27.33 s** | **85.6%** |

Overall observed speedup: **6.94×**. The update uses greedy decoding by default instead of four-beam decoding, selective OCR retries, decoder KV caching, grouped batches, controlled CPU threading and reuse of document results. The accuracy-focused mode retains four-beam decoding. See [inference notes](INFERENCE_SPEED_NOTES.md) for configuration and benchmark details.

## Technical stack

| Layer | Technologies |
| --- | --- |
| Frontend | React, TypeScript, Vite, KaTeX |
| Backend | Python, FastAPI, Uvicorn |
| Image processing | OpenCV, Pillow, NumPy, PyMuPDF |
| Style analysis | PyTorch, torchvision, ResNet-18, scikit-learn |
| Recognition | Hugging Face Transformers, TrOCR |
| Translation | NLLB-200 distilled 600M, SentencePiece |
| Narration | edge-tts, gTTS fallback, mutagen |
| Evaluation | pytest, CER, WER, clustering and verification metrics |

## Handwriting style model

The included `backend/models/writernet_v1_1.pth` checkpoint uses a ResNet-18 backbone with a 512 → 256 → 128 projection head and L2-normalized embeddings. Line images are aspect-preserving padded to 128 × 512 pixels. Style comparison uses cosine distance and average-linkage agglomerative clustering. The stored pair and cluster thresholds are 0.10667 and 0.15 respectively.

The bundled [selected test results](backend/results/selected_test_results.json) record 744 images from 66 writers, clustering F1 of 0.6573, ARI of 0.6495 and verification ROC-AUC of 0.9810. These are exploratory style-model results, not OCR accuracy or independent external validation; the original test writers had previously been inspected. See the [model card](backend/results/model_card.json).

## Getting started

Prerequisites: Python 3.11–3.13, Node.js with npm (Node 22 recommended), sufficient RAM and disk space for pretrained models. A compatible CUDA-enabled PyTorch installation is optional. Internet is needed for dependency installation, initial model downloads and speech synthesis.

From the repository root, open PowerShell:

```powershell
cd backend
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m uvicorn api:app --host 127.0.0.1 --port 8000
```

In a second terminal, from the repository root:

```powershell
cd frontend
npm install
npm run dev
```

Open http://127.0.0.1:5173. Model readiness is available at http://127.0.0.1:8000/api/health and API documentation at http://127.0.0.1:8000/docs. The first model load can take longer and requires several GB of downloads/cache storage. The WriterNet style checkpoint is already included; TrOCR and NLLB weights are downloaded separately.

### Usage

Upload a document, inspect the preprocessing output, and use style analysis to compare handwriting regions. In the reader, extract text, correct any transcription errors, select a supported target language and narrate the result. Use the quality retry option if recognition is poor. Click timed subtitles to seek within the audio and adjust the playback speed. Translation supports the languages exposed in the UI, not every language; speech alignment depends on the voice/service response.

## Repository structure

```text
WriterNet/
├── backend/
│   ├── api.py                 # FastAPI endpoints
│   ├── writernet/             # Style, preprocessing, OCR, translation, speech
│   ├── models/                # Trained WriterNet checkpoint
│   ├── results/               # Model card and exploratory evaluation
│   ├── eval_data/             # Sample image and reference text
│   ├── scripts/               # Evaluation and benchmarking
│   ├── tests/                 # Backend regression tests
│   └── requirements.txt
├── frontend/
│   ├── src/                   # React UI and document reader
│   ├── tests/
│   └── package.json
├── INFERENCE_SPEED_NOTES.md
├── OPTIMIZATION_NOTES.md
└── README.md
```

## Testing and benchmarking

From `backend/` with the virtual environment active:

```powershell
python -m pytest -q
python scripts/benchmark_inference.py eval_data/sample_01.jpg --runs 2 --lang ta
python scripts/eval_ocr.py --legacy --compare-variants
```

Stop the API before running the standalone inference benchmark to avoid competing for memory. Supply a verified reference transcription to evaluate CER/WER; a single sample is insufficient for general accuracy claims. The fast-inference release notes record 45 passing backend tests, including mocked inference paths. The README-only update does not rerun those tests. Full real-model accuracy, frontend integration and live speech validation remain separate tasks.

## Limitations and deployment

- TrOCR is primarily designed for English handwriting. Severe curvature, overlapping lines and unusual layouts may cause recognition errors. Quadratic line straightening is not full perspective or page-surface reconstruction.
- Model confidence is not measured transcription accuracy; fast decoding may sacrifice quality. Review the extracted text before translation or narration.
- The style model is exploratory, not forensic writer identification.
- Translation is local after downloading weights; narration uses online services. Word-level timestamps are used when available; partial or sentence-only alignment and fallback are labelled by the UI.
- Hosting all models requires substantially more memory than a typical 512 MB free web service. Cloud deployment, public upload security and concurrent-user isolation are not validated.

## Model attribution and licensing

- [Microsoft TrOCR](https://huggingface.co/microsoft/trocr-base-handwritten) — pretrained handwriting recognition.
- [Meta NLLB-200 distilled 600M](https://huggingface.co/facebook/nllb-200-distilled-600M) — CC-BY-NC-4.0, non-commercial model weights.
- [torchvision ResNet](https://pytorch.org/vision/stable/models/resnet.html) — style encoder architecture.
- [edge-tts](https://github.com/rany2/edge-tts) and [gTTS](https://github.com/pndurette/gTTS) — online speech synthesis clients; service availability may change.

Third-party components retain their own licenses. No blanket project license is asserted here. Review rights to the included checkpoint, sample image and any training data before making the repository public or redistributing assets.
