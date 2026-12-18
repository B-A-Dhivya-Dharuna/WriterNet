# Preprocessing and OCR update

- Page-level normalization and ink masks reused across strips; line-level foreign-ink mask reused across chunks.
- Direct connected-component label lookup replaces repeated membership scans.
- Detection cached for the preview and reused by OCR; optional raw comparison shares the same segmentation.
- Preview stages capped at 1600 pixels on the long side, with faster lossless PNG compression and a two-entry per-document response cache. Downloaded preprocessing images are previews, not original-resolution exports. Original upload remains available for OCR and writer analysis.
- Empty pages handled safely. Empty or low-confidence OCR chunks retry raw appearance; nonempty alternatives selected by model confidence. This is a heuristic, not a measured accuracy improvement.
- Existing model checkpoint, translation, speech and writer analysis unchanged.

Validation: 40 backend tests passed, including three new regression tests. On the included sample resized to 4000 x 1153, median strip preparation over five runs was 0.170 s before and 0.067 s after, with identical detected word-box counts (7, 8, 4). This is not total OCR or browser latency. Actual TrOCR recognition accuracy, live translation/speech and browser behavior were not tested in this environment. First model downloads and CPU inference can still be slow.
