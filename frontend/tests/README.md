`reader_browser_test.cjs.txt` is the headless-Chromium behavioural test used during development
(rename to `.cjs`). It mocks the API and uses a generated WAV; it needs `playwright`, an entry file that
mounts `<ReaderTab/>`, and the generated `tone.b64` / `words.json`. Kept for reference, not wired into `npm test`.
