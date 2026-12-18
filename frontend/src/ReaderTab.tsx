import { useEffect, useMemo, useRef, useState } from 'react';
import { ScanText, Languages, AudioLines, Play, Pause, Check, AlertCircle, Info, RefreshCw, Zap, Clock3 } from 'lucide-react';
import { BlockMath } from 'react-katex';

/* ---------- API types (match backend/api.py) ---------- */
type OcrLine = { line: number; text: string; confidence: number | null };
type ExtractRes = { text: string; lines: OcrLine[]; model: string; device: string; timings_ms: { segmentation: number; recognition: number; first_pass?: number; retry?: number; model_wait?: number }; strip_count?: number; retry_count?: number; variants_compared?: boolean; cached: boolean; cold_start?: boolean; elapsed_ms: number };
type TranslateRes = { text: string; provider: string; cached: boolean; elapsed_ms: number };
type Word = { text: string; start: number; end: number; exact: boolean };
type Segment = { text: string; start: number; end: number };
type SpeechRes = { audio: string; words: Word[]; segments: Segment[]; duration: number; engine: string; mode: 'word' | 'partial' | 'sentence' | 'none'; voice: string; notice: string; timings_ms: { synthesis: number; alignment: number }; cached: boolean; elapsed_ms: number };
type Status = 'idle' | 'running' | 'done' | 'error';
type StageKey = 'ocr' | 'translate' | 'speech';

const LANGS: [string, string][] = [['ta', 'Tamil'], ['hi', 'Hindi'], ['kn', 'Kannada'], ['te', 'Telugu'], ['ml', 'Malayalam'], ['en', 'English'], ['fr', 'French'], ['es', 'Spanish'], ['de', 'German'], ['ar', 'Arabic'], ['bn', 'Bengali'], ['ja', 'Japanese']];
const INDIC_FONTS = "'Noto Sans Tamil','Noto Sans Devanagari','Noto Sans Kannada','Noto Sans Telugu','Noto Sans Malayalam','Noto Sans Bengali','Nirmala UI','DM Sans',sans-serif";

async function post<T>(path: string, body: unknown): Promise<T> {
  const r = await fetch('/api/' + path, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
  let d: any = null;
  try { d = await r.json(); } catch { /* non-JSON error body */ }
  if (!r.ok) throw new Error(typeof d?.detail === 'string' ? d.detail : d?.detail ? JSON.stringify(d.detail) : `Request failed (${r.status})`);
  return d as T;
}

/* ---------- state kept per document while switching tabs ---------- */
type Saved = {
  ocr: string; lines: OcrLine[]; meta: ExtractRes | null; lang: string;
  tr: (TranslateRes & { forText: string; forLang: string }) | null;
  audio: (SpeechRes & { forText: string; forLang: string }) | null; speakKind: 'translated' | 'original';
  status: Record<StageKey, Status>; ms: Partial<Record<StageKey, number>>; edited: boolean;
};
const SAVED: Record<string, Saved> = {};

/* ---------- animated math loader: only mounted while a stage is truly running ---------- */
function MathLoader({ stage }: { stage: StageKey }) {
  const [tick, setTick] = useState(0);
  useEffect(() => { const id = window.setInterval(() => setTick(t => t + 1), 140); return () => window.clearInterval(id); }, []);
  const pseudo = (i: number) => Math.abs(Math.sin((i + 1) * 12.9898 + tick * 0.7) * 43758.5453) % 1;
  if (stage === 'ocr') {
    return (
      <div className="rt-loader" aria-label="Normalising pixel matrix">
        <div className="rt-matrix">{Array.from({ length: 16 }, (_, i) => { const v = Math.round(pseudo(i) * 255); return <span key={i} style={{ background: `rgb(${255 - v},${255 - v},${255 - Math.round(v * 0.4)})`, color: v > 128 ? '#fff' : '#243b73' }}>{((v / 255 - 0.5) / 0.5).toFixed(1)}</span>; })}</div>
        <small>x ← (x/255 − 0.5)/0.5 · 384×384×3 tensor</small>
      </div>
    );
  }
  if (stage === 'translate') {
    return (
      <div className="rt-loader" aria-label="Decoding translation tokens">
        <div className="rt-tokens">{Array.from({ length: 6 }, (_, i) => { const p = 0.35 + pseudo(i) * 0.65; return <span key={i} style={{ opacity: 0.35 + p * 0.65 }}><i style={{ height: `${p * 100}%` }} />{`P=${p.toFixed(2)}`}</span>; })}</div>
        <small>argmax P(tᵢ | t₍&lt;ᵢ₎, source) · autoregressive decoding</small>
      </div>
    );
  }
  return (
    <div className="rt-loader" aria-label="Generating waveform">
      <div className="rt-wave">{Array.from({ length: 28 }, (_, i) => <i key={i} style={{ height: `${12 + Math.abs(Math.sin(i * 0.55 + tick * 0.5)) * 78}%` }} />)}</div>
      <small>s[n] = x(n / f_s) · synthesising audio + word boundaries</small>
    </div>
  );
}

function fmt(t: number) { if (!isFinite(t)) return '0:00'; const m = Math.floor(t / 60), s = Math.floor(t % 60); return `${m}:${s.toString().padStart(2, '0')}`; }
const sec = (ms?: number) => (ms === undefined ? '–' : `${(ms / 1000).toFixed(2)}s`);

export default function ReaderTab({ doc, pre, onTiming }: { doc: { id: string; name: string; preview: string }; pre: { final: string } | null; onTiming: (k: string, v: number) => void }) {
  const init = SAVED[doc.id];
  const [ocr, setOcr] = useState(init?.ocr ?? '');
  const [lines, setLines] = useState<OcrLine[]>(init?.lines ?? []);
  const [meta, setMeta] = useState<ExtractRes | null>(init?.meta ?? null);
  const [lang, setLang] = useState(init?.lang ?? 'ta');
  const [tr, setTr] = useState(init?.tr ?? null);
  const [audio, setAudio] = useState(init?.audio ?? null);
  const [speakKind, setSpeakKind] = useState<'translated' | 'original'>(init?.speakKind ?? 'translated');
  const [status, setStatus] = useState<Record<StageKey, Status>>(init?.status ?? { ocr: 'idle', translate: 'idle', speech: 'idle' });
  const [ms, setMs] = useState<Partial<Record<StageKey, number>>>(init?.ms ?? {});
  const [edited, setEdited] = useState(init?.edited ?? false);
  const [errors, setErrors] = useState<Partial<Record<StageKey, string>>>({});
  const [now, setNow] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [rate, setRate] = useState(1);
  const [showLines, setShowLines] = useState(false);
  const audioEl = useRef<HTMLAudioElement>(null);
  const strip = useRef<HTMLDivElement>(null);
  const running = (Object.keys(status) as StageKey[]).find(k => status[k] === 'running') ?? null;

  useEffect(() => { SAVED[doc.id] = { ocr, lines, meta, lang, tr, audio, speakKind, status: { ocr: status.ocr === 'running' ? 'idle' : status.ocr, translate: status.translate === 'running' ? 'idle' : status.translate, speech: status.speech === 'running' ? 'idle' : status.speech }, ms, edited }; });

  /* staleness: a result is only shown while it still matches what it was made from */
  const trValid = !!tr && tr.forText === ocr && tr.forLang === lang;
  const trStale = !!tr && !trValid;
  const speakText = speakKind === 'translated' ? (trValid ? tr!.text : '') : ocr;
  const speakLang = speakKind === 'translated' ? lang : 'en';
  const audioValid = !!audio && audio.forText === speakText && audio.forLang === speakLang && !!speakText;
  const audioStale = !!audio && !audioValid;

  const setStage = (k: StageKey, s: Status, t?: number, err?: string) => {
    setStatus(p => ({ ...p, [k]: s }));
    if (t !== undefined) { setMs(p => ({ ...p, [k]: t })); }
    setErrors(p => ({ ...p, [k]: err }));
  };

  /* ---------- actions (each returns success so the pipeline can stop on failure) ---------- */
  const doExtract = async (force = false, quality = false): Promise<string | null> => {
    setStage('ocr', 'running');
    try {
      const r = await post<ExtractRes>('extract', { id: doc.id, force, compare_variants: quality });
      setOcr(r.text); setLines(r.lines); setMeta(r); setEdited(false);
      setStage('ocr', 'done', r.elapsed_ms);
      if (!r.cached) onTiming('ocr', r.elapsed_ms);
      return r.text;
    } catch (e) { setStage('ocr', 'error', undefined, e instanceof Error ? e.message : String(e)); return null; }
  };

  const doTranslate = async (text = ocr, target = lang, quality = false): Promise<TranslateRes | null> => {
    if (!text.trim()) { setStage('translate', 'error', undefined, 'There is no text to translate yet. Extract or type some text first.'); return null; }
    setStage('translate', 'running');
    try {
      const r = await post<TranslateRes>('translate', { text, target, source: 'en', quality });
      setTr({ ...r, forText: text, forLang: target });
      setStage('translate', 'done', r.elapsed_ms);
      if (!r.cached) onTiming('translation', r.elapsed_ms);
      return r;
    } catch (e) { setTr(null); setStage('translate', 'error', undefined, e instanceof Error ? e.message : String(e)); return null; }
  };

  const doSpeak = async (text = speakText, language = speakLang): Promise<boolean> => {
    if (!text.trim()) { setStage('speech', 'error', undefined, speakKind === 'translated' ? 'Translate the text first, or switch narration to the original text.' : 'There is no text to narrate.'); return false; }
    setStage('speech', 'running');
    try {
      const r = await post<SpeechRes>('speech', { text, lang: language });
      setAudio({ ...r, forText: text, forLang: language }); setNow(0); setPlaying(false);
      setStage('speech', 'done', r.elapsed_ms);
      if (!r.cached) onTiming('speech', r.elapsed_ms);
      return true;
    } catch (e) { setAudio(null); setStage('speech', 'error', undefined, e instanceof Error ? e.message : String(e)); return false; }
  };

  const runAll = async () => {
    const t0 = performance.now();
    const text = ocr.trim() ? ocr : await doExtract();
    if (!text) return;
    const t = await doTranslate(text, lang);
    if (!t) return;
    setSpeakKind('translated');
    if (await doSpeak(t.text, lang)) onTiming('pipeline', Math.round(performance.now() - t0));
  };

  const onEdit = (v: string) => { setOcr(v); setEdited(true); audioEl.current?.pause(); };
  const onLang = (v: string) => { setLang(v); if (tr && ocr.trim() && !running) void doTranslate(ocr, v); };

  /* ---------- player: playback clock via requestAnimationFrame for tight word sync ---------- */
  useEffect(() => {
    if (!playing) return;
    let raf = 0;
    const loop = () => { if (audioEl.current) setNow(audioEl.current.currentTime); raf = requestAnimationFrame(loop); };
    raf = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(raf);
  }, [playing]);
  useEffect(() => { if (audioEl.current) audioEl.current.playbackRate = rate; }, [rate, audio]);

  const items: { text: string; start: number; end: number; exact?: boolean }[] = useMemo(() => !audioValid || !audio ? [] : audio.mode === 'sentence' ? audio.segments : audio.mode === 'none' ? [] : audio.words, [audio, audioValid]);
  const active = useMemo(() => { let a = -1; for (let i = 0; i < items.length; i++) { if (items[i].start <= now + 0.005) a = i; else break; } return a; }, [items, now]);
  useEffect(() => { if (playing && active >= 0) strip.current?.querySelector(`[data-i="${active}"]`)?.scrollIntoView({ block: 'nearest', behavior: 'smooth' }); }, [active, playing]);

  const seek = (t: number) => { const el = audioEl.current; if (!el) return; el.currentTime = Math.max(0, t); setNow(el.currentTime); };
  const toggle = () => { const el = audioEl.current; if (!el) return; if (el.paused) void el.play(); else el.pause(); };
  const clickItem = (i: number) => { seek(items[i].start + 0.001); const el = audioEl.current; if (el && el.paused) void el.play(); };

  const busy = running !== null;
  const stepCls = (k: StageKey) => `rt-step st-${status[k]}`;
  const modeLabel = audio && audioValid ? ({ word: 'Word-level sync (engine timestamps)', partial: 'Partly interpolated word sync', sentence: 'Sentence-level sync only', none: 'No sync available (fallback engine)' })[audio.mode] : '';

  return (
    <div className="rt-wrap">
      {/* ---- pipeline bar: real stage states ---- */}
      <section className="panel rt-pipeline">
        <div className="rt-steps">
          {([['ocr', ScanText, 'Extract'], ['translate', Languages, 'Translate'], ['speech', AudioLines, 'Narrate']] as const).map(([k, Icon, label], i) => (
            <div key={k} className={stepCls(k)}>
              <span className="rt-stepicon">{status[k] === 'running' ? <span className="rt-spin" /> : status[k] === 'done' ? <Check size={15} /> : status[k] === 'error' ? <AlertCircle size={15} /> : <Icon size={15} />}</span>
              <div><strong>{i + 1}. {label}</strong><small>{status[k] === 'running' ? 'Running…' : status[k] === 'done' ? `${sec(ms[k])}${k === 'ocr' && meta?.cached ? ' · cached' : k === 'ocr' && meta?.cold_start ? ' · cold start' : k === 'translate' && tr?.cached ? ' · cached' : k === 'speech' && audio?.cached ? ' · cached' : ''}` : status[k] === 'error' ? 'Failed' : 'Waiting'}</small></div>
            </div>
          ))}
        </div>
        <div className="rt-loaderslot">{running ? <MathLoader stage={running} /> : <div className="rt-idle"><Clock3 size={15} /> Real stage timings appear here after each step.</div>}</div>
        <button className="primary rt-runall" disabled={busy} onClick={() => void runAll()}><Zap size={15} /> {busy ? 'Working…' : 'Run full pipeline'}</button>
      </section>

      <div className="readergrid">
        {/* ---------------- LEFT: image, extraction, editable text ---------------- */}
        <section className="panel">
          <div className="rt-title"><span className="rt-kicker">SOURCE</span><h2>Handwriting extraction</h2></div>
          <img className="rt-img" src={pre?.final || doc.preview} alt="Uploaded handwritten document" />
          <div className="rt-actions">
            <button className="primary" disabled={busy} onClick={() => void doExtract(false)}><ScanText size={15} /> {meta ? 'Extract (fast / cached)' : 'Extract text'}</button>
            <button className="rt-link" disabled={busy} onClick={() => void doExtract(false, true)}>Retry for accuracy (slower)</button>
            {meta && <span className="rt-chip" title={`${meta.model} on ${meta.device}`}>{meta.model.split('/').pop()} · {meta.device}</span>}
          </div>
          {errors.ocr && <div className="error" role="alert"><AlertCircle size={16} />{errors.ocr}</div>}
          <div className="fieldhead"><strong>Recognized text <span className="rt-edit">{edited ? '· edited by you' : '· editable'}</span></strong>
            {lines.length > 0 && <button className="rt-link" onClick={() => setShowLines(s => !s)}>{showLines ? 'Hide' : 'Show'} per-line confidence</button>}</div>
          <textarea className="rt-text" rows={5} value={ocr} placeholder="Extracted text appears here. Fix any mistakes before translating." onChange={e => onEdit(e.target.value)} />
          {showLines && <ul className="rt-lines">{lines.map(l => <li key={l.line}><b>L{l.line}</b><span>{l.text || '—'}</span><em title="Model's own length-normalised sequence probability (not measured accuracy)">{l.confidence === null ? '' : `${Math.round(l.confidence * 100)}%`}</em></li>)}</ul>}
          {meta && <div className="metrics"><span>Segmentation {sec(meta.timings_ms.segmentation)}</span><span>Recognition {sec(meta.timings_ms.recognition)}</span><span>Model wait {sec(meta.timings_ms.model_wait)}</span><span>First pass {sec(meta.timings_ms.first_pass)}</span><span>Retry {sec(meta.timings_ms.retry)}</span><span>{meta.strip_count ?? "–"} strips · {meta.retry_count ?? "–"} retries</span>{meta.cached && <span>Breakdown from original run</span>}</div>}
          <details className="mathdetails"><summary><Info size={14} /> The mathematics of extraction</summary>
            <BlockMath math={'I_n(x,y)=\\operatorname{clip}\\!\\Big(255\\,\\frac{I(x,y)}{B(x,y)}\\Big)'} />
            <p className="subtext">Flat-field correction: dividing by an estimate <em>B</em> of the paper brightness (a morphological closing, then Gaussian blur) removes shadows, so the paper becomes uniform white.</p>
            <BlockMath math={"y'_i=y_i-\\big(s\\,\\hat x_i+c\\,\\hat x_i^{2}\\big)"} />
            <p className="subtext">Words are located as ink blobs. A tilt <em>s</em> and curvature <em>c</em> are fitted so that corrected heights y′ form flat bands; each band is one text line, and its word crops are stitched into a straight strip.</p>
            <BlockMath math={'X\\in\\mathbb{R}^{384\\times384\\times3},\\quad \\tilde X=\\frac{X/255-0.5}{0.5}'} />
            <BlockMath math={'\\hat Y=\\arg\\max_{Y}\\prod_{t=1}^{T}P(y_t\\mid y_{<t},\\tilde X)\\qquad \\text{conf}=\\exp\\!\\Big(\\tfrac1T\\sum_t\\log P(y_t\\mid y_{<t},\\tilde X)\\Big)'} />
            <p className="subtext">TrOCR reads the strip as an image tensor and writes characters one token at a time. Fast mode uses greedy decoding and retries uncertain strips. Accuracy mode compares normalized and raw strips with four-beam decoding. The percentage shown is the model’s own average token probability, a confidence, not a measured accuracy.</p>
          </details>
        </section>

        {/* ---------------- RIGHT: translation + narration ---------------- */}
        <section className="panel">
          <div className="rt-title"><span className="rt-kicker">OUTPUT</span><h2>Translation & narration</h2></div>
          <div className="rt-actions">
            <select aria-label="Target language" value={lang} onChange={e => onLang(e.target.value)} disabled={busy}>{LANGS.map(([c, n]) => <option key={c} value={c}>{n}</option>)}</select>
            <button className="primary" disabled={busy || !ocr.trim()} onClick={() => void doTranslate()}><Languages size={15} /> Translate</button>
            <button className="rt-link" disabled={busy || !ocr.trim()} onClick={() => void doTranslate(ocr, lang, true)}>Retry translation (slower)</button>
            {trValid && <span className="rt-chip" title={tr!.provider}>{tr!.cached ? 'cached · ' : ''}{tr!.provider.length > 34 ? tr!.provider.slice(0, 34) + '…' : tr!.provider}</span>}
          </div>
          {errors.translate && <div className="error" role="alert"><AlertCircle size={16} /><span>{errors.translate}</span><button className="rt-link" onClick={() => void doTranslate()}>Retry</button></div>}
          {trStale && !errors.translate && <div className="rt-stale"><RefreshCw size={14} /> {tr!.forText !== ocr ? 'The source text changed, so the old translation was discarded.' : 'Language changed.'} <button className="rt-link" onClick={() => void doTranslate()}>Translate again</button></div>}
          <div className="fieldhead"><strong>Translated text</strong></div>
          <div className="rt-translated" lang={lang} style={{ fontFamily: INDIC_FONTS }}>{trValid ? tr!.text : <span className="rt-placeholder">{status.translate === 'running' ? 'Translating…' : 'The translation will appear here after you click Translate.'}</span>}</div>

          <div className="narration">
            <div className="rt-narrhead"><strong><AudioLines size={15} /> Narration</strong>
              <div className="rt-seg" role="tablist" aria-label="Narration source">
                <button role="tab" aria-selected={speakKind === 'translated'} className={speakKind === 'translated' ? 'on' : ''} onClick={() => setSpeakKind('translated')}>Translated</button>
                <button role="tab" aria-selected={speakKind === 'original'} className={speakKind === 'original' ? 'on' : ''} onClick={() => setSpeakKind('original')}>Original (English)</button>
              </div></div>
            <button className="secondary rt-gen" disabled={busy || !speakText} onClick={() => void doSpeak()}><AudioLines size={15} /> {audioValid ? 'Regenerate audio' : 'Generate audio'}</button>
            {errors.speech && <div className="error" role="alert"><AlertCircle size={16} /><span>{errors.speech}</span></div>}
            {audioStale && !errors.speech && <div className="rt-stale"><RefreshCw size={14} /> The text or language changed, so the previous audio was discarded. Generate it again.</div>}
            {audio && audioValid && (
              <div className="rt-player">
                <audio ref={audioEl} src={audio.audio} preload="auto" onPlay={() => setPlaying(true)} onPause={() => setPlaying(false)} onEnded={() => { setPlaying(false); setNow(0); }} onTimeUpdate={e => { if (!playing) setNow(e.currentTarget.currentTime); }} />
                <div className="rt-controls">
                  <button className="playbutton" onClick={toggle} aria-label={playing ? 'Pause' : 'Play'}>{playing ? <Pause size={17} /> : <Play size={17} />}</button>
                  <span className="rt-time">{fmt(now)}</span>
                  <input type="range" min={0} max={audio.duration || 1} step={0.01} value={Math.min(now, audio.duration || 1)} onChange={e => seek(Number(e.target.value))} aria-label="Seek" />
                  <span className="rt-time">{fmt(audio.duration)}</span>
                  <select aria-label="Speed" value={rate} onChange={e => setRate(Number(e.target.value))}><option value={0.75}>0.75×</option><option value={1}>1×</option><option value={1.25}>1.25×</option><option value={1.5}>1.5×</option></select>
                </div>
                <div className={`rt-sync ${audio.mode}`}><Info size={13} /> <b>{modeLabel}</b> · {audio.notice} <small>({audio.engine}, {audio.voice})</small></div>
                <div className="rt-subs" ref={strip} lang={speakLang} style={{ fontFamily: INDIC_FONTS }}>
                  {items.length > 0
                    ? items.map((w, i) => <button key={i} data-i={i} className={`word${i === active ? ' activeword' : ''}${w.exact === false ? ' rt-est' : ''}`} onClick={() => clickItem(i)} title={`${w.start.toFixed(2)}s${w.exact === false ? ' (interpolated)' : ''}`}>{w.text}</button>)
                    : <p className="rt-plain">{speakText}</p>}
                </div>
                <div className="metrics"><span>Synthesis {sec(audio.timings_ms.synthesis)}</span><span>Alignment {sec(audio.timings_ms.alignment)}</span>{audio.cached && <span>cached</span>}</div>
              </div>
            )}
          </div>

          <details className="mathdetails"><summary><Info size={14} /> The mathematics of translation & speech</summary>
            <BlockMath math={'P(T\\mid S)=\\prod_{i=1}^{m}P(t_i\\mid t_{<i},S),\\qquad \\hat T=\\arg\\max_T P(T\\mid S)'} />
            <p className="subtext">The NLLB translation model is a sequence-to-sequence Transformer: it estimates the probability of each target word given the words already produced and the whole source sentence. Beam search (4 beams) searches for the most probable sentence.</p>
            <BlockMath math={'\\operatorname{Attention}(Q,K,V)=\\operatorname{softmax}\\!\\Big(\\tfrac{QK^{\\top}}{\\sqrt d}\\Big)V'} />
            <BlockMath math={'n=\\lfloor f_s\\,t\\rfloor,\\qquad t_i=\\frac{\\text{offset}_i}{10^{7}}\\ \\text{s}'} />
            <p className="subtext">Audio is a sequence of samples; sample <em>n</em> plays at time <em>t</em> for sampling rate f<sub>s</sub>. The speech engine reports, for each word, an offset in 100-nanosecond units, so dividing by 10⁷ gives seconds. Timings are reported by the engine for the audio it generated; they are not computed by splitting the total duration evenly.</p>
            <BlockMath math={'i^{*}(t)=\\max\\{\\,i : t_i\\le t\\,\\},\\qquad \\text{click on word } i \\Rightarrow \\text{currentTime}\\leftarrow t_i'} />
            <p className="subtext">The highlighted word is the last one whose start time has passed; clicking a word jumps the audio clock to its start time.</p>
          </details>
        </section>
      </div>
    </div>
  );
}
