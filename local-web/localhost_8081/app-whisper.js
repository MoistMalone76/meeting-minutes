// Offline Whisper transcription for the Meeting Minutes Recorder PWA.
//
// browser-whisper is vendored as a single self-contained module
// (vendor/browser-whisper.js). It spawns its own blob workers and caches
// model weights in OPFS, so after one online preparation it runs offline.
//
// Audio is decoded to 16 kHz mono, trimmed and peak-normalised before
// inference. Quiet phone recordings otherwise make Whisper loop or invent text.

let libPromise = null;
let transcriber = null;
let transcriberModel = null;
let transcriberQuant = null;
let currentStream = null;
let cancelled = false;

// The vendored library fetches its ONNX runtime from a CDN on first use.
// Pull it through the page once so it is stored in the browser cache and is
// available when the phone is offline.
const ORT_VERSION = '1.31.0-dev.20260914-8d85527a0';
const ORT_FILES = [
  `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VERSION}/dist/ort-wasm-simd-threaded.asyncify.mjs`,
  `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VERSION}/dist/ort-wasm-simd-threaded.asyncify.wasm`
];
let runtimeWarmed = false;

async function warmRuntime() {
  if (runtimeWarmed) return;
  await Promise.all(ORT_FILES.map(async (url) => {
    try {
      const resp = await fetch(url, { mode: 'cors' });
      await resp.arrayBuffer();
    } catch (e) {
      // Offline before first preparation: the model download will report it.
    }
  }));
  runtimeWarmed = true;
}

function lib() {
  if (!libPromise) libPromise = import('./vendor/browser-whisper.js');
  return libPromise;
}

async function getTranscriber(model, quantization) {
  if (transcriber && transcriberModel === model && transcriberQuant === quantization) return transcriber;
  if (transcriber) {
    try { transcriber.dispose(); } catch (e) { /* ignore */ }
    transcriber = null;
  }
  const { BrowserWhisper } = await lib();
  transcriber = new BrowserWhisper({ model });
  transcriberModel = model;
  transcriberQuant = quantization;
  return transcriber;
}

// Whisper has no true "auto" mode here: without a language token it forces
// English. For Malaysian meetings the Malay token is the better default,
// because it still transcribes English words spoken inside Malay sentences.
function whisperLanguage(language) {
  return language && language !== 'auto' ? language : 'ms';
}

// q4 (the library's "hybrid" default) loses too much for Malay. q8 is a good
// default; fp16 is better but only when WebGPU is actually available.
function quantizationFor(quality) {
  if (quality === 'fast') return 'hybrid';
  if (quality === 'best') return navigator.gpu ? 'fp16' : 'q8';
  return 'q8';
}

function isDecodeError(err) {
  const name = err && err.name;
  return name === 'WebCodecsNotSupportedError' ||
         name === 'CodecNotSupportedError' ||
         name === 'DecoderError' ||
         name === 'NoAudioTrackError';
}

// Decode any audio the browser can play to 16 kHz mono.
async function decodeTo16k(blob) {
  const data = await blob.arrayBuffer();
  const AC = window.AudioContext || window.webkitAudioContext;
  let ac;
  try {
    ac = new AC({ sampleRate: 16000 });
  } catch (e) {
    ac = new AC();
  }
  try {
    const buffer = await ac.decodeAudioData(data);
    if (buffer.numberOfChannels === 1 && buffer.sampleRate === 16000) {
      return buffer.getChannelData(0);
    }
    const mono = new Float32Array(buffer.length);
    const ch = buffer.numberOfChannels;
    for (let c = 0; c < ch; c++) {
      const d = buffer.getChannelData(c);
      for (let i = 0; i < d.length; i++) mono[i] += d[i] / ch;
    }
    if (buffer.sampleRate === 16000) return mono;
    const off = new OfflineAudioContext(1, Math.max(1, Math.ceil(buffer.duration * 16000)), 16000);
    const src = off.createBufferSource();
    src.buffer = buffer;
    src.connect(off.destination);
    src.start();
    const rendered = await off.startRendering();
    return rendered.getChannelData(0);
  } finally {
    ac.close().catch(() => {});
  }
}

// Trim near-silence at the edges and bring the peak up to about -1 dBFS.
// Returns measurements so the UI can warn about a very quiet recording.
function prepareSamples(samples) {
  const threshold = 0.004;
  let start = 0;
  let end = samples.length;
  while (start < end && Math.abs(samples[start]) < threshold) start++;
  while (end > start && Math.abs(samples[end - 1]) < threshold) end--;
  const pad = 1600; // 0.1 s
  start = Math.max(0, start - pad);
  end = Math.min(samples.length, end + pad);
  if (end - start < 1600) { start = 0; end = samples.length; }

  const out = (start === 0 && end === samples.length) ? samples : samples.subarray(start, end);

  let peak = 0;
  for (let i = 0; i < out.length; i++) {
    const v = Math.abs(out[i]);
    if (v > peak) peak = v;
  }
  const gain = peak > 1e-5 ? 0.9 / peak : 1;
  if (gain > 1) {
    for (let i = 0; i < out.length; i++) out[i] *= gain;
  }
  return {
    samples: out,
    peak,
    peakDb: peak > 0 ? 20 * Math.log10(peak) : -120,
    gain,
    seconds: out.length / 16000
  };
}

export async function prepareModel(model, onProgress, language, quality) {
  await warmRuntime();
  const quantization = quantizationFor(quality);
  const bw = await getTranscriber(model, quantization);
  await bw.downloadModel({ model, quantization, onProgress });
  try {
    currentStream = bw.transcribePCM(new Float32Array(16000), {
      model,
      quantization,
      language: whisperLanguage(language),
      onProgress
    });
    await currentStream.collect();
  } catch (e) {
    // Warm-up is best effort; the model itself is already cached.
    console.warn('Whisper warm-up skipped:', e);
  } finally {
    currentStream = null;
  }
}

// Whisper can fall into a repetition loop on hard audio (quiet, accented,
// mixed-language). Each entry is a stricter generation setting; when the
// output degenerates we discard it and retry the file with the next one.
const REPEAT_ATTEMPTS = [
  { no_repeat_ngram_size: 3, repetition_penalty: 1.05 },
  { no_repeat_ngram_size: 5, repetition_penalty: 1.2 }
];

// Degenerate output: the same 3-word phrase over and over, or a tiny
// vocabulary stretched across a long stretch of text.
function looksDegenerate(text) {
  const words = text.toLowerCase().split(/\s+/).filter(Boolean);
  if (words.length < 12) return false;
  const counts = new Map();
  for (let i = 0; i + 2 < words.length; i++) {
    const k = words[i] + ' ' + words[i + 1] + ' ' + words[i + 2];
    counts.set(k, (counts.get(k) || 0) + 1);
  }
  let max = 0;
  for (const v of counts.values()) if (v > max) max = v;
  if (max >= 6) return true;
  return words.length > 40 && new Set(words).size / words.length < 0.15;
}

export async function transcribe(blob, { model, language, quality, onSegment, onProgress, onAudio, onReset }) {
  await warmRuntime();
  cancelled = false;
  const quantization = quantizationFor(quality);

  // Decode once; the retries reuse the same 16 kHz mono samples.
  let samples = null;
  try {
    samples = await decodeTo16k(blob);
  } catch (e) {
    samples = null;
  }
  let info = null;
  if (samples && samples.length > 1600) {
    info = prepareSamples(samples);
    if (onAudio) onAudio(info);
  }

  for (let attempt = 0; attempt < REPEAT_ATTEMPTS.length; attempt++) {
    cancelled = false;
    const bw = await getTranscriber(model, quantization);
    const tune = REPEAT_ATTEMPTS[attempt];
    let collected = '';
    let degenerate = false;
    const opts = {
      model,
      quantization,
      language: whisperLanguage(language),
      onProgress,
      ...tune,
      onSegment: (seg) => {
        const text = (seg && seg.text ? seg.text : '').trim();
        if (!text) return;
        collected += ' ' + text;
        if (looksDegenerate(text) || looksDegenerate(collected)) {
          degenerate = true;
          cancel();
          return;
        }
        if (onSegment) onSegment(seg);
      }
    };

    try {
      if (info) {
        currentStream = bw.transcribePCM(info.samples, opts);
        await currentStream.collect();
      } else {
        // Fallback: let the library decode the file itself.
        const file = new File([blob], 'recording.webm', {
          type: blob.type || 'audio/webm'
        });
        try {
          currentStream = bw.transcribe(file, opts);
          await currentStream.collect();
        } catch (e) {
          if (cancelled && !degenerate) return;
          if (!isDecodeError(e)) throw e;
          const pcm = await decodeTo16k(blob);
          currentStream = bw.transcribePCM(pcm, opts);
          await currentStream.collect();
        }
      }
    } catch (e) {
      if (cancelled && !degenerate) return; // user pressed cancel
      if (!degenerate) throw e;
    } finally {
      currentStream = null;
    }

    if (!degenerate) return;
    // cancel() terminated the worker and dropped the transcriber; give the
    // old worker a moment to release memory before the retry reloads it.
    await new Promise((resolve) => setTimeout(resolve, 1500));
    if (onReset) onReset();
  }
  throw new Error('Whisper kept repeating itself, so the transcript was discarded. Try "Best" accuracy or a shorter clip.');
}

export function cancel() {
  cancelled = true;
  if (currentStream) {
    try { currentStream.cancel(); } catch (e) { /* ignore */ }
    currentStream = null;
  }
  // cancel() terminates the underlying worker, so force a fresh one next time.
  if (transcriber) {
    try { transcriber.dispose(); } catch (e) { /* ignore */ }
    transcriber = null;
    transcriberModel = null;
    transcriberQuant = null;
  }
}

export function dispose() {
  if (transcriber) {
    try { transcriber.dispose(); } catch (e) { /* ignore */ }
    transcriber = null;
    transcriberModel = null;
    transcriberQuant = null;
  }
}
