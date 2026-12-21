/* agogoTTS on-device inference worker.
   Keeps the existing ONNX Runtime + G2P + VITS architecture. */
let ortRuntime = null, g2p = null, vits = null, cfg;
let initializationPromise = null;
let initStage = 'worker.script.loaded';
const post = (message, transfer) => self.postMessage(message, transfer || []);
const describeError = error => ({ name: error?.name || 'Error', message: error?.message || String(error), stack: error?.stack || '', code: error?.code || 'INFERENCE_FAILED' });

self.addEventListener('error', event => {
  try {
    post({
      type: 'runtime.crash',
      stage: initStage,
      message: event.error?.message || String(event.error || event.message || 'Worker global error without message'),
      filename: event.filename || '',
      line: event.lineno || 0,
      column: event.colno || 0,
      stack: event.error?.stack || ''
    });
  } catch (_) {}
});

self.addEventListener('unhandledrejection', event => {
  try {
    const reason = event.reason;
    post({
      type: 'runtime.unhandledrejection',
      stage: initStage,
      message: reason?.message || String(reason || 'Unhandled worker promise rejection'),
      stack: reason?.stack || ''
    });
  } catch (_) {}
});

self.addEventListener('messageerror', event => {
  try { post({ type: 'runtime.messageerror', stage: initStage, message: 'Worker received an unreadable message.' }); } catch (_) {}
});

// First executable handshake: confirms the worker script parsed and began running.
post({ type: 'worker.boot', stage: initStage, scriptURL: self.location?.href || '', userAgent: self.navigator?.userAgent || '' });
const ORT_VERSION = '1.31.1';
const ORT_PROXY_BASE = 'https://agogo-proxy.ugartworks-comp.workers.dev/runtime/';
const ORT_SCRIPT = 'ort.webgpu.min.js';
const MODEL_SIZES = { 'acoustic_g2p.onnx': 808335, 'vits_chichewa_int8.onnx': 38063398, 'vits_chichewa.onnx': 114024674 };
const MODEL_DB = 'agogo-model-store-v1';
const MODEL_STORE = 'records';
const MAX_VITS_TOKENS = 160; // Conservative per-inference limit for lower-memory phones.
const WORD_CACHE_LIMIT = 512;
const wordPhonemeCache = new Map();
let vitsRunCount = 0;
let vitsProvider = 'uninitialized';
let webgpuAdapter = null;
const char2id = Object.fromEntries('abcdefghijklmnoprstuvwyz'.split('').map((ch, i) => [ch, i + 1]));

async function modelBuffer(name) {
  const expectedBytes = MODEL_SIZES[name];
  const cache = await caches.open('agogo-models');
  const key = 'https://models.local/' + name;
  const hit = await cache.match(key);
  if (hit && hit.headers.get('X-Agogo-Complete') === '1') {
    const buffer = await hit.arrayBuffer();
    if (buffer.byteLength === expectedBytes) return buffer;
    await cache.delete(key);
  }

  const db = await new Promise((resolve, reject) => {
    const request = indexedDB.open(MODEL_DB, 1);
    request.onsuccess = () => { request.result.onversionchange = () => request.result.close(); resolve(request.result); };
    request.onerror = () => reject(request.error || new Error('Could not open persistent model storage.'));
  });
  try {
    // Read only this model's key range. getAll() without a range loaded every
    // downloaded quality tier into memory, even when only one was needed.
    const records = await new Promise((resolve, reject) => {
      const tx = db.transaction(MODEL_STORE, 'readonly');
      const range = IDBKeyRange.bound(`${name}|`, `${name}|\uffff`);
      const request = tx.objectStore(MODEL_STORE).getAll(range);
      request.onsuccess = () => resolve(request.result || []);
      request.onerror = () => reject(request.error || new Error('Could not read stored model chunks.'));
      tx.onerror = () => reject(tx.error || new Error('Model storage read failed.'));
    });
    const meta = records.find(item => item.id === `${name}|meta`);
    if (!meta || !meta.complete || meta.totalBytes !== expectedBytes || !meta.chunkBytes || meta.chunkCount !== Math.ceil(expectedBytes / meta.chunkBytes)) {
      throw Object.assign(new Error('Model is not fully downloaded: ' + name + '. Reconnect and resume the download.'), { code: 'MODEL_MISSING' });
    }
    const chunks = records.filter(item => item.id.startsWith(`${name}|chunk|`)).sort((a, b) => a.index - b.index);
    if (chunks.length !== meta.chunkCount) throw Object.assign(new Error('The stored model is missing one or more chunks.'), { code: 'MODEL_CHUNK_INVALID' });
    const parts = []; let total = 0;
    for (let i = 0; i < meta.chunkCount; i++) {
      const item = chunks[i];
      const expected = Math.min(meta.chunkBytes, meta.totalBytes - i * meta.chunkBytes);
      if (!item || item.index !== i || item.start !== i * meta.chunkBytes || item.end !== item.start + expected - 1 || !item.verified || !item.blob || item.blob.size !== expected) {
        throw Object.assign(new Error(`Model chunk ${i + 1} is missing or damaged. Re-download the model.`), { code: 'MODEL_CHUNK_INVALID' });
      }
      parts.push(item.blob); total += item.blob.size;
    }
    if (total !== meta.totalBytes) throw Object.assign(new Error(`Model size verification failed: ${total}/${meta.totalBytes} bytes.`), { code: 'MODEL_SIZE_MISMATCH' });
    return await new Blob(parts, { type: 'application/octet-stream' }).arrayBuffer();
  } finally { db.close(); }
}

function argmax(values) {
  let max = -Infinity, index = 0;
  for (let i = 0; i < values.length; i++) if (values[i] > max) { max = values[i]; index = i; }
  return index;
}

async function wordToPhonemes(rawWord) {
  const word = rawWord.toLowerCase().replace(/[^a-z]/g, '');
  if (!word) return '';
  if (cfg.g2pMode === 'hardcoded') {
    let result = '';
    for (const ch of word) { result += ch; if ('aeiou'.includes(ch)) result += '1'; }
    return result;
  }
  if (wordPhonemeCache.has(word)) return wordPhonemeCache.get(word);
  const input = new BigInt64Array(word.length);
  for (let i = 0; i < word.length; i++) input[i] = BigInt(char2id[word[i]] || 0);
  const result = await g2p.run({ input: new ortRuntime.Tensor('int64', input, [1, word.length]) });
  const probabilities = result[g2p.outputNames[0]]?.data;
  if (!probabilities || probabilities.length < word.length * 5) {
    throw Object.assign(new Error(`G2P output shape is invalid for word length ${word.length}.`), { code: 'G2P_OUTPUT_SHAPE_INVALID' });
  }
  let toned = '';
  for (let i = 0; i < word.length; i++) {
    toned += word[i];
    const row = probabilities.subarray(i * 5, i * 5 + 5);
    if ([2, 3, 4].includes(argmax(row))) toned += '1';
  }
  if (wordPhonemeCache.size >= WORD_CACHE_LIMIT) wordPhonemeCache.delete(wordPhonemeCache.keys().next().value);
  wordPhonemeCache.set(word, toned);
  return toned;
}

function idsFromPhonemeWords(words) {
  const text = words.join(' ');
  const map = cfg.phonemeMap;
  const ids = [map['^']];
  for (const character of text) if (map[character] !== undefined) ids.push(map[character]);
  ids.push(map['$']);
  return { ids, label: text };
}

function splitClauses(text) {
  return (text.match(/[^.!?;:,]+[.!?;:,]?/g) || [text]).map(value => value.trim()).filter(Boolean);
}

function pauseAfterClause(clause) {
  const mark = clause.slice(-1);
  if (mark === ',' ) return 180;
  if (mark === ';' || mark === ':') return 260;
  if (mark === '.' || mark === '!' || mark === '?') return 400;
  return 120;
}

async function* prepareSegmentsProgressive(text) {
  const clauses = splitClauses(text);
  const totalWords = clauses.reduce((sum, clause) => sum + ((clause.match(/[a-z]+/gi) || []).length), 0);
  let completedWords = 0;
  const g2pStarted = performance.now();
  let currentWords = [];
  let currentTokenCount = 2;

  const flush = (pauseMs) => {
    if (!currentWords.length) return null;
    const built = { ...idsFromPhonemeWords(currentWords), pauseMs };
    currentWords = [];
    currentTokenCount = 2;
    return built;
  };

  post({ type: 'status', text: 'Predicting pronunciation…' });
  post({ type: 'progress', phase: 'pronunciation', completed: 0, total: totalWords });

  for (let clauseIndex = 0; clauseIndex < clauses.length; clauseIndex++) {
    const clause = clauses[clauseIndex];
    const words = clause.match(/[a-z]+/gi) || [];
    for (const word of words) {
      const phonemes = await wordToPhonemes(word);
      let addedTokens = phonemes.length + (currentWords.length ? 1 : 0);
      if (currentWords.length && currentTokenCount + addedTokens > MAX_VITS_TOKENS) {
        const ready = flush(120);
        if (ready) yield ready;
        addedTokens = phonemes.length;
      }
      currentWords.push(phonemes);
      currentTokenCount += addedTokens;
      completedWords++;
      post({ type: 'progress', phase: 'pronunciation', completed: completedWords, total: totalWords });
    }

    if (currentWords.length) {
      const hasFollowingClause = clauseIndex < clauses.length - 1;
      const ready = flush(hasFollowingClause ? pauseAfterClause(clause) : 0);
      if (ready) yield ready;
    }
  }

  post({ type: 'metric', name: 'g2p_ms', value: Math.round(performance.now() - g2pStarted), tokens: completedWords, progressive: true });
}

async function prepareSegments(text) {
  const clauses = splitClauses(text);
  const totalWords = clauses.reduce((sum, clause) => sum + ((clause.match(/[a-z]+/gi) || []).length), 0);
  let completedWords = 0;
  const g2pStarted = performance.now();
  const segments = [];
  let currentWords = [];
  let currentTokenCount = 2; // BOS + EOS
  const flush = pauseMs => {
    if (!currentWords.length) return;
    const built = idsFromPhonemeWords(currentWords);
    segments.push({ ...built, pauseMs });
    currentWords = [];
    currentTokenCount = 2;
  };

  post({ type: 'status', text: 'Predicting pronunciation…' });
  post({ type: 'progress', phase: 'pronunciation', completed: 0, total: totalWords });
  for (const clause of clauses) {
    const words = clause.match(/[a-z]+/gi) || [];
    for (const word of words) {
      // Deliberately bounded/sequential: concurrent per-word ONNX calls caused
      // avoidable temporary tensors and memory contention on low-end devices.
      const phonemes = await wordToPhonemes(word);
      let addedTokens = phonemes.length + (currentWords.length ? 1 : 0);
      if (currentWords.length && currentTokenCount + addedTokens > MAX_VITS_TOKENS) { flush(120); addedTokens = phonemes.length; }
      currentWords.push(phonemes);
      currentTokenCount += addedTokens;
      completedWords++;
      post({ type: 'progress', phase: 'pronunciation', completed: completedWords, total: totalWords });
    }
    flush(pauseAfterClause(clause));
  }
  if (currentWords.length) flush(0);
  if (segments.length) segments[segments.length - 1].pauseMs = 0;
  post({ type: 'metric', name: 'g2p_ms', value: Math.round(performance.now() - g2pStarted), tokens: completedWords });
  return segments;
}

function makeWavHeader(sampleCount, rate) {
  const dataBytes = sampleCount * 2;
  if (!Number.isSafeInteger(dataBytes) || dataBytes > 0xFFFFFFFF - 36) throw new Error('Generated audio is too long for a standard WAV file. Split the text into smaller recordings.');
  const buffer = new ArrayBuffer(44);
  const view = new DataView(buffer);
  const write = (offset, value) => { for (let i = 0; i < value.length; i++) view.setUint8(offset + i, value.charCodeAt(i)); };
  write(0, 'RIFF'); view.setUint32(4, 36 + dataBytes, true); write(8, 'WAVE'); write(12, 'fmt ');
  view.setUint32(16, 16, true); view.setUint16(20, 1, true); view.setUint16(22, 1, true);
  view.setUint32(24, rate, true); view.setUint32(28, rate * 2, true); view.setUint16(32, 2, true); view.setUint16(34, 16, true);
  write(36, 'data'); view.setUint32(40, dataBytes, true);
  return buffer;
}

function floatToPcm16(samples) {
  const pcm = new Int16Array(samples.length);
  for (let i = 0; i < samples.length; i++) {
    const sample = Math.max(-1, Math.min(1, samples[i]));
    pcm[i] = sample < 0 ? sample * 0x8000 : sample * 0x7fff;
  }
  // A short 5 ms edge fade prevents clicks where independently synthesized
  // chunks meet, without changing the overall speech or pause timing.
  const fade = Math.min(110, Math.floor(pcm.length / 2));
  for (let i = 0; i < fade; i++) {
    const gain = (i + 1) / fade;
    pcm[i] = Math.round(pcm[i] * gain);
    const tail = pcm.length - 1 - i;
    pcm[tail] = Math.round(pcm[tail] * gain);
  }
  return pcm;
}

async function synthesize(text, speed, stream = false, requestId = null) {
  const segments = stream ? null : await prepareSegments(text);
  if (segments && !segments.length) throw new Error('There is no pronounceable Chichewa text in the input.');

  const iterator = stream
    ? prepareSegmentsProgressive(text)
    : (async function* () { for (const segment of segments) yield segment; })();
  const wavParts = [];
  let sampleCount = 0;
  let completedSegments = 0;
  post({ type: 'status', text: stream ? 'Producing and playing audio…' : 'Synthesizing voice…' });
  post({ type: 'progress', phase: 'synthesis', completed: 0, total: segments ? segments.length : 0 });

  let next = await iterator.next();
  while (!next.done) {
    const segment = next.value;
    // In streaming mode, prepare the next clauseon CPU while VITS computes
    // the current clause on the GPU. The next() rejection is captured so it
    // cannot become an unhandled promise if inference fails first.
    const ahead = stream
      ? iterator.next().then(value => ({ value }), error => ({ error }))
      : null;

    const n = segment.ids.length;
    if (n > 2) {
      const feeds = {
        input: new ortRuntime.Tensor('int64', BigInt64Array.from(segment.ids, value => BigInt(value)), [1, n]),
        input_lengths: new ortRuntime.Tensor('int64', BigInt64Array.from([BigInt(n)]), [1]),
        scales: new ortRuntime.Tensor('float32', Float32Array.from([0.6, 1.15 / (speed || 1), 0.8]), [3])
      };
      const started = performance.now();
      const output = await vits.run(feeds);
      const samples = output[vits.outputNames[0]]?.data;
      if (!samples || !samples.length) throw Object.assign(new Error(`VITS returned empty audio for segment ${completedSegments + 1}.`), { code: 'VITS_EMPTY_OUTPUT' });
      const elapsedMs = Math.round(performance.now() - started);
      const audioSeconds = samples.length / (cfg.sampleRate || 22050);
      vitsRunCount++;
      post({ type: 'metric', name: 'vits_inference', value: elapsedMs, tokens: n, inputIds: n, outputSamples: samples.length, audioSeconds: Number(audioSeconds.toFixed(2)), realTimeFactor: Number((elapsedMs / 1000 / Math.max(audioSeconds, 0.001)).toFixed(2)), run: vitsRunCount, segment: completedSegments + 1, segments: segments?.length || 'progressive', provider: vitsProvider });
      const pcm = floatToPcm16(samples);
      wavParts.push(pcm);
      sampleCount += pcm.length;

      let silence = null;
      if (segment.pauseMs > 0) {
        silence = new Int16Array(Math.round((cfg.sampleRate || 22050) * segment.pauseMs / 1000));
        wavParts.push(silence);
        sampleCount += silence.length;
      }

      if (stream && requestId !== null) {
        const chunk = silence?.length ? (() => { const merged = new Int16Array(pcm.length + silence.length); merged.set(pcm); merged.set(silence, pcm.length); return merged; })() : pcm;
        const transferable = chunk.slice();
        post({ type: 'audio_chunk', id: requestId, index: completedSegments, sampleRate: cfg.sampleRate || 22050, pcm: transferable.buffer }, [transferable.buffer]);
      }
    }

    completedSegments++;
    post({ type: 'progress', phase: 'synthesis', completed: completedSegments, total: segments ? segments.length : 0 });

    if (stream) {
      const result = await ahead;
      if (result.error) throw result.error;
      next = result.value;
    } else {
      next = await iterator.next();
    }
  }

  if (!sampleCount) throw new Error('There is no pronounceable Chichewa text in the input.');
  post({ type: 'status', text: 'Preparing audio…' });
  const wav = new Blob([makeWavHeader(sampleCount, cfg.sampleRate || 22050), ...wavParts], { type: 'audio/wav' });
  return { wav };
}

async function installRuntimeAssetCache() {
  if (self.__agogoRuntimeAssetCacheInstalled || typeof caches === 'undefined') return;
  self.__agogoRuntimeAssetCacheInstalled = true;
  const networkFetch = self.fetch.bind(self);
  self.fetch = async (input, init) => {
    let request;
    try { request = input instanceof Request ? (init ? new Request(input, init) : input) : new Request(input, init); }
    catch (_) { return networkFetch(input, init); }
    if (request.method !== 'GET' || !request.url.startsWith(ORT_PROXY_BASE)) return networkFetch(input, init);
    const cache = await caches.open('agogo-ort-runtime');
    const cached = await cache.match(request);
    try {
      const response = await networkFetch(request);
      if (response.ok) {
        try { await cache.put(request, response.clone()); } catch (_) {}
        return response;
      }
      return cached || response;
    } catch (error) {
      if (cached) return cached;
      throw error;
    }
  };
}

async function initialize() {
  initStage = 'init.config';
  cfg = self.__agogoConfig;
  post({ type: 'status', text: 'Preparing the voice engine…' });
  initStage = 'init.runtime-cache';
  await installRuntimeAssetCache();
  try {
    if (typeof ort !== 'undefined' && ort && ort.InferenceSession) ortRuntime = ort;
    else if (self.ort && self.ort.InferenceSession) ortRuntime = self.ort;
    else {
      initStage = 'init.runtime-import';
      // Fetch the runtime through the proxy, then import the verified script
      // from a Blob URL. This avoids cross-origin importScripts() failures in
      // Blob-backed workers while keeping WASM/JSEP assets on their explicit
      // HTTPS proxy URLs configured below.
      const runtimeResponse = await fetch(ORT_PROXY_BASE + ORT_SCRIPT, { cache: 'force-cache' });
      if (!runtimeResponse.ok) throw new Error(`Runtime proxy returned HTTP ${runtimeResponse.status}`);
      const runtimeType = runtimeResponse.headers.get('content-type') || '';
      if (runtimeType.includes('text/html')) throw new Error('Runtime proxy returned HTML instead of JavaScript.');
      const runtimeSource = await runtimeResponse.text();
      if (!runtimeSource || runtimeSource.length < 20000 || !runtimeSource.includes('ONNX Runtime Web')) {
        throw new Error(`Runtime script response is invalid or truncated (${runtimeSource.length} characters).`);
      }
      const runtimeBlobUrl = URL.createObjectURL(new Blob([runtimeSource], { type: 'text/javascript' }));
      try { importScripts(runtimeBlobUrl); } finally { URL.revokeObjectURL(runtimeBlobUrl); }
      ortRuntime = (typeof ort !== 'undefined' && ort) ? ort : self.ort;
    }
  } catch (error) {
    if (typeof ort !== 'undefined' && ort && ort.InferenceSession) ortRuntime = ort;
    else if (self.ort && self.ort.InferenceSession) ortRuntime = self.ort;
    if (!ortRuntime) throw Object.assign(new Error('Could not load the pinned WebGPU-enabled ONNX Runtime from the agogoTTS proxy. ' + (error?.message || String(error))), { code: 'ORT_SCRIPT_LOAD_FAILED' });
  }
  initStage = 'init.runtime-validate';
  if (!ortRuntime || !ortRuntime.InferenceSession) throw Object.assign(new Error('ONNX Runtime script loaded but did not expose InferenceSession.'), { code: 'ORT_SCRIPT_INVALID' });

  post({ type: 'status', text: 'Preparing audio processing…' });
  // Keep the worker dedicated: ONNX Runtime's internal wasm.proxy worker is
  // incompatible with WebGPU because GPU buffers cannot be transferred.
  // The app's own dedicated worker is the supported WebGPU pattern.
  initStage = 'init.wasm-config';
  const coreCount = Math.max(1, Number(self.navigator?.hardwareConcurrency) || 2);
  const canUseWasmThreads = !!self.crossOriginIsolated && typeof SharedArrayBuffer !== 'undefined';
  // numThreads includes the dedicated worker's calling thread; reserve one
  // reported logical core for page/UI work when shared-memory threading works.
  ortRuntime.env.wasm.numThreads = canUseWasmThreads
    ? Math.max(1, Math.min(4, coreCount - 1))
    : 1;
  ortRuntime.env.wasm.proxy = false;
  ortRuntime.env.wasm.wasmPaths = {
    mjs: ORT_PROXY_BASE + 'ort-wasm-simd-threaded.jsep.mjs',
    wasm: ORT_PROXY_BASE + 'ort-wasm-simd-threaded.jsep.wasm'
  };

  // Request the discrete/high-performance adapter before creating any session.
  // G2P stays on WASM (small model); VITS is WebGPU-first with WASM operator
  // fallback so models with unsupported GPU ops still run correctly.
  ortRuntime.env.webgpu.powerPreference = 'high-performance';
  initStage = 'init.webgpu-adapter';
  let adapterInfo = 'unavailable';
  try {
    if (self.navigator?.gpu?.requestAdapter) {
      webgpuAdapter = await self.navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
      if (webgpuAdapter) {
        ortRuntime.env.webgpu.adapter = webgpuAdapter;
        const info = webgpuAdapter.info || {};
        adapterInfo = [info.vendor, info.architecture, info.device].filter(Boolean).join(' · ') || 'GPU adapter available';
      }
    }
  } catch (error) {
    webgpuAdapter = null;
    post({ type: 'runtime.warning', message: `WebGPU adapter initialization failed; using WASM: ${error?.message || String(error)}` });
  }
  // Record which exact WASM binary ORT fetches and whether the browser/runtime
  // reports a threading fallback. Keep the original browser behavior intact.
  if (!self.__agogoFetchObserved && typeof self.fetch === 'function') {
    self.__agogoFetchObserved = true;
    const originalFetch = self.fetch.bind(self);
    self.fetch = async (input, init) => {
      const response = await originalFetch(input, init);
      const url = typeof input === 'string' ? input : (input?.url || '');
      if (/ort-wasm[^/]*\.wasm(?:$|\?)/i.test(url)) {
        post({ type: 'runtime.asset', file: url.split('/').pop(), status: response.status, contentType: response.headers.get('Content-Type') || 'unknown', contentLength: response.headers.get('Content-Length') || 'unknown' });
      }
      return response;
    };
  }
  if (!self.__agogoConsoleObserved) {
    self.__agogoConsoleObserved = true;
    const originalWarn = console.warn.bind(console);
    console.warn = (...args) => {
      const message = args.map(value => String(value)).join(' ');
      if (/multi-thread|crossOriginIsolated|threading is not supported/i.test(message)) post({ type: 'runtime.warning', message });
      originalWarn(...args);
    };
  }
  let sharedMemoryAvailable = false;
  try { new WebAssembly.Memory({ initial: 1, maximum: 1, shared: true }); sharedMemoryAvailable = true; } catch (_) {}
  initStage = 'init.environment-report';
  post({ type: 'environment', crossOriginIsolated: !!self.crossOriginIsolated, hardwareConcurrency: self.navigator?.hardwareConcurrency || 'unknown', deviceMemoryGB: self.navigator?.deviceMemory || 'unknown', userAgent: self.navigator?.userAgent || 'unknown', sharedArrayBuffer: typeof SharedArrayBuffer !== 'undefined', sharedWasmMemory: sharedMemoryAvailable, configuredWasmThreads: ortRuntime.env.wasm.numThreads, wasmSimdFlag: ortRuntime.env.wasm.simd ?? 'default', webgpuAvailable: !!webgpuAdapter, webgpuAdapter: adapterInfo, ortVersion: ortRuntime.env.versions?.web || ortRuntime.env.versions?.common || ORT_VERSION, model: cfg.models[1] });

  if (cfg.g2pMode !== 'hardcoded') {
    initStage = 'init.g2p-model-buffer';
    post({ type: 'status', text: 'Preparing pronunciation…' });
    const started = performance.now();
    const bufferStarted = performance.now();
    const bytes = await modelBuffer(cfg.models[0]);
    post({ type: 'metric', name: 'g2p_model_buffer', value: Math.round(performance.now() - bufferStarted), model: cfg.models[0], bytes: bytes.byteLength });
    const createStarted = performance.now();
    initStage = 'init.g2p-session';
    g2p = await ortRuntime.InferenceSession.create(bytes, { executionProviders: ['wasm'], graphOptimizationLevel: 'all', executionMode: 'sequential' });
    post({ type: 'metric', name: 'g2p_session_create', value: Math.round(performance.now() - createStarted), model: cfg.models[0] });
    post({ type: 'metric', name: 'g2p_total_init', value: Math.round(performance.now() - started), model: cfg.models[0] });
  }
  post({ type: 'status', text: 'Preparing the Chichewa voice…' });
  const vitsStarted = performance.now();
  const voiceName = cfg.models[1];
  const bufferStarted = performance.now();
  initStage = 'init.vits-model-buffer';
  const voiceBytes = await modelBuffer(voiceName);
  post({ type: 'metric', name: 'vits_model_buffer', value: Math.round(performance.now() - bufferStarted), model: voiceName, bytes: voiceBytes.byteLength });
  const createStarted = performance.now();
  if (webgpuAdapter) {
    initStage = 'init.vits-session-webgpu';
    try {
      vits = await ortRuntime.InferenceSession.create(voiceBytes, {
        executionProviders: ['webgpu', 'wasm'],
        graphOptimizationLevel: 'all',
        executionMode: 'sequential'
      });
      vitsProvider = 'webgpu + wasm fallback';
    } catch (gpuError) {
      post({ type: 'runtime.warning', message: `VITS WebGPU session failed; retrying with WASM: ${gpuError?.message || String(gpuError)}` });
      initStage = 'init.vits-session-wasm-fallback';
      vits = await ortRuntime.InferenceSession.create(voiceBytes, {
        executionProviders: ['wasm'],
        graphOptimizationLevel: 'all',
        executionMode: 'sequential'
      });
      vitsProvider = 'wasm fallback';
    }
  } else {
    initStage = 'init.vits-session-wasm';
    vits = await ortRuntime.InferenceSession.create(voiceBytes, {
      executionProviders: ['wasm'],
      graphOptimizationLevel: 'all',
      executionMode: 'sequential'
    });
    vitsProvider = 'wasm (WebGPU unavailable)';
  }
  post({ type: 'metric', name: 'vits_session_create', value: Math.round(performance.now() - createStarted), model: voiceName, provider: vitsProvider });
  post({ type: 'metric', name: 'vits_total_init', value: Math.round(performance.now() - vitsStarted), model: voiceName });
  post({ type: 'engine', provider: vitsProvider, webgpuAvailable: !!webgpuAdapter, adapter: adapterInfo });
  initStage = 'init.ready';
  post({ type: 'ready' });
}

self.onmessage = async ({ data }) => {
  try {
    if (data.type === 'init') {
      self.__agogoConfig = data.config;
      if (!initializationPromise) initializationPromise = initialize().catch(error => { initializationPromise = null; throw error; });
      await initializationPromise;
    } else if (data.type === 'speak') {
      if (!vits) throw new Error('The voice model is not ready.');
      const result = await synthesize(data.text, data.speed, !!data.stream, data.id);
      post({ type: 'audio', id: data.id, wav: result.wav });
    }
  } catch (error) {
    const detail = describeError(error);
    post({ type: 'error', id: data.id, code: detail.code, message: detail.message, stack: detail.stack, name: detail.name, stage: initStage });
  }
};