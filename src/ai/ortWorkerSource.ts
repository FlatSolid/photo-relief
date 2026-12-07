/**
 * Generates a self-contained Classic Blob Web Worker source string (NO `type: 'module'`, NO ESM `import()`)
 * that drives `onnxruntime-web` directly via `importScripts(...)` + explicit absolute URL `wasmPaths`.
 *
 * Key cross-browser & iOS Safari OOM invariants:
 *  - Classic Worker + `importScripts(ortScriptUrl)` avoids Safari/Firefox opaque-origin ESM Blob Worker failures.
 *  - Explicit absolute URL `ort.env.wasm.wasmPaths = { wasm, mjs }` prevents broken relative resolution under `blob:`.
 *  - `ort.env.wasm.numThreads = 1` & `ort.env.wasm.proxy = false` require ZERO COOP/COEP headers and prevent nested workers.
 *  - Strict single-model residency: releasing any previous session & disposing tensors before loading another model.
 *  - Zero-copy Transferable ArrayBuffers for depth & tile outputs.
 */
export function buildClassicOrtWorkerSource(): string {
  return `
'use strict';

var ortLoadedUrl = null;
var activeSession = null;
var activeModelKey = null;

function releaseActiveSession() {
  if (!activeSession) return Promise.resolve();
  var sess = activeSession;
  activeSession = null;
  activeModelKey = null;
  if (typeof sess.release === 'function') {
    return Promise.resolve(sess.release()).catch(function () {});
  }
  return Promise.resolve();
}

function ensureOrtLoaded(cfg) {
  if (typeof self.ort !== 'undefined' && ortLoadedUrl === cfg.ortScriptUrl) {
    return;
  }
  importScripts(cfg.ortScriptUrl);
  if (typeof self.ort === 'undefined') {
    throw new Error('onnxruntime-web global "ort" failed to initialize from ' + cfg.ortScriptUrl);
  }
  ortLoadedUrl = cfg.ortScriptUrl;
  self.ort.env.wasm.numThreads = 1;
  self.ort.env.wasm.proxy = false;
  self.ort.env.wasm.simd = true;
  if (cfg.wasmPaths) {
    self.ort.env.wasm.wasmPaths = cfg.wasmPaths;
  }
}

function preprocessDepthNchw(rgba, srcW, srcH, targetSide) {
  // DPTImageProcessor spec: keep aspect ratio, ensure multiple of 14, ImageNet mean/std
  var scale = targetSide / Math.max(srcW, srcH);
  var dstW = Math.max(14, Math.round((srcW * scale) / 14) * 14);
  var dstH = Math.max(14, Math.round((srcH * scale) / 14) * 14);
  var plane = dstW * dstH;
  var out = new Float32Array(3 * plane);
  var meanR = 0.485, meanG = 0.456, meanB = 0.406;
  var invStdR = 1 / 0.229, invStdG = 1 / 0.224, invStdB = 1 / 0.225;
  var sxStep = srcW > 1 && dstW > 1 ? (srcW - 1) / (dstW - 1) : 0;
  var syStep = srcH > 1 && dstH > 1 ? (srcH - 1) / (dstH - 1) : 0;

  for (var y = 0; y < dstH; y++) {
    var sy = y * syStep;
    var y0 = Math.floor(sy);
    var y1 = Math.min(srcH - 1, y0 + 1);
    var fy = sy - y0;
    for (var x = 0; x < dstW; x++) {
      var sx = x * sxStep;
      var x0 = Math.floor(sx);
      var x1 = Math.min(srcW - 1, x0 + 1);
      var fx = sx - x0;

      var i00 = (y0 * srcW + x0) * 4;
      var i10 = (y0 * srcW + x1) * 4;
      var i01 = (y1 * srcW + x0) * 4;
      var i11 = (y1 * srcW + x1) * 4;

      var w00 = (1 - fx) * (1 - fy);
      var w10 = fx * (1 - fy);
      var w01 = (1 - fx) * fy;
      var w11 = fx * fy;

      var r = (rgba[i00] * w00 + rgba[i10] * w10 + rgba[i01] * w01 + rgba[i11] * w11) / 255;
      var g = (rgba[i00 + 1] * w00 + rgba[i10 + 1] * w10 + rgba[i01 + 1] * w01 + rgba[i11 + 1] * w11) / 255;
      var b = (rgba[i00 + 2] * w00 + rgba[i10 + 2] * w10 + rgba[i01 + 2] * w01 + rgba[i11 + 2] * w11) / 255;

      var p = y * dstW + x;
      out[p] = (r - meanR) * invStdR;
      out[plane + p] = (g - meanG) * invStdG;
      out[2 * plane + p] = (b - meanB) * invStdB;
    }
  }
  return { nchw: out, dstW: dstW, dstH: dstH };
}

async function handleInitSession(msg) {
  ensureOrtLoaded(msg.ortConfig);
  var modelKey = msg.modelKey;
  if (activeSession && activeModelKey === modelKey) {
    self.postMessage({ id: msg.id, type: 'session-ready', modelKey: modelKey, reused: true });
    return;
  }
  // Strict single-model residency: ALWAYS release old session before allocating new weights
  await releaseActiveSession();
  var bytes = new Uint8Array(msg.modelBuffer);
  var sessionOpts = {
    executionProviders: msg.executionProviders || ['wasm'],
    graphOptimizationLevel: 'all',
  };
  activeSession = await self.ort.InferenceSession.create(bytes, sessionOpts);
  activeModelKey = modelKey;
  self.postMessage({ id: msg.id, type: 'session-ready', modelKey: modelKey, reused: false });
}

async function handleRunDepth(msg) {
  if (!activeSession) {
    throw new Error('No active ONNX session loaded in worker.');
  }
  var rgba = new Uint8Array(msg.rgbaBuffer);
  var prep = preprocessDepthNchw(rgba, msg.width, msg.height, msg.inputSizePx || 518);
  var inputName =
    activeSession.inputNames.indexOf('pixel_values') >= 0
      ? 'pixel_values'
      : activeSession.inputNames[0];
  var inputTensor = new self.ort.Tensor('float32', prep.nchw, [1, 3, prep.dstH, prep.dstW]);
  var outputs = null;
  try {
    var feeds = {};
    feeds[inputName] = inputTensor;
    outputs = await activeSession.run(feeds);
    var outName =
      activeSession.outputNames.indexOf('predicted_depth') >= 0
        ? 'predicted_depth'
        : activeSession.outputNames[0];
    var outTensor = outputs[outName];
    var rawData = outTensor.data;
    var dims = outTensor.dims || [1, prep.dstH, prep.dstW];
    var outH = dims.length >= 2 ? dims[dims.length - 2] : prep.dstH;
    var outW = dims.length >= 1 ? dims[dims.length - 1] : prep.dstW;
    var depthCopy = new Float32Array(rawData.length);
    depthCopy.set(rawData);
    self.postMessage(
      {
        id: msg.id,
        type: 'depth-result',
        depthBuffer: depthCopy.buffer,
        width: outW,
        height: outH,
      },
      [depthCopy.buffer]
    );
  } finally {
    if (typeof inputTensor.dispose === 'function') inputTensor.dispose();
    if (outputs) {
      for (var k in outputs) {
        if (outputs[k] && typeof outputs[k].dispose === 'function') {
          outputs[k].dispose();
        }
      }
    }
  }
}

async function handleRunUpscaleTile(msg) {
  if (!activeSession) {
    throw new Error('No active ONNX upscale session loaded in worker.');
  }
  var tileData = new Float32Array(msg.chwBuffer);
  var inputName =
    activeSession.inputNames.indexOf('input') >= 0 ? 'input' : activeSession.inputNames[0];
  var inputTensor = new self.ort.Tensor('float32', tileData, [1, 3, msg.tileHeight, msg.tileWidth]);
  var outputs = null;
  try {
    var feeds = {};
    feeds[inputName] = inputTensor;
    outputs = await activeSession.run(feeds);
    var outName =
      activeSession.outputNames.indexOf('output') >= 0 ? 'output' : activeSession.outputNames[0];
    var outTensor = outputs[outName];
    var copy = new Float32Array(outTensor.data.length);
    copy.set(outTensor.data);
    self.postMessage(
      {
        id: msg.id,
        type: 'upscale-tile-result',
        chwBuffer: copy.buffer,
      },
      [copy.buffer]
    );
  } finally {
    if (typeof inputTensor.dispose === 'function') inputTensor.dispose();
    if (outputs) {
      for (var k in outputs) {
        if (outputs[k] && typeof outputs[k].dispose === 'function') {
          outputs[k].dispose();
        }
      }
    }
  }
}

self.onmessage = function (ev) {
  var msg = ev.data || {};
  var p;
  if (msg.type === 'init-session') {
    p = handleInitSession(msg);
  } else if (msg.type === 'run-depth') {
    p = handleRunDepth(msg);
  } else if (msg.type === 'run-upscale-tile') {
    p = handleRunUpscaleTile(msg);
  } else if (msg.type === 'release') {
    p = releaseActiveSession().then(function () {
      self.postMessage({ id: msg.id, type: 'released' });
    });
  } else {
    p = Promise.reject(new Error('Unknown worker message type: ' + String(msg.type)));
  }

  p.catch(function (err) {
    self.postMessage({
      id: msg.id,
      type: 'error',
      message: err && err.message ? err.message : String(err),
    });
  });
};
`.trim();
}
