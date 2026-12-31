// futuretensor-web (integrated into `use-gpu`):
// Parallel byte-range planned, coalesced 64 MB WebGPU .safetensors weight loader
// Inspired by LightSeek Foundation's FutureTensor (https://lightseek.org/blog/lightseek-futuretensor.html)

export const MODELS = [
  {
    id: "whisper-tiny-en",
    name: "Whisper-tiny.en",
    org: "openai",
    sizeLabel: "151 MB",
    dtype: "F32",
    params: "39M STT",
    tensors: 167,
    url: "https://huggingface.co/openai/whisper-tiny.en/resolve/main/model.safetensors",
  },
  {
    id: "cohere-transcribe-2-nano",
    name: "Cohere-2-Nano",
    org: "CohereLabs",
    sizeLabel: "912 MB",
    dtype: "BF16",
    params: "450M STT",
    tensors: 939,
    url: "https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano/resolve/main/model.safetensors",
  },
  {
    id: "smollm2-135m",
    name: "SmolLM2-135M",
    org: "HuggingFaceTB",
    sizeLabel: "269 MB",
    dtype: "BF16",
    params: "135M LLM",
    tensors: 272,
    url: "https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/resolve/main/model.safetensors",
  },
  {
    id: "minilm-l6",
    name: "MiniLM-L6-v2",
    org: "sentence-transformers",
    sizeLabel: "91 MB",
    dtype: "F32",
    params: "23M Embed",
    tensors: 104,
    url: "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/main/model.safetensors",
  },
];

export const SLAB_MAX_BYTES = 64 * 1024 * 1024; // 64 MB per resident GPUBuffer slab
const CACHE_NAME = "futuretensor-web-checkpoints-v2";

export function parseSafetensorsHeaderFromBytes(bytes) {
  if (bytes.byteLength < 8) throw new Error("Safetensors buffer too small (<8 bytes)");
  const dv = new DataView(bytes.buffer, bytes.byteOffset, 8);
  const headerLen = Number(dv.getBigUint64(0, true));
  const dataStart = 8 + headerLen;
  if (bytes.byteLength < dataStart) {
    return { headerLen, dataStart, incomplete: true, tensors: [] };
  }
  const jsonBytes = new Uint8Array(bytes.buffer, bytes.byteOffset + 8, headerLen);
  const raw = JSON.parse(new TextDecoder().decode(jsonBytes));
  const tensors = [];
  let maxEnd = 0;
  for (const [name, meta] of Object.entries(raw)) {
    if (name === "__metadata__") continue;
    const [start, end] = meta.data_offsets;
    if (end > maxEnd) maxEnd = end;
    tensors.push({ name, dtype: meta.dtype, shape: meta.shape, start, end, bytes: end - start });
  }
  tensors.sort((a, b) => a.start - b.start);
  return { headerLen, dataStart, dataByteLength: maxEnd, totalBytes: dataStart + maxEnd, incomplete: false, tensors };
}

export async function fetchSafetensorsHeader(url) {
  const probeSize = 65536;
  const resp = await fetch(url, { headers: { Range: `bytes=0-${probeSize - 1}` } });
  if (!resp.ok && resp.status !== 206) {
    throw new Error(`Header range fetch failed: HTTP ${resp.status}`);
  }
  const buf = new Uint8Array(await resp.arrayBuffer());
  let parsed = parseSafetensorsHeaderFromBytes(buf);
  let finalBuf = buf;
  if (parsed.incomplete) {
    const resp2 = await fetch(resp.url || url, { headers: { Range: `bytes=0-${parsed.dataStart - 1}` } });
    if (!resp2.ok && resp2.status !== 206) throw new Error(`Full header fetch failed: HTTP ${resp2.status}`);
    finalBuf = new Uint8Array(await resp2.arrayBuffer());
    parsed = parseSafetensorsHeaderFromBytes(finalBuf);
  }
  return {
    ...parsed,
    rawHeaderBytes: finalBuf.slice(0, parsed.dataStart),
    resolvedUrl: resp.url || url,
  };
}

export function planCoalescedRanges(dataByteLength, tensors, { chunkBytes = 4 * 1024 * 1024, slabBytes = SLAB_MAX_BYTES } = {}) {
  const ranges = [];
  let offset = 0;
  let tensorIdx = 0;
  while (offset < dataByteLength) {
    const slabIndex = Math.floor(offset / slabBytes);
    const slabEnd = Math.min(dataByteLength, (slabIndex + 1) * slabBytes);
    const end = Math.min(slabEnd, offset + chunkBytes);
    const alignedEnd = end < dataByteLength ? (end & ~3) : end;
    const len = alignedEnd - offset;

    const coveredTensors = [];
    while (tensorIdx < tensors.length && tensors[tensorIdx].end <= offset) tensorIdx++;
    for (let t = tensorIdx; t < tensors.length && tensors[t].start < alignedEnd; t++) {
      coveredTensors.push(t);
    }

    ranges.push({
      id: ranges.length,
      dataOffset: offset,
      byteLength: len,
      slabIndex,
      slabOffset: offset - slabIndex * slabBytes,
      coveredTensors,
    });
    offset = alignedEnd;
  }
  return ranges;
}

export async function initWebGpuDevice() {
  if (!navigator.gpu) throw new Error("WebGPU is not available in this browser.");
  const adapter =
    (await navigator.gpu.requestAdapter({ powerPreference: "high-performance" })) ||
    (await navigator.gpu.requestAdapter());
  if (!adapter) throw new Error("No WebGPU adapter found.");
  const maxBuf = Math.min(adapter.limits.maxBufferSize, 512 * 1024 * 1024);
  const maxStorage = Math.min(adapter.limits.maxStorageBufferBindingSize, 128 * 1024 * 1024);
  const device = await adapter.requestDevice({
    requiredLimits: { maxBufferSize: maxBuf, maxStorageBufferBindingSize: maxStorage },
  });
  const info = adapter.info || {};
  return {
    device,
    adapterInfo: [info.vendor, info.architecture, info.description].filter(Boolean).join(" · ") || "WebGPU GPU",
    maxBufferSize: maxBuf,
    maxStorageBufferBindingSize: maxStorage,
  };
}

const VERIFY_VRAM_WGSL = /* wgsl */ `
struct Params {
  byteLength: u32,
  baseByteOffset: u32,
  wordCount: u32,
  _p1: u32,
};

@group(0) @binding(0) var<storage, read> words: array<u32>;
@group(0) @binding(1) var<uniform> params: Params;
@group(0) @binding(2) var<storage, read_write> outXor: array<atomic<u32>>;

var<workgroup> shXor: array<u32, 256>;

@compute @workgroup_size(256)
fn verify_vram(
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(workgroup_id) wid: vec3<u32>,
) {
  let ltid = lid.x;
  let tid = wid.x * 256u + ltid;
  let base = tid * 4u;

  var x: u32 = 0u;
  for (var k: u32 = 0u; k < 4u; k = k + 1u) {
    let idx = base + k;
    if (idx < params.wordCount) {
      let w = words[idx];
      let lb = idx * 4u;
      for (var b: u32 = 0u; b < 4u; b = b + 1u) {
        let off = lb + b;
        if (off < params.byteLength) {
          let bv = (w >> (b * 8u)) & 255u;
          let gpos = params.baseByteOffset + off;
          x = x ^ ((bv * 2654435761u) ^ (gpos * 2246822519u) ^ (gpos >> 13u));
        }
      }
    }
  }

  shXor[ltid] = x;
  workgroupBarrier();

  var s: u32 = 128u;
  loop {
    if (s == 0u) { break; }
    if (ltid < s) { shXor[ltid] = shXor[ltid] ^ shXor[ltid + s]; }
    workgroupBarrier();
    s = s >> 1u;
  }

  if (ltid == 0u) {
    atomicXor(&outXor[0], shXor[0]);
  }
}
`;

let cachedVerifyPipe = null;
let cachedVerifyDevice = null;

function getVerifyPipeline(device) {
  if (cachedVerifyPipe && cachedVerifyDevice === device) return cachedVerifyPipe;
  const mod = device.createShaderModule({ code: VERIFY_VRAM_WGSL });
  cachedVerifyPipe = device.createComputePipeline({
    layout: "auto",
    compute: { module: mod, entryPoint: "verify_vram" },
  });
  cachedVerifyDevice = device;
  return cachedVerifyPipe;
}

export async function verifyGpuVram(device, gpuBuffers) {
  const t0 = performance.now();
  const pipe = getVerifyPipeline(device);

  const bOutXor = device.createBuffer({ size: 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
  const bReadXor = device.createBuffer({ size: 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(bOutXor, 0, new Uint32Array(1));

  const paramBufs = [];
  const enc = device.createCommandEncoder();
  const pass = enc.beginComputePass();
  pass.setPipeline(pipe);

  let totalWords = 0;
  for (const item of gpuBuffers) {
    const wordCount = Math.ceil(item.byteLength / 4);
    if (wordCount <= 0) continue;
    totalWords += wordCount;
    const bParams = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    paramBufs.push(bParams);
    device.queue.writeBuffer(bParams, 0, new Uint32Array([item.byteLength, item.dataOffset, wordCount, 0]));
    const bg = device.createBindGroup({
      layout: pipe.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: item.buffer } },
        { binding: 1, resource: { buffer: bParams } },
        { binding: 2, resource: { buffer: bOutXor } },
      ],
    });
    pass.setBindGroup(0, bg);
    pass.dispatchWorkgroups(Math.ceil(wordCount / 1024));
  }
  pass.end();
  enc.copyBufferToBuffer(bOutXor, 0, bReadXor, 0, 4);
  device.queue.submit([enc.finish()]);

  await bReadXor.mapAsync(GPUMapMode.READ);
  const checksum = new Uint32Array(bReadXor.getMappedRange())[0] >>> 0;
  bReadXor.unmap();

  for (const b of paramBufs) b.destroy();
  bOutXor.destroy(); bReadXor.destroy();

  return {
    checksumHex: "0x" + checksum.toString(16).padStart(8, "0"),
    verifiedBytes: totalWords * 4,
    gpuVerifyMs: performance.now() - t0,
  };
}

export async function prepareCheckpoint(url, device, { concurrency = 6, chunkBytes = 4 * 1024 * 1024, onProgress = null } = {}) {
  const t0 = performance.now();
  const cache = typeof caches !== "undefined" ? await caches.open(CACHE_NAME) : null;
  const opfsName = "ckpt-" + url.replace(/[^a-zA-Z0-9]/g, "_").slice(-48) + ".safetensors";

  const writeOpfsFile = async (blob) => {
    try {
      const root = await navigator.storage.getDirectory();
      const fh = await root.getFileHandle(opfsName, { create: true });
      const w = await fh.createWritable();
      await w.write(blob);
      await w.close();
      return fh;
    } catch {
      return null;
    }
  };

  if (cache) {
    const hit = await cache.match(url);
    if (hit) {
      onProgress?.({ phase: "Loading cached Hugging Face .safetensors checkpoint...", pct: 0.4 });
      const blob = await hit.blob();
      const rawBuf = await blob.arrayBuffer();
      const rawU8 = new Uint8Array(rawBuf);
      const header = parseSafetensorsHeaderFromBytes(rawU8);
      const dataU8 = rawU8.subarray(header.dataStart, header.dataStart + header.dataByteLength);
      const numSlabs = Math.ceil(header.dataByteLength / SLAB_MAX_BYTES);
      const hostSlabs = [];
      for (let s = 0; s < numSlabs; s++) {
        const off = s * SLAB_MAX_BYTES;
        const len = Math.min(SLAB_MAX_BYTES, header.dataByteLength - off);
        const slab = new Uint8Array(len);
        slab.set(dataU8.subarray(off, off + len));
        hostSlabs.push(slab);
      }
      const opfsHandle = await writeOpfsFile(blob);
      onProgress?.({ phase: "Checkpoint ready in OPFS Disk + Mooncake Slabs", pct: 1.0 });
      return { url, opfsName, header, hostSlabs, opfsHandle, fromCache: true, fetchMs: performance.now() - t0 };
    }
  }

  onProgress?.({ phase: "Fetching .safetensors JSON header (Range 0..64 KB)...", pct: 0.04 });
  const header = await fetchSafetensorsHeader(url);
  const directUrl = header.resolvedUrl || url;
  const ranges = planCoalescedRanges(header.dataByteLength, header.tensors, { chunkBytes });

  const numSlabs = Math.ceil(header.dataByteLength / SLAB_MAX_BYTES);
  const hostSlabs = [];
  for (let s = 0; s < numSlabs; s++) {
    const off = s * SLAB_MAX_BYTES;
    const len = Math.min(SLAB_MAX_BYTES, header.dataByteLength - off);
    hostSlabs.push(new Uint8Array(len));
  }

  let nextRange = 0;
  let bytesLoaded = 0;
  let lastPaint = 0;

  async function worker() {
    while (true) {
      const idx = nextRange++;
      if (idx >= ranges.length) return;
      const r = ranges[idx];
      const absStart = header.dataStart + r.dataOffset;
      const absEnd = absStart + r.byteLength - 1;
      let resp = null;
      for (let attempt = 0; attempt < 3; attempt++) {
        try {
          resp = await fetch(attempt === 0 ? directUrl : url, { headers: { Range: `bytes=${absStart}-${absEnd}` } });
          if (resp.ok || resp.status === 206) break;
        } catch {}
        await new Promise((res) => setTimeout(res, 150 * (attempt + 1)));
      }
      if (!resp || (!resp.ok && resp.status !== 206)) {
        throw new Error(`Range ${r.id} failed: HTTP ${resp ? resp.status : "network"}`);
      }
      const chunk = new Uint8Array(await resp.arrayBuffer());
      hostSlabs[r.slabIndex].set(chunk, r.slabOffset);
      bytesLoaded += chunk.byteLength;
      const now = performance.now();
      if (now - lastPaint > 60 || bytesLoaded >= header.dataByteLength) {
        lastPaint = now;
        onProgress?.({
          phase: `Streaming Hugging Face .safetensors (${(bytesLoaded / 1e6).toFixed(1)} / ${(header.dataByteLength / 1e6).toFixed(1)} MB)...`,
          pct: 0.06 + (bytesLoaded / header.dataByteLength) * 0.88,
        });
      }
    }
  }

  await Promise.all(Array.from({ length: Math.min(concurrency, ranges.length) }, () => worker()));

  const fullBlob = new Blob([header.rawHeaderBytes, ...hostSlabs], { type: "application/octet-stream" });
  if (cache) {
    onProgress?.({ phase: "Persisting checkpoint to OPFS local disk...", pct: 0.96 });
    await cache.put(url, new Response(fullBlob, { headers: { "Content-Type": "application/octet-stream" } }));
  }
  const opfsHandle = await writeOpfsFile(fullBlob);

  onProgress?.({ phase: "Checkpoint ready in OPFS Disk + Mooncake Slabs", pct: 1.0 });
  return { url, opfsName, header, hostSlabs, opfsHandle, fromCache: false, fetchMs: performance.now() - t0 };
}

export async function runStandardReloadOnce(checkpoint, device) {
  const t0 = performance.now();
  let fullBuf;
  if (checkpoint.opfsHandle) {
    const file = await checkpoint.opfsHandle.getFile();
    fullBuf = await file.arrayBuffer();
  } else {
    const cache = await caches.open(CACHE_NAME);
    const resp = await cache.match(checkpoint.url);
    if (!resp) throw new Error("Checkpoint missing from storage");
    fullBuf = await resp.arrayBuffer();
  }
  const header = parseSafetensorsHeaderFromBytes(new Uint8Array(fullBuf));
  const gpuBuffers = [];
  for (let i = 0; i < header.tensors.length; i++) {
    const t = header.tensors[i];
    const alignedSize = Math.max(4, (t.bytes + 3) & ~3);
    const slice = fullBuf.slice(header.dataStart + t.start, header.dataStart + t.end);
    const gBuf = device.createBuffer({ size: alignedSize, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    if (slice.byteLength === alignedSize) device.queue.writeBuffer(gBuf, 0, slice);
    else {
      const padded = new Uint8Array(alignedSize);
      padded.set(new Uint8Array(slice));
      device.queue.writeBuffer(gBuf, 0, padded);
    }
    gpuBuffers.push({ buffer: gBuf, byteLength: t.bytes, dataOffset: t.start });
  }
  await device.queue.onSubmittedWorkDone();
  const loadMs = performance.now() - t0;
  return {
    gpuBuffers,
    loadMs,
    bytes: header.dataByteLength,
    gbps: header.dataByteLength / 1e9 / (loadMs / 1000),
    gpuBufferCount: gpuBuffers.length,
    destroy() {
      for (const b of gpuBuffers) b.buffer.destroy();
    },
  };
}

export function createResidentGpuSlabs(checkpoint, device) {
  return checkpoint.hostSlabs.map((slab, idx) => ({
    buffer: device.createBuffer({
      size: Math.max(4, (slab.byteLength + 3) & ~3),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    }),
    byteLength: slab.byteLength,
    dataOffset: idx * SLAB_MAX_BYTES,
  }));
}

export async function safeOpen(checkpoint, device, { residentSlabs = null } = {}) {
  const t0 = performance.now();
  const ownsSlabs = !residentSlabs;
  const gpuBuffers = residentSlabs || createResidentGpuSlabs(checkpoint, device);

  for (let s = 0; s < checkpoint.hostSlabs.length; s++) {
    const hs = checkpoint.hostSlabs[s];
    const writeLen = hs.byteLength & ~3;
    if (writeLen > 0) {
      device.queue.writeBuffer(gpuBuffers[s].buffer, 0, hs.buffer, hs.byteOffset, writeLen);
    }
    if (hs.byteLength > writeLen) {
      const tail = new Uint8Array(4);
      tail.set(hs.subarray(writeLen));
      device.queue.writeBuffer(gpuBuffers[s].buffer, writeLen, tail);
    }
  }
  await device.queue.onSubmittedWorkDone();
  const loadMs = performance.now() - t0;
  return {
    gpuBuffers,
    loadMs,
    bytes: checkpoint.header.dataByteLength,
    gbps: checkpoint.header.dataByteLength / 1e9 / (loadMs / 1000),
    gpuBufferCount: gpuBuffers.length,
    destroy() {
      if (ownsSlabs) for (const b of gpuBuffers) b.buffer.destroy();
    },
  };
}
