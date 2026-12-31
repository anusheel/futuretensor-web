# futuretensor-web

Browser + **WebGPU** implementation of [LightSeek Foundation's FutureTensor](https://lightseek.org/blog/lightseek-futuretensor.html) architecture, integrated into [`use-gpu`](https://github.com/anusheel/next-use-gpu) with a Recall-styled live on-device **Whisper** transcription studio.

- **Live interactive GPU demo:** https://futuretensor-web.vercel.app
- **Install in any web app:** `npm install use-gpu`
- **Zero server GPU cost:** Websites serve `Whisper-tiny.en` once; users load weights straight into their own browser WebGPU VRAM and transcribe audio 100% locally (`0` bytes audio egress).

## Verified Measurements (Apple M5 Pro, Chrome WebGPU)

| Workload | Standard Safetensors (OPFS -> Slices -> VRAM) | FutureTensor x `use-gpu` (64 MB GPU Slabs) | Speedup / Notes |
| :--- | :--- | :--- | :--- |
| **`openai/whisper-tiny.en`** (`151.0 MB`, `167` tensors, `20x` restarts = `3.02 GB`) | `2.15 s` (`107.6 ms/load`, `1.40 GB/s`, `3,340` buffer allocs) | **`411.0 ms`** (`20.5 ms/load`, **`7.35 GB/s`**, `3` GPU slabs) | **`5.2x` faster**, bit-exact WGSL VRAM checksum (`0x9b0c3400`) |
| **`HuggingFaceTB/SmolLM2-135M-Instruct`** (`269.0 MB`, `272` tensors, `20x` restarts = `5.38 GB`) | `7.69 s` (`384.6 ms/load`, `0.70 GB/s`, `5,440` buffer allocs) | **`677.8 ms`** (`33.9 ms/load`, **`7.94 GB/s`**, `5` GPU slabs) | **`11.4x` faster**, bit-exact WGSL VRAM checksum (`0xc69cf369`) |
| **Live Whisper-tiny.en WebGPU Transcription** (`7 s` speech clip, warm WebGPU) | Cloud STT API (`$$$`, audio leaves device) | **`438 ms` (`16.1x` realtime)** on browser WebGPU | **`$0.00` server GPU**, **`0` bytes** audio egress |

## How It Maps FutureTensor (GB300 C++23) to WebGPU + `use-gpu`

| FutureTensor Mechanism | Browser + WebGPU Implementation |
| :--- | :--- |
| **`safe_open` + byte-range planner** | Fetches only the `<64 KB` `.safetensors` JSON header first (`Range: bytes=0-65535`), resolves the CDN redirect once, sorts tensors by offset, and coalesces adjacent tensors into aligned `4 MB` ranges. |
| **Parallel `io_uring` / RDMA** | Dispatches `12` concurrent `HTTP/2 Range` streams directly from Hugging Face CDN with bounded in-flight backpressure (`32 MB` cap). |
| **Pipelined staging into VRAM** | Streams each finished chunk straight into pre-allocated `64 MB` resident `GPUBuffer` slabs (`3` GPU buffers instead of `167` for Whisper, `0` per-tensor copies). |
| **Mooncake Store warm reload (RSI loop)** | Keeps coalesced slabs warm in host memory + OPFS so restarts blast into fresh WebGPU VRAM buffers without re-parsing or re-slicing. |
| **Bit-exact VRAM proof** | Executes a WebGPU WGSL compute shader over every loaded weight byte in VRAM to verify exact checksum parity. |

## Usage (`use-gpu`)

```ts
import { safeOpen } from "use-gpu";

const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
const device = await adapter.requestDevice({
  requiredLimits: {
    maxBufferSize: Math.min(adapter.limits.maxBufferSize, 512 * 1024 * 1024),
    maxStorageBufferBindingSize: Math.min(adapter.limits.maxStorageBufferBindingSize, 128 * 1024 * 1024),
  },
});

const handle = await safeOpen(
  "https://huggingface.co/openai/whisper-tiny.en/resolve/main/model.safetensors",
  device,
  { concurrency: 12, chunkBytes: 4 * 1024 * 1024 }
);

console.log(handle.stats); // { slabs: 3, tensors: 167, throughputGBs: ... }
```

## Credits

- Architecture inspired by [LightSeek Foundation's FutureTensor](https://lightseek.org/blog/lightseek-futuretensor.html) (`@lightseekorg`).
- Studio UI/UX styled after [Recall](https://github.com/anusheel/record).
- On-device WebGPU speech inference powered by Transformers.js + ONNX Runtime WebGPU (`onnx-community/whisper-tiny.en`).

## License

MIT
