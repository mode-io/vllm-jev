<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/vllm-jev-dark.svg">
    <img src="docs/assets/vllm-jev-light.svg" alt="vLLM Jev" width="430">
  </picture>
</h1>

<h3 align="center">Fast structured decisions on Linux, Apple Silicon, and experimental Windows CPU</h3>

<p align="center">
  <a href="docs/guide.md"><b>Documentation</b></a> ·
  <a href="#demos"><b>Demos</b></a> ·
  <a href="#getting-started"><b>Getting Started</b></a> ·
  <a href="#supported-models"><b>Supported Models</b></a> ·
  <a href="#example"><b>Example</b></a> ·
  <a href="#updates"><b>Updates</b></a>
</p>

---

## Demos

### 🎉 Celebrating RadixFlow! (experimental)

https://github.com/user-attachments/assets/d99f5a8d-d715-4a79-8870-e56a6e48c073

Our [first PR](https://github.com/mode-io/vllm-jev/pull/1), which explored shared-prefix reuse and cache-on/off behavior, inspired us to look more closely at what happens after a cache hit. Reuse matters especially for prefill: Jev scores candidate branches through prefill, so reusing their common prefix avoids repeated computation.

We found a scheduling gap: a matching prefix can still have hybrid state being produced in the current round. Stopping the scan at that pending branch leaves room that independent ready branches could use. **RadixFlow defers the pending branch, continues selecting ready work, and rechecks it after completion.** The engineering integration recovered executable capacity in the tested hybrid models; the [pressure comparisons](docs/radixflow-benchmarks.md) report the resulting worker rounds, speed and token reuse.

RadixFlow is **experimental and disabled by default**. Enable it with `--radixflow true` on [supported configurations](docs/radixflow.md#scope).

We welcome bug reports, feedback, and discussions—please share your experience with RadixFlow!

### Video understanding: live comparison

![Valen answering 24 questions about an archery video: No vLLM Jev and vLLM Jev](docs/assets/valen-video-live.gif)

The same Valen checkpoint answers **24 structured questions about one video**, using eight sampled frames and one A800 per runtime. In this live run, Valen's PyTorch reference path took **5.31 s**, while vLLM Jev took **1.22 s** (**4.3× faster**); all 24 selected answers agreed. Model loading is excluded. [Watch the MP4](docs/assets/valen-video-live.mp4).

### Apple Silicon: live image decisions

![Valen answering six GameQA Maze image questions locally on an Apple Silicon Mac](docs/assets/mac-valen-maze-live.gif)

Valen 2B answers six [GameQA Maze](https://huggingface.co/datasets/Valen-Team/Valen-Eval-General-5k) image questions locally on an Apple M5 using MLX. The display follows live HTTP responses. [Watch the MP4](docs/assets/mac-valen-maze-live.mp4).

<details>
<summary>More demos</summary>

### Multimodal: live Sokoban

![Five live Valen Sokoban games: No vLLM Jev and vLLM Jev](docs/assets/valen-sokoban-five-live.gif)

Both runtimes played the same five levels from [Valen's Sokoban evaluation set](https://huggingface.co/datasets/Valen-Team/Valen-Eval-Game) with the same checkpoint and one A800 each.

### Text: 40 concurrent decisions

![Live Open-Jev-2B text decisions: No vLLM Jev and vLLM Jev](docs/assets/open-jev-2b-parallel-text-live.gif)

The [Open-Jev-2B](https://huggingface.co/ZefanCai/Open-Jev-2B) author HTTP server and vLLM Jev received the same 40 text-only Choice requests at once, on one A800 each.

</details>

## About

vLLM Jev serves compatible Jev-style checkpoints through [vLLM](https://github.com/vllm-project/vllm). Give it a question and candidate answers; it returns a label and a probability for each candidate.

- **Native vLLM serving on Linux:** scheduling, batching, compilation, KV cache, and metrics.
- **Apple Silicon preview:** run supported text models through MLX or PyTorch MPS, and Valen multimodal decisions through MLX.
- **Windows CPU (experimental):** twenty-four validated text/JSON checkpoints: the three Laya releases, Tiny-Jev and Tiny-Jev-1.7B, OpenJev-0.6B, Open-Jev-2B, Decider-0.8B/2B, Decider-4B Q4_K_M, JevK5-2B, JevK5-Lite, JevK5 4B/9B Q5_K_M, Kev-0.6B/0.8B, This-That 1.0/1.1/1.2, Mica-v0.1-4B Q5_K_M, Decision-0.8B Q8_0, Bruv1-0.8B FP32, Decision-4B Q4_K_M and RSI v1.0-0.8B FP32. See the [Windows guide](docs/guide.md#windows-cpu-experimental) and [Tiny 1.7B / JevK5 9B acceptance](docs/windows-tiny17-jev9.md) for isolated environments and limits.
- **Structured decisions:** Choice, Noul (yes/no), and Score (ordered levels) over HTTP.
- **Multimodal inference:** Valen, vjev, RSI-Jev v4.0-VL, JevAny Pointer, and Clef accept text and images. Valen-Preview and Clef also accept [short videos](docs/guide.md#video-input); [Valen-Decision-1.5](docs/guide.md#valen-decision-15) answers every question about a state in one pass and adds `bbox` questions that return a box over an image. Platform availability and request formats are model-specific.
- **RadixFlow (experimental, opt-in):** bounded admission and state-ready traversal fill shared-prefix execution rounds. See [configuration](docs/radixflow.md) and [pressure-test results](docs/radixflow-benchmarks.md).
- **Automatic setup:** start a supported Hugging Face model ID with one command.

## Getting Started

On Linux with an NVIDIA GPU, install vLLM Jev with [`uv`](https://docs.astral.sh/uv/) from the repository directory:

```bash
uv pip install '.[cuda]'
```

For development, use an [editable installation](docs/guide.md#installation).

Start a server with a supported Hugging Face model ID:

```bash
vllm-jev serve ZefanCai/Open-Jev-2B
```

The command downloads and prepares the model, then starts native vLLM at `http://127.0.0.1:8795`. Later runs reuse the prepared checkpoint.

On an Apple Silicon Mac with macOS 15 or newer, set up once from the repository directory, then serve:

```bash
source scripts/install_mac.sh
vllm-jev serve Valen-Team/Valen-Preview-0923
```

The command downloads and prepares the model on first use. Send text or images to `/v1/systemone` for Choice, Noul, and Score decisions. For another Mac model, replace the model ID with a supported one from the table below.

On native Windows x64, this branch includes an **experimental CPU backend for 24 validated text/JSON checkpoints**. Start with the [Windows onboarding guide](docs/project-onboarding.md), choose the model's isolated dependency profile, and install from this checkout. For example, after creating the legacy environment:

```powershell
.\.venv-windows-legacy\Scripts\vllm-jev.exe serve convaiinnovations/laya --cpu-threads 4
```

The same entrypoint serves Choice, Noul, and Score through `/v1/systemone`. Windows uses PyTorch CPU or the explicitly pinned GGUF runtime for each model. Keep the `windows-legacy`, `windows-modern`, `windows-bruv`, and `windows-rsi` environments separate; follow the [installation, per-model limits and validation procedures](docs/guide.md#windows-cpu-experimental). These results do not establish Windows vLLM, CUDA, image/video, RadixFlow, or arbitrary-checkpoint support, and do not imply a new PyPI release.

The **24-model acceptance snapshot dated 2026-10-16** includes 22 earlier models passing fresh product regression (**36 CLI starts, 184 valid requests, 304 rejected inputs**) and Tiny-Jev-1.7B / JevK5-9B passing their separate original-author comparisons (**4 installed CLI starts, 28 valid requests, 60 rejected inputs**). Reference reuse, dependency preservation and lightweight-test evidence are distinguished in the [current regression scope](docs/guide.md#current-windows-regression-scope). GGUF acceptance covers only the listed quantizations; numerical parity is not a decision-accuracy benchmark.

- [All 24 Windows checkpoints and environment mapping](docs/project-onboarding.md#validated-model-scope)
- [Tiny-Jev-1.7B / JevK5-9B setup, memory guards and acceptance](docs/windows-tiny17-jev9.md)
- [Decision / Bruv / RSI setup and historical acceptance](docs/windows-next-four.md)
- [Windows adaptation retrospective and remaining risks](docs/project-retrospective.md)

<details>
<summary>GPU, port, and serving options</summary>

```bash
CUDA_VISIBLE_DEVICES=0 vllm-jev serve ZefanCai/Open-Jev-2B \
  --gpu-memory-utilization 0.90 --port 8795
```

Add standard `vllm serve` flags to override the defaults. See [serving options](docs/guide.md#serving-options) for storage locations and other flags.

</details>

Visit our [documentation](docs/guide.md) to learn more.

- [Installation](docs/guide.md#installation)
- [Quickstart](docs/guide.md#quickstart)
- [Accuracy evaluation and endpoint comparison](docs/eval.md)
- [List of Supported Models](docs/guide.md#supported-models)

## Supported Models

[Ascend support](docs/ascend.md) is available for the models marked below.
Ascend entries have passed real-910B3 text API pressure tests; Valen's Ascend validation covers text only; JevAny also passed generated-image functional checks. Use `--backend ascend` with the matched
[Ascend runtime](docs/ascend.md). CUDA and Mac support remain model-specific.

[Drex v2.0](docs/drex.md) has experimental Linux support for text/JSON Choice, Noul and Score. Official BF16 weights have passed native dual-A800 functional stress tests. Prefix caching and RadixFlow are disabled for this adapter; see its guide for the tested configuration.

Choose a checkpoint for your platform. Linux uses native vLLM with CUDA or Ascend; Apple Silicon uses MLX, or PyTorch MPS for Laya. Windows uses the experimental CPU adapters described below.

<a id="windows-support-scope"></a>

**Windows support — applies to both model tables below:** `Windows` means **native Windows x64 CPU inference for text/JSON input**, using PyTorch CPU or the model's pinned GGUF CPU runtime through the same `vllm-jev serve` command and `/v1/systemone` API. Windows GPU acceleration, native vLLM, image/video input and RadixFlow are outside this support scope.

The **24 entries marked Windows passed real-weight validation** on one Windows 11 CPU host. Support remains **experimental** because broader hardware compatibility, long-running operation and production workloads have not been fully validated. See the [validation results and limitations](docs/guide.md#current-windows-regression-scope).

Windows precision and quantization notes beside model names are part of the support boundary: for example, `Windows: Q5_K_M` covers that artifact, not other quantizations or full-precision weights. The [complete Windows model/profile/precision table](docs/project-onboarding.md#validated-model-scope) specifies all 24 checkpoints. Install from this checkout using each model's [isolated dependency profile and exact runtime](docs/guide.md#windows-cpu-experimental) before running its command; keep the four Windows profiles separate.

| Model | Input | Platform | Start server |
|---|---|---|---|
| [ZefanCai/Open-Jev-2B](https://huggingface.co/ZefanCai/Open-Jev-2B) | Text | Linux (CUDA, Ascend), Mac, Windows | `vllm-jev serve ZefanCai/Open-Jev-2B` |
| [ZefanCai/Open-Jev-9B](https://huggingface.co/ZefanCai/Open-Jev-9B) | Text | Linux (CUDA, Ascend) | `vllm-jev serve ZefanCai/Open-Jev-9B` |
| [convaiinnovations/laya](https://huggingface.co/convaiinnovations/laya) | Text | Linux (CUDA, Ascend), Mac, Windows | `vllm-jev serve convaiinnovations/laya` |
| [convaiinnovations/laya-multilingual](https://huggingface.co/convaiinnovations/laya-multilingual) | Text | Linux (CUDA, Ascend), Mac, Windows | `vllm-jev serve convaiinnovations/laya-multilingual` |
| [convaiinnovations/laya-typed-decisions](https://huggingface.co/convaiinnovations/laya-typed-decisions) | Text | Linux (CUDA, Ascend), Mac, Windows | `vllm-jev serve convaiinnovations/laya-typed-decisions` |
| [IamBusy/OpenJev-0.6B](https://huggingface.co/IamBusy/OpenJev-0.6B) | Text | Linux (CUDA, Ascend), Mac, Windows | `vllm-jev serve IamBusy/OpenJev-0.6B` |
| [lostargon/Tiny-Jev](https://huggingface.co/lostargon/Tiny-Jev) | Text | Linux (CUDA, Ascend), Mac, Windows | `vllm-jev serve lostargon/Tiny-Jev` |
| [lostargon/Tiny-Jev-1.7B](https://huggingface.co/lostargon/Tiny-Jev-1.7B) (Windows: FP32) | Text | Windows | `vllm-jev serve lostargon/Tiny-Jev-1.7B` |
| [Valen-Team/Valen-Preview-0923](https://huggingface.co/Valen-Team/Valen-Preview-0923) | Text, images, video | Linux (CUDA; Ascend text only), Mac | `vllm-jev serve Valen-Team/Valen-Preview-0923` |
| [Valen-Team/Valen-Decision-1.5-0.8B](https://huggingface.co/Valen-Team/Valen-Decision-1.5-0.8B) … [27B](https://huggingface.co/Valen-Team/Valen-Decision-1.5-27B) | Text, images, boxes | Linux (CUDA) | `vllm-jev serve Valen-Team/Valen-Decision-1.5-0.8B` |
| [yah01/vjev-vision](https://huggingface.co/yah01/vjev-vision) | Text, images | Linux (CUDA; Ascend text only) | `vllm-jev serve yah01/vjev-vision` |
| [yah01/vjev-vision-pilot](https://huggingface.co/yah01/vjev-vision-pilot) | Text, images | Linux (CUDA; Ascend text only) | `vllm-jev serve yah01/vjev-vision-pilot` |
| [shgao/rsi-jev-v4.0-vl-qwen3.5-2b](https://huggingface.co/shgao/rsi-jev-v4.0-vl-qwen3.5-2b) | Text, images | Linux (CUDA, Ascend) | `vllm-jev serve shgao/rsi-jev-v4.0-vl-qwen3.5-2b` |
| [shgao/rsi-jev-v3.0-qwen3.5-2b](https://huggingface.co/shgao/rsi-jev-v3.0-qwen3.5-2b) | Text | Linux (CUDA, Ascend) | `vllm-jev serve shgao/rsi-jev-v3.0-qwen3.5-2b` |
| [SimpleJev/JevAny-Qwen3.5-4B-LoRA](https://huggingface.co/SimpleJev/JevAny-Qwen3.5-4B-LoRA) | Text, images | Linux (CUDA, Ascend) | `vllm-jev serve SimpleJev/JevAny-Qwen3.5-4B-LoRA` |
| [SimpleJev/JevAny-Qwen3.8-27B-LoRA](https://huggingface.co/SimpleJev/JevAny-Qwen3.8-27B-LoRA) | Text, images | Linux (CUDA) | `vllm-jev serve SimpleJev/JevAny-Qwen3.8-27B-LoRA` |
| [Cloudflare/clef-flash](https://huggingface.co/Cloudflare/clef-flash) (9B) | Text, images, video | Linux (CUDA) | `vllm-jev serve Cloudflare/clef-flash` |
| [Cloudflare/clef](https://huggingface.co/Cloudflare/clef) (27B) | Text, images, video | Linux (CUDA) | `vllm-jev serve Cloudflare/clef` |
| [nace-ai/drex-v2.0](https://huggingface.co/nace-ai/drex-v2.0) (35B, experimental) | Text / JSON | Linux (CUDA) | `vllm-jev serve nace-ai/drex-v2.0 --workspace /data/models/drex --tensor-parallel-size 2 --max-model-len 8193` |

<a id="rsi-jev-experimental"></a>
<a id="clef-experimental"></a>

Valen-Decision-1.5 covers five pinned releases. The contributor reports GPU checks for 0.8B, 2B and 4B; 9B and 27B GPU acceptance remains unvalidated. See the [internal integration scope](docs/valen-decision-validation.md).

The RSI-Jev Linux adapter was contributed by [Shanghua Gao (PR #2)](https://github.com/mode-io/vllm-jev/pull/2), and the Clef adapter by [Arcobalneo (PR #4)](https://github.com/mode-io/vllm-jev/pull/4). See the [RSI-Jev](docs/guide.md#rsi-jev) and [Clef](docs/guide.md#clef) guides for input limits and request formats.

The JevAny Pointer adapter was contributed by [heshien / AsirAsir02 (PR #9)](https://github.com/mode-io/vllm-jev/pull/9). See the [JevAny guide](docs/guide.md#jevany-pointer) for requests and limits.

### Additional decision models (experimental)

These text-only checkpoints use the same command and `/v1/systemone` API for Choice, Noul, and Score. Listed platforms have been tested. The [Windows support scope above](#windows-support-scope) applies here too; Windows-specific precision and quantization notes appear beside model names.

| Model | Tested platform | Start server |
|---|---|---|
| [jaredpalmer/kev-0.6b](https://huggingface.co/jaredpalmer/kev-0.6b) | Windows | `vllm-jev serve jaredpalmer/kev-0.6b` |
| [jaredpalmer/kev-0.8b](https://huggingface.co/jaredpalmer/kev-0.8b) | Linux (CUDA, Ascend), Windows | `vllm-jev serve jaredpalmer/kev-0.8b` |
| [jaredpalmer/kev-4b](https://huggingface.co/jaredpalmer/kev-4b) | Linux (CUDA, Ascend) | `vllm-jev serve jaredpalmer/kev-4b` |
| [jaredpalmer/kev-27b](https://huggingface.co/jaredpalmer/kev-27b) (v2 full weights) | Linux (CUDA) | `vllm-jev serve jaredpalmer/kev-27b` |
| [Mapika/decider-0.8b](https://huggingface.co/Mapika/decider-0.8b) | Linux (CUDA, Ascend), Mac, Windows | `vllm-jev serve Mapika/decider-0.8b` |
| [Mapika/decider-2b](https://huggingface.co/Mapika/decider-2b) | Linux (CUDA, Ascend), Windows | `vllm-jev serve Mapika/decider-2b` |
| [Mapika/decider-4b-GGUF](https://huggingface.co/Mapika/decider-4b-GGUF) (Windows: Q4_K_M) | Windows | `vllm-jev serve Mapika/decider-4b-GGUF` |
| [sky7350/Mica-v0.1-4B](https://huggingface.co/sky7350/Mica-v0.1-4B) (Windows: Q5_K_M) | Linux (CUDA, Ascend), Windows | `vllm-jev serve sky7350/Mica-v0.1-4B` |
| [flock-io/this-that-model-1.0](https://huggingface.co/flock-io/this-that-model-1.0) | Linux (CUDA, Ascend), Windows | `vllm-jev serve flock-io/this-that-model-1.0` |
| [flock-io/this-that-model-1.1](https://huggingface.co/flock-io/this-that-model-1.1) | Linux (CUDA, Ascend), Windows | `vllm-jev serve flock-io/this-that-model-1.1` |
| [flock-io/this-that-model-1.2](https://huggingface.co/flock-io/this-that-model-1.2) | Linux (CUDA, Ascend), Mac, Windows | `vllm-jev serve flock-io/this-that-model-1.2` |
| [alibiserikbay/JevK5](https://huggingface.co/alibiserikbay/JevK5) (Windows: official Q5_K_M) | Linux (CUDA, Ascend), Windows | `vllm-jev serve alibiserikbay/JevK5` |
| [alibiserikbay/JevK5-9B](https://huggingface.co/alibiserikbay/JevK5-9B) (Windows: official Q5_K_M) | Windows | `vllm-jev serve alibiserikbay/JevK5-9B` |
| [alibiserikbay/JevK5-2B](https://huggingface.co/alibiserikbay/JevK5-2B) | Linux (Ascend), Mac, Windows | `vllm-jev serve alibiserikbay/JevK5-2B` |
| [alibiserikbay/JevK5-Lite](https://huggingface.co/alibiserikbay/JevK5-Lite) | Windows | `vllm-jev serve alibiserikbay/JevK5-Lite` |
| [evalengine/decision-0.8b-gguf](https://huggingface.co/evalengine/decision-0.8b-gguf) (Windows: Q8_0) | Windows | `vllm-jev serve evalengine/decision-0.8b-gguf` |
| [bvolpato/bruv1-0.8b](https://huggingface.co/bvolpato/bruv1-0.8b) (Windows: FP32) | Windows | `vllm-jev serve bvolpato/bruv1-0.8b` |
| [evalengine/decision-4b-gguf](https://huggingface.co/evalengine/decision-4b-gguf) (Windows: Q4_K_M) | Windows | `vllm-jev serve evalengine/decision-4b-gguf` |
| [shgao/rsi-jev-v1.0-qwen3.5-0.8b](https://huggingface.co/shgao/rsi-jev-v1.0-qwen3.5-0.8b) (Windows: FP32) | Windows | `vllm-jev serve shgao/rsi-jev-v1.0-qwen3.5-0.8b` |

JevK5, JevK5-2B and the Windows JevK5-9B Q5_K_M adapter support **2–16 options** per question; the separate Windows Lite adapter accepts **2–255 Choice options** within its 512-token complete-input limit. In concurrent Linux batches, **Kev-0.8B can change its selected label**; This-That and Decider-2B can also change the most likely Score level. These consistency limits remain under investigation.

The optional CUDA setting `VLLM_JEV_BF16_MATMUL=no_splitk` can reduce batch-dependent numerical drift. Kev label changes can remain, including on A800. See [BF16 precision](docs/guide.md#cuda-bf16-matmul-precision) for usage and performance tradeoffs.

See the [model guide](docs/guide.md#additional-decision-checkpoints-experimental) for limits and request examples.

## Example

With the server running, send a Choice request:

```bash
curl -sS http://127.0.0.1:8795/v1/systemone \
  -H 'Content-Type: application/json' \
  -d '{"state":"I was charged twice and want a refund.","questions":{"intent":{"type":"choice","instructions":"Choose the customer intent.","criteria":{"billing":"A payment or refund issue","technical":"A malfunction or setup issue","other":"Another request"}}}}'
```

The response contains `answers.intent.choice` and `answers.intent.probabilities` for the supplied labels.

See the [user guide](docs/guide.md) for supported models, serving options, and Choice, Noul, and Score examples. The CUDA path targets **vLLM 0.29.0 / Python 3.12+**. [Ascend support](docs/ascend.md) has separate runtime requirements.

For image questions, start a [supported vision model](docs/guide.md#supported-models) and follow its [image request example](docs/guide.md#text-and-images). [Short MP4 videos](docs/guide.md#video-input) are supported by Valen on Linux and Mac, and by Clef on Linux.

## RadixFlow pressure comparison

<details>
<summary>RadixFlow benchmark results</summary>

RadixFlow combines bounded admission, state-ready traversal and complete-state copying for shared-prefix scheduling. It is **experimental and opt-in on Linux**; ordinary serving defaults remain unchanged. [Enable it](docs/radixflow.md).

Open-Jev-2B/9B throughput below is four-candidate decisions per second, averaged over **three fresh-service runs**. Native vLLM uses the same checkpoint/plugin, prefix caching and synchronous eager configuration. Short and long inputs come from RACE and QuALITY calibration questions; each condition has 32 requests per run.

| Model | Input | Concurrency | Native vLLM req/s | RadixFlow req/s | Gain vs native | Speed vs author |
|---|---|---:|---:|---:|---:|---:|
| Open-Jev-2B | Short | 1 | 7.53 | 11.54 | +53.3% | 1.79× |
| Open-Jev-2B | Short | 8 | 35.57 | 38.91 | +9.4% | 6.06× |
| Open-Jev-2B | Short | 32 | 50.19 | 50.82 | +1.3% | 7.90× |
| Open-Jev-2B | Long | 1 | 4.90 | 4.59 | −6.3% | 6.73× |
| Open-Jev-2B | Long | 8 | 8.39 | 8.77 | +4.5% | 12.85× |
| Open-Jev-2B | Long | 32 | 9.36 | 9.65 | +3.1% | 14.16× |
| Open-Jev-9B | Short | 1 | 5.74 | 8.12 | +41.4% | 2.01× |
| Open-Jev-9B | Short | 8 | 16.22 | 16.61 | +2.4% | 4.08× |
| Open-Jev-9B | Short | 32 | 17.70 | 18.12 | +2.4% | 4.49× |
| Open-Jev-9B | Long | 1 | 2.31 | 2.22 | −4.0% | 9.12× |
| Open-Jev-9B | Long | 8 | 2.98 | 2.99 | +0.4% | 12.31× |
| Open-Jev-9B | Long | 32 | 3.04 | 3.08 | +1.4% | 12.69× |

**Across our tested conditions, RadixFlow delivers up to 53.3% higher decision throughput than native vLLM with prefix caching**, measured on Open-Jev-2B with short inputs at concurrency 1 and averaged over three fresh-service runs.

The author comparison includes differences in backend, batching and cache support; its installed runtime uses the published PyTorch fallback without optional FLA/causal-conv1d kernels. These gains are workload-dependent; the short C1 gain includes admission/pooling changes, while long C8/C32 record confirmed dependency bypasses. [Full results](docs/radixflow-benchmarks.md) include variation, latency, worker steps, host time, actual token reuse and output agreement.

A full-attention [OpenJev-0.6B control](docs/radixflow-benchmarks.md#openjev-06b-compatibility-control) also covers concurrency 1/8/32. It improves low-concurrency throughput but regresses at higher concurrency and changes 15/288 paired selected answers; it is not a recommended RadixFlow deployment case.

</details>

## Updates

### 2026-11-24

- Added experimental native prefix-cache reads for Kev on the supported CUDA pooling API. Trusted `cache_salt` values can reuse state prefixes across requests; hits that cover a required readout fall back to a full pass. Ascend, legacy pooling APIs and other decision protocols retain their previous cache behavior. See the [integration scope and validation limits](docs/kev-prefix-cache-validation.md).

- Added the experimental Valen-Decision-1.5 CUDA adapter with block attention and image `bbox` questions. The previous Valen-Preview adapter is unchanged; see the [internal validation scope](docs/valen-decision-validation.md) for local tests and contributor measurements.

### 2026-10-22

- Added native CUDA serving for the pinned Kev-27B v2 full-weight release and composite-base Kev LoRA export. Kev-4B and Kev-27B each passed 1,536 measured requests on one A800, plus long-input, rejection and disconnect-recovery checks. Preparation now rejects inconsistent LoRA rank and invalid scaling metadata. See the [workload, short-sweep results and validation limits](docs/kev-native-validation.md).
- Added experimental native Windows x64 CPU serving for 24 checkpoints, with four isolated dependency profiles and model-specific FP32, BF16 or GGUF artifacts. See the [Windows setup and model table](docs/guide.md#windows-cpu-experimental).
- Updated Supported Models to show CUDA, Ascend, Mac and Windows coverage together. The Ascend matrix now records 23 text API model results, with separate image-path functional checks for JevAny and RSI v4.

<details>
<summary>Earlier updates</summary>

### 2026-10-20

- Added Ascend support: shared backend selection, portable readout placement,
  a non-CUDA Tiny-Jev projection and a vLLM 0.22.1 endpoint compatibility bridge.
- Added `vllm-jev doctor`, an isolated-runtime install helper and a complete
  [port/acceptance matrix](docs/ascend.md). OpenJev-0.6B passed 4,096 requests
  at 64-way client concurrency on 910B3, plus long-input and recovery checks;
  unvalidated cache-copy and RadixFlow combinations are rejected explicitly.
- With a 64-sequence budget, OpenJev-0.6B completed a separate 4,096-request
  run at **79.24 req/s** on 910B3 (32 clients, three typed questions/request).
  See [Ascend measurements](docs/ascend.md#sequence-budget-sensitivity-on-openjev-06b)
  for the workload and limits.
- CUDA installs now use `.[cuda]` so NPU environments do not inherit a forced
  CUDA runtime dependency. Existing CUDA execution remains pinned to vLLM 0.29.0.

### 2026-10-19

- Added experimental [Drex v2.0](docs/drex.md) support through the standard `vllm-jev serve` CLI and `/v1/systemone` endpoint, addressing [issue #10](https://github.com/mode-io/vllm-jev/issues/10). Supports text/JSON Choice, Noul and Score with native causal rows and an FP32 pointer head.
- Verified the official hash-pinned 35B BF16 release on two A800 GPUs, including concurrent requests, chunked prefill, disconnect recovery and invalid-input rejection. Prefix caching and RadixFlow remain disabled for Drex; this is functional validation, not a speed comparison.
- Added release checksum checks, disk-space guards and explicit rejection of unsupported templates, media and bidirectional-state checkpoints. Model preparation ignores checkpoint Python files.


### 2026-10-14

- Added the inline RadixFlow explainer video and the story behind its cache-to-scheduling investigation. RadixFlow is explicitly experimental and disabled by default.
- Added `--radixflow true|false` with `--radixflow` / `--no-radixflow` aliases, shared by Jev and ordinary generative-model serving. Existing policy flags remain compatible.
- Added reusable Rust-library configuration through `VLLM_JEV_RADIXFLOW_LIBRARY`. The integration is model-independent within supported native prefix-cache configurations; incompatible cache/scheduler settings are rejected explicitly. [Usage](docs/radixflow.md#build-and-enable).

### 2026-10-13

- Added opt-in RadixFlow scheduling for synchronous Linux serving with prefix caching. The default serving path is unchanged; [setup and supported configurations](docs/radixflow.md).
- Added three-run pressure comparisons on Open-Jev-2B and Open-Jev-9B, plus an OpenJev-0.6B compatibility control. Results include worker-round counts, actual token reuse and selected-answer agreement. [Results and measurement details](docs/radixflow-benchmarks.md).
- Added Linux text/image serving for JevAny Pointer 4B and 27B, contributed by [heshien / AsirAsir02 (PR #9)](https://github.com/mode-io/vllm-jev/pull/9).
- Fixed automatic model preparation and explicit protocol selection. JevAny supports all six `context_order` permutations while preserving its Pointer readouts; native remains the default.
- Verified serving, image handling, prompt ordering and cancellation recovery with regression checks and real-model stress tests.

### 2026-10-10

- Added `context_order` with all six instructions/criteria/state permutations across supported models. Existing presets remain compatible; see the [configuration guide](docs/guide.md#decision-templates).
- Preserved Clef's readout placement and native image/video structure.
- Passed 184 regression checks, 27,300 synthetic requests and an independent 8,000-request retest, including media and cancellation checks. Native order remains the default.

### 2026-10-09

- Added `--decision-template native|instructions-first|path.json`. Native prompts remain the default; [configuration examples](docs/guide.md#decision-templates) show how to select a preset or load a JSON file.
- Open-Jev-2B/9B can place instructions before the state, or use custom Choice/Score and Noul text. The optional `{options}` placeholder puts the full fixed candidate list before the changing state while retaining the selected candidate and scoring cue at the end. Thanks to [xxyyy's request in #7](https://github.com/mode-io/vllm-jev/issues/7).
- All model adapters support `state_template` for text/JSON objects or lists and `instruction_template` for explicit text instructions. Chat/media envelopes keep their native structure; unsupported full-layout overrides are rejected.
- Templates are loaded at startup and apply to System One and the available Choice/batch routes. Cross-request prefix reuse still requires matching tokens and a shared, trusted `cache_salt` on supported backends. Restart to change the template; validate custom prompts on your own labelled data because outputs can change.
- Verified 128 regression tests and an independent 2,580-request HTTP stress run, including 80 image requests, concurrency up to 32, cache isolation, and cancellation recovery. Score probabilities and near-tied levels can still vary with batching/cache state.

### 2026-10-08

- Moved RSI-Jev v3.0/v4.0-VL and Clef/Clef-Flash into the main Supported Models table for Linux.
- Added optional cross-request prefix reuse on `/v1/systemone` for native Open-Jev, contributed by [Shelter Zhou / Sheltercosmo (PR #6)](https://github.com/mode-io/vllm-jev/pull/6). The [guide](docs/guide.md#shared-prefixes-across-system-one-requests) explains trusted salt assignment and limits.
- Rechecked Open-Jev-2B shared-prefix serving with 3,320 requests at up to 32 concurrent clients, covering mixed decision types, cache isolation, and client-disconnect recovery.

### 2026-10-05

- Added an experimental [online prefix cache](docs/guide.md#online-prefix-cache-experimental) for repeated Open-Jev-2B text requests on Linux, disabled by default.
- Added bounded cache eviction and state cleanup for cancellation, cache reset, and full-context pooling requests in the experimental path.
- Added an optional [CUDA BF16 precision mode](docs/guide.md#cuda-bf16-matmul-precision) to reduce batch-dependent rounding, contributed by [Qiao / wocqcm2 (PR #5)](https://github.com/mode-io/vllm-jev/pull/5).
- Kept precision settings fixed for each server process so compiled models use the intended mode. Restart the server to change it.

### 2026-10-04

- Fixed RSI-Jev requests at the context limit, cached model selection, and invalid media handling.
- Fixed the Linux helper installer and simplified the setup and model guides.
- Added [Clef 27B](https://huggingface.co/Cloudflare/clef) alongside Clef-Flash 9B, with text, image, and video decisions on Linux.
- Added experimental Linux serving for RSI-Jev v3.0/v4.0-VL by [Shanghua Gao (PR #2)](https://github.com/mode-io/vllm-jev/pull/2) and Clef-Flash by [Arcobalneo (PR #4)](https://github.com/mode-io/vllm-jev/pull/4).
- Added aggregate request limits for Clef and fixed platform and reference-test issues.
- Added optional [RSI-Jev shared-state tokenization](docs/guide.md#rsi-jev) to reduce preparation time for multi-question requests.

### 2026-09-29

- Added experimental adapters for [Kev, Decider, Mica, This-That, and JevK5](#additional-decision-models-experimental), with tested Linux and Mac availability listed above.

### 2026-09-28

- Added experimental video input for Valen on Linux and Apple Silicon, including variable-frame-rate clips. [Usage](docs/guide.md#video-input).

### 2026-09-27

- Improved Apple Silicon text serving with adaptive batching, prefix reuse, and bounded memory caching.
- Added optional CUDA Graph readouts for Laya multilingual on Linux.
- Added optional repeated-image reuse for Valen on Mac. See [serving options](docs/guide.md#optional-acceleration).

### 2026-09-26

- Added all three Laya checkpoints on Linux and Apple Silicon: English, multilingual, and typed decisions.
- Added Tiny-Jev serving on Apple Silicon with its marker readout.
- Added Open-Jev-2B serving on Apple Silicon with its scalar decision head.
- Added local text and image decisions on Apple Silicon with OpenJev-0.6B and Valen.
- Set up with one script, then start a model with the same `vllm-jev serve` command.
- Kept Mac server health checks responsive during inference.

### 2026-09-25

- Added multimodal decision inference with support for text and images.
- Added a fused Tiny-Jev head: **12.1% higher throughput** in the measured 16-option, 16-concurrent workload.
- On 500 Valen image questions, median latency fell from **231.9 to 77.3 ms** (**3.0×**) with **86.8% target-support accuracy** on both paths. [Results](#inference-performance).

</details>

## Inference performance

<details>
<summary>Inference benchmarks and measurement notes</summary>

### Apple Silicon

Measured on an **Apple M5 with 16 GB unified memory**, using MLX: 96 text Choice requests for OpenJev and 42 GameQA Maze image questions for Valen. Requests are sequential after warmup; model loading is excluded.

| Model | Input | Latency (ms) | P95 (ms) | Throughput (req/s) |
|---|---|---:|---:|---:|
| OpenJev-0.6B | Text | 67.9 | 120.2 | 12.02 |
| Valen-Preview-0923 | Image | 205.9 | 249.7 | 4.64 |

Valen selected the same answers as the Linux reference on all 42 questions; both answered 17 correctly. Probability values differ between backends. Mac executes one model request at a time; concurrent requests queue.

### NVIDIA GPUs

Each row uses the same model, input, and A800 GPU for both paths. Lower latency and higher throughput are better. Measurement methods are noted below.

Paired values: **Without vLLM Jev → With vLLM Jev**.

| Model | Input | Concurrency | Latency (ms) | P95 (ms) | Throughput (req/s) | Speedup | Throughput gain |
|---|---|---:|---:|---:|---:|---:|---:|
| [Open-Jev-2B](https://huggingface.co/ZefanCai/Open-Jev-2B) | Short | 1 | 546.6 → 73.0 | 557.6 → 74.3 | 1.83 → 13.66 | 7.5× | 7.5× |
| [Open-Jev-2B](https://huggingface.co/ZefanCai/Open-Jev-2B) | Short | 8 | 4360.5 → 100.5 | 4451.8 → 105.2 | 1.83 → 78.83 | 43.4× | 43.1× |
| [Open-Jev-2B](https://huggingface.co/ZefanCai/Open-Jev-2B) | Long | 1 | 582.3 → 81.9 | 588.1 → 83.8 | 1.72 → 12.20 | 7.1× | 7.1× |
| [Open-Jev-2B](https://huggingface.co/ZefanCai/Open-Jev-2B) | Long | 8 | 4674.5 → 248.9 | 4745.4 → 272.2 | 1.71 → 31.65 | 18.8× | 18.5× |
| [Open-Jev-9B](https://huggingface.co/ZefanCai/Open-Jev-9B) | Short | 1 | 674.9 → 79.2 | 678.3 → 81.1 | 1.48 → 12.58 | 8.5× | 8.5× |
| [Open-Jev-9B](https://huggingface.co/ZefanCai/Open-Jev-9B) | Short | 8 | 5337.6 → 205.2 | 5393.2 → 207.4 | 1.50 → 38.87 | 26.0× | 26.0× |
| [Open-Jev-9B](https://huggingface.co/ZefanCai/Open-Jev-9B) | Long | 1 | 716.9 → 149.7 | 728.1 → 152.5 | 1.39 → 6.67 | 4.8× | 4.8× |
| [Open-Jev-9B](https://huggingface.co/ZefanCai/Open-Jev-9B) | Long | 8 | 5726.5 → 1016.6 | 5749.3 → 1019.3 | 1.40 → 7.87 | 5.6× | 5.6× |
| [Laya English](https://huggingface.co/convaiinnovations/laya)⁵ | MMLU sample | 1 | 26.6 → 10.3 | 28.0 → 12.6 | 37.61 → 94.79 | 2.6× | 2.5× |
| [Laya English](https://huggingface.co/convaiinnovations/laya)⁵ | MMLU sample | 16 | 404.5 → 77.5 | 416.0 → 98.8 | 39.55 → 202.87 | 5.2× | 5.1× |
| [Laya multilingual](https://huggingface.co/convaiinnovations/laya-multilingual)⁶ | MMLU sample | 1 | 22.4 → 9.8 | 24.0 → 11.1 | 44.63 → 100.11 | 2.3× | 2.2× |
| [Laya multilingual](https://huggingface.co/convaiinnovations/laya-multilingual)⁶ | MMLU sample | 16 | 339.8 → 75.5 | 350.6 → 96.0 | 47.03 → 209.53 | 4.5× | 4.5× |
| [Laya typed decisions](https://huggingface.co/convaiinnovations/laya-typed-decisions)⁶ | MMLU sample | 1 | 26.1 → 10.5 | 27.2 → 12.4 | 38.91 → 92.30 | 2.5× | 2.4× |
| [Laya typed decisions](https://huggingface.co/convaiinnovations/laya-typed-decisions)⁶ | MMLU sample | 16 | 401.2 → 83.1 | 413.4 → 101.3 | 39.83 → 193.34 | 4.8× | 4.9× |
| [OpenJev-0.6B](https://huggingface.co/IamBusy/OpenJev-0.6B)¹ | Short | 1 | 74.6 → 16.4 | 76.5 → 17.0 | 13.35 → 63.03 | 4.5× | 4.7× |
| [OpenJev-0.6B](https://huggingface.co/IamBusy/OpenJev-0.6B)¹ | Short | 8 | 583.2 → 37.5 | 601.6 → 49.3 | 13.62 → 198.70 | 15.5× | 14.6× |
| [OpenJev-0.6B](https://huggingface.co/IamBusy/OpenJev-0.6B)¹ | Long | 1 | 74.2 → 23.8 | 75.5 → 24.2 | 13.46 → 42.55 | 3.1× | 3.2× |
| [OpenJev-0.6B](https://huggingface.co/IamBusy/OpenJev-0.6B)¹ | Long | 8 | 584.5 → 67.9 | 598.0 → 70.6 | 13.63 → 117.24 | 8.6× | 8.6× |
| [Tiny-Jev](https://huggingface.co/lostargon/Tiny-Jev)² | Short | 1 | 28.5 → 10.2 | 29.0 → 17.8 | 35.03 → 88.45 | 2.8× | 2.5× |
| [Tiny-Jev](https://huggingface.co/lostargon/Tiny-Jev)² | Short | 8 | 216.9 → 28.8 | 222.0 → 45.7 | 36.61 → 254.99 | 7.5× | 7.0× |
| [Tiny-Jev](https://huggingface.co/lostargon/Tiny-Jev)² | Long | 1 | 28.4 → 11.5 | 30.1 → 12.4 | 34.59 → 85.70 | 2.5× | 2.5× |
| [Tiny-Jev](https://huggingface.co/lostargon/Tiny-Jev)² | Long | 8 | 223.0 → 43.3 | 224.3 → 59.7 | 35.75 → 179.94 | 5.1× | 5.0× |
| [Valen-Preview-0923](https://huggingface.co/Valen-Team/Valen-Preview-0923)³ | Image | 1 | 231.9 → 77.3 | 240.2 → 82.0 | 4.30 → 12.90 | 3.0× | 3.0× |
| [vjev-vision](https://huggingface.co/yah01/vjev-vision)⁴ | Image | 1 | 239.8 → 84.1 | 265.7 → 88.5 | 4.13 → 11.94 | 2.8× | 2.9× |
| [vjev-vision-pilot](https://huggingface.co/yah01/vjev-vision-pilot)⁴ | Image | 1 | 231.4 → 84.2 | 242.1 → 88.4 | 4.28 → 11.92 | 2.7× | 2.8× |

<details>
<summary>Benchmark notes</summary>

- ¹ OpenJev-0.6B uses the author's CUDA scorer as its baseline.
- ² Tiny-Jev uses a serialized HTTP wrapper around the author's Python API; gains include batching.
- ³ Valen uses sequential offline inference on 500 image questions. Both paths reached 86.8% target-support accuracy; choices agreed on 98.8%. Probability values differed, with a largest per-question difference of 0.295. HTTP time is excluded. A separate 500-request HTTP run at concurrency 8 reached 40.6 req/s (193.4 ms median latency).
- ⁴ vjev uses the author's Python scorer versus vLLM Jev HTTP on 100 identical game images and the same A800. Only the vLLM side includes HTTP time. This measures serving speed, not game accuracy.
- ⁵ Laya compares the published `laya-serve` 0.3.20 with vLLM Jev HTTP on the same A800 and 500 fixed four-choice questions. Labels differed on 6/500 questions; the largest option-probability difference was 0.0222. Laya's direct `predict_batch` SDK can be faster for many states sharing one question schema; the HTTP figures do not measure that bulk path. The optional TileLang fast path was unavailable with this server's CUDA toolkit.
- ⁶ The two additional Laya checkpoints use the same 500 English MMLU questions and A800 HTTP setup as ⁵. Their labels differed from the author's runtime on 7/500 (multilingual) and 2/500 (typed) questions. This tests serving on a shared English workload, not multilingual or typed-task quality.

</details>

</details>

## Contributing

Report bugs and feature requests in [Issues](https://github.com/mode-io/vllm-jev/issues). Use [Discussions](https://github.com/mode-io/vllm-jev/discussions) for questions and ideas. Submit code changes as [pull requests](https://github.com/mode-io/vllm-jev/pulls); the maintainer reviews them before merging.

## License

Apache-2.0. The Choice prompt follows MIT-licensed [Open-Jev](https://github.com/Zefan-Cai/Open-Jev); see [third-party notices](THIRD_PARTY_NOTICES.md).

## Citation

If you use vLLM Jev in your research, please cite our paper:
[RadixFlow: Filling Execution Bubbles in Prefix-Cached Hybrid LLM Serving](https://arxiv.org/abs/2610.18143).

```bibtex
@misc{jing2026radixflow,
  title         = {{RadixFlow}: Filling Execution Bubbles in Prefix-Cached Hybrid {LLM} Serving},
  author        = {Huihao Jing and Wenbin Hu and Shaojin Chen and Haochen Shi and Haoyu Huang and Sirui Zhang and Yuxuan Liu and Zhongwei Xie and Haoran Li},
  year          = {2026},
  eprint        = {2610.18143},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI},
  url           = {https://arxiv.org/abs/2610.18143}
}
```
