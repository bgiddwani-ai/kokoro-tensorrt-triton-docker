# Kokoro: TensorRT + Triton in Docker

**Build one image. Start one container. Run one benchmark command.**

This serves 24 kHz speech with TensorRT subgraphs, CUDA/cuDNN LSTMs, two Triton workers and MPS. It also contains the eager baseline, load client, Whisper WER/CER scorer and DNSMOS P.835 audio-quality checks.

You need a Linux x86_64 GPU host, Docker with NVIDIA Container Toolkit, a driver compatible with CUDA 12.8, one dedicated full NVIDIA GPU (compute capability 7.5+), at least four CPU cores, 16 GB host RAM and about 80 GB free disk for the build, image and cache. All paths below are container paths, Docker volume names, or relative to your checkout.

## 1. Build

```bash
git clone https://github.com/bgiddwani-ai/kokoro-tensorrt-triton-docker.git
cd kokoro-tensorrt-triton-docker
docker build --platform linux/amd64 -t kokoro:local .
```

## 2. Run

```bash
docker volume create kokoro-data
docker run -d --name kokoro --gpus '"device=0"' --shm-size=1g \
  --memory=12g --cpus=4 \
  -p 127.0.0.1:8000:8000 -p 127.0.0.1:8001:8001 -p 7860:7860 \
  -v kokoro-data:/data kokoro:local
```

Choose the GPU index in `device=0`. The first startup downloads pinned public models and builds device-specific engines; allow several minutes. Watch `docker logs -f kokoro`. Continue when `docker inspect --format '{{.State.Health.Status}}' kokoro` reports `healthy`.

Generate a WAV:

```bash
docker exec kokoro python3 -m kokoro_triton.client \
  --text "Hello! The speech service is ready." --out /data/hello.wav
docker cp kokoro:/data/hello.wav ./hello.wav
```

## 3. Test performance and accuracy

```bash
docker exec kokoro python3 -m kokoro_triton.run_benchmarks
docker cp kokoro:/data/benchmark ./benchmark-output
```

Run without production traffic: the runner temporarily unloads the model for isolated eager/hybrid measurements, then reloads it for the serving tests. It tests 12 fixed English passages and two voices, concurrency 1/2/4/8/16/32, a 30-second sustained run at concurrency 4, matched WER/CER, signal integrity, and DNSMOS estimates. JSON and all paired WAVs are copied out.

For the additional 24 passages in our report:

```bash
docker exec kokoro python3 -m kokoro_triton.run_benchmarks \
  --corpus /app/accuracy-texts.json --out /data/accuracy-heldout
docker cp kokoro:/data/accuracy-heldout ./accuracy-output
```

## Measured results

Measured directly in Docker on 2026-12-08 using the commands above.

| Complete-audio model p50 | Eager | TensorRT + CUDA | Speedup |
| --- | ---: | ---: | ---: |
| Short | 67.77 ms | 31.12 ms | 2.18× |
| Medium | 100.00 ms | 64.80 ms | 1.54× |
| Long | 235.64 ms | 132.61 ms | 1.78× |

The 12-passage corpus sustained **16.15 requests/s**, **167.91 audio-seconds/s**, and **443.72 ms p95** across 487 requests at concurrency 4. The additional corpus sustained **14.97 requests/s** across 456 requests. Both 960-request concurrency sweeps and both sustained runs completed with zero errors. Timing uses a client inside the container and excludes external network latency.

| Corpus | WER eager → served | CER eager → served | DNSMOS OVRL eager → served | Combined gate |
| --- | ---: | ---: | ---: | --- |
| 12 fixed passages | 2.614% → 2.614% | 1.131% → 1.131% | 3.4707 → 3.4053 | FAIL |
| 24 additional passages | 2.560% → 2.560% | 1.555% → 1.555% | 3.5044 → 3.4124 | FAIL |

Combined quality gates: reference: FAIL, heldout: FAIL. The report separates the signed WER/CER deltas from DNSMOS OVRL deltas. A failed quality gate makes the benchmark command return a nonzero exit status; all measured JSON and WAVs remain available. WER/CER did not increase on either corpus. The DNSMOS OVRL decrease exceeded the declared allowance; listen to the paired samples when assessing this quality tradeoff.

- [HTML performance and audio-quality report](results/benchmark_report.html) — download/open offline; includes all 36 paired transcripts, exact deltas, signal metrics, and six playable listening samples.
- [Summary JSON](results/summary.json) · [Matrix CSV](results/matrix.csv) · [Raw results and configuration](results/)

Eager model timing starts with GPU tensors; hybrid includes input marshalling. All timings end at complete host audio. Engines were warm; performance varies by hardware. Infrastructure/device identifiers are omitted.

Accuracy gates are declared before scoring: signed served-minus-eager WER/CER deltas ≤ 0, maximum absolute duration change ≤ 1%, mean DNSMOS OVRL drop ≤ 0.05, finite nonempty 24 kHz mono audio, no samples at or above full scale, RMS above −60 dBFS, and fewer than 90% silent 20 ms frames (threshold −50 dBFS). DNSMOS is a prediction developed for noise-suppression assessment; it is not a human listening score or proof of naturalness, speaker identity, or prosody. See [NOTICE](NOTICE) for the pinned upstream scorer and attribution.

## Listen in Gradio (optional)

Prepare five fresh eager/optimized pairs, score them, then start the listening page:

```bash
docker exec kokoro python3 -m kokoro_triton.listening prepare
docker exec kokoro bash -c 'python3 -m venv --system-site-packages /data/gradio-env && /data/gradio-env/bin/pip install -r /app/gradio-requirements.txt'
docker exec -d kokoro bash -c '/data/gradio-env/bin/python -m kokoro_triton.listening serve > /data/listening/gradio.log 2>&1'
```

Open `http://<GPU_HOST>:7860` (or `http://localhost:7860` on the host). The page has five paired audio players, ASR transcripts, quality results, and custom text generation with two voices. Preparation temporarily unloads the served model; run it before opening the page. Preview WAVs are PCM16 at 24 kHz with no gain adjustment or denoising. Raw FLOAT WAVs and quality JSON remain in `/data/listening`. A failed quality gate is shown on the page and does not prevent listening. After restarting the container, repeat the final command to restart Gradio.

The [offline five-pair listening report](results/listening_report.html) contains our new samples and their transcripts. On these five passages, both backends scored **4.375% WER** and **4.693% CER** with identical normalized ASR text. The remaining errors reflect written-number formatting, such as “seven” versus “7”. Signal checks passed, including zero clipped samples. DNSMOS OVRL decreased from **3.5271 to 3.4320** (−0.0951), so the combined quality gate remains **FAIL**. These automatic checks show no additional transcription errors from optimization; they do not establish freedom from audible distortion. [Raw quality results](results/listening/quality.json) · [Prompts and preview checksums](results/listening/manifest.json).

## Stop

```bash
docker stop kokoro
```

The named volume retains models, engines, and results. To start the same container again, run `docker start kokoro`. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
