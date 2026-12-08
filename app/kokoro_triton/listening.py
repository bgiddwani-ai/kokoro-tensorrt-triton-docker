"""Prepare five paired listening samples, or serve the Gradio listening app."""

import argparse
import json
import os
import subprocess
import sys
import time
import uuid
from pathlib import Path

import numpy as np
import soundfile as sf
import tritonclient.grpc as grpc

from .client import Frontend, infer
from .settings import SAMPLE_RATE

DEFAULT_CORPUS = Path(__file__).resolve().parents[1] / "listening-texts.json"


def prepare(directory, corpus, url):
    directory.mkdir(parents=True, exist_ok=True)
    cases = json.loads(corpus.read_text())
    (directory / "corpus.json").write_text(json.dumps(cases, indent=2) + "\n")
    with grpc.InferenceServerClient(url) as client:
        client.unload_model("kokoro")
        try:
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "kokoro_triton.benchmark",
                    "--backend",
                    "eager",
                    "--corpus",
                    str(corpus),
                    "--warmup",
                    "1",
                    "--audio-dir",
                    str(directory / "eager-audio"),
                    "--out",
                    str(directory / "eager.json"),
                ],
                check=True,
            )
        finally:
            client.load_model("kokoro")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "kokoro_triton.benchmark",
            "--backend",
            "triton",
            "--url",
            url,
            "--corpus",
            str(corpus),
            "--warmup",
            "1",
            "--audio-dir",
            str(directory / "served-audio"),
            "--out",
            str(directory / "served.json"),
        ],
        check=True,
    )
    previews = directory / "previews"
    previews.mkdir(exist_ok=True)
    for case in cases:
        for backend, source in (("eager", "eager-audio"), ("served", "served-audio")):
            paths = sorted(
                (directory / source).glob(f"{case['id']:02d}_*.wav"),
                key=lambda path: int(path.stem.split("_")[-1]),
            )
            if not paths:
                raise RuntimeError(f"Missing {backend} sample {case['id']}")
            chunks = []
            for path in paths:
                audio, rate = sf.read(path, dtype="float32")
                if (
                    rate != SAMPLE_RATE
                    or audio.ndim != 1
                    or not np.isfinite(audio).all()
                ):
                    raise ValueError(f"Invalid audio: {path}")
                chunks.append(audio)
            # Browser-compatible previews: PCM16 only, no gain/denoising/resampling.
            sf.write(
                previews / f"{case['id']}-{backend}.wav",
                np.concatenate(chunks),
                SAMPLE_RATE,
                subtype="PCM_16",
            )
    result = subprocess.run(
        [
            os.environ.get("KOKORO_QUALITY_PYTHON", "/opt/quality/bin/python"),
            "-m",
            "kokoro_triton.quality",
            "--corpus",
            str(corpus),
            "--eager-dir",
            str(directory / "eager-audio"),
            "--triton-dir",
            str(directory / "served-audio"),
            "--out",
            str(directory / "quality.json"),
        ],
        check=False,
    )
    if result.returncode not in (0, 1) or not (directory / "quality.json").is_file():
        raise RuntimeError("Quality scoring failed before producing a report")
    print("Listening samples ready; inspect quality.json for gate results", flush=True)


def serve(directory, url, port):
    import gradio as gr

    cases = json.loads((directory / "corpus.json").read_text())
    quality = json.loads((directory / "quality.json").read_text())
    summary = quality["summary"]
    records = {row["case"]: row for row in quality["cases"]}
    previews = (directory / "previews").resolve()
    generated = (directory / "generated").resolve()
    generated.mkdir(parents=True, exist_ok=True)
    frontend = Frontend()

    def generate(text, voice, speed):
        if not text.strip() or len(text) > 1200:
            raise gr.Error("Enter between 1 and 1,200 characters.")
        if voice not in ("af_heart", "am_michael"):
            raise gr.Error("Choose one of the two available voices.")
        started = time.perf_counter()
        with grpc.InferenceServerClient(url) as client:
            audio = np.concatenate(
                [infer(client, chunk) for chunk in frontend.prepare(text, voice, speed)]
            )
        path = generated / f"{uuid.uuid4().hex}.wav"
        sf.write(path, audio, SAMPLE_RATE, subtype="PCM_16")
        # Bound storage while retaining recent browser downloads.
        for old in sorted(generated.glob("*.wav"), key=lambda p: p.stat().st_mtime)[
            :-100
        ]:
            old.unlink(missing_ok=True)
        return str(path), (
            f"{audio.size / SAMPLE_RATE:.2f} seconds of audio · "
            f"{time.perf_counter() - started:.2f} seconds including text processing and file writing"
        )

    with gr.Blocks(
        title="Kokoro listening room", theme=gr.themes.Soft(), analytics_enabled=False
    ) as demo:
        gr.Markdown(
            "# Kokoro listening room\nFive fresh samples. Play the optimized "
            "and eager versions of the same text to compare clarity, pronunciation, and prosody."
        )
        gr.Markdown(
            f"**Five-passage check:** WER {100 * summary['eager_wer']:.2f}% eager → "
            f"{100 * summary['triton_wer']:.2f}% optimized; CER "
            f"{100 * summary['eager_cer']:.2f}% → {100 * summary['triton_cer']:.2f}%. "
            f"DNSMOS OVRL {summary['eager_dnsmos']['ovrl']:.3f} → "
            f"{summary['triton_dnsmos']['ovrl']:.3f}. "
            f"Combined quality gate: **{'PASS' if summary['passed'] else 'FAIL'}**.\n\n"
            "ASR and signal checks help identify missing words, clipping, and silence. "
            "DNSMOS is a predicted quality proxy; these checks do not replace listening. "
            "Previews preserve the original gain and sample rate."
        )
        with gr.Tab("Five samples"):
            for number, case in enumerate(cases, 1):
                row = records[case["id"]]
                gr.Markdown(
                    f"### {number}. {case['title']}\n{case['text']}\n\nVoice: `{case['voice']}`"
                )
                with gr.Row():
                    gr.Audio(
                        str(previews / f"{case['id']}-served.wav"),
                        label=f"{number}. Optimized · TensorRT + Triton",
                        interactive=False,
                    )
                    gr.Audio(
                        str(previews / f"{case['id']}-eager.wav"),
                        label=f"{number}. Eager · PyTorch",
                        interactive=False,
                    )
                with gr.Accordion("Transcription and signal checks", open=False):
                    gr.Markdown(
                        f"**Optimized ASR:** {row['triton']['transcript']}\n\n"
                        f"**Eager ASR:** {row['eager']['transcript']}\n\n"
                        f"Duration: {row['triton']['seconds']:.2f}s optimized / "
                        f"{row['eager']['seconds']:.2f}s eager. "
                        f"Clipped samples: {100 * row['triton']['clipped_sample_fraction']:.3f}% / "
                        f"{100 * row['eager']['clipped_sample_fraction']:.3f}%."
                    )
        with gr.Tab("Try your own text"):
            text = gr.Textbox(
                label="Text",
                lines=4,
                max_lines=10,
                value="Hello! This is Kokoro running with TensorRT and Triton.",
            )
            with gr.Row():
                voice = gr.Dropdown(
                    ["af_heart", "am_michael"], value="af_heart", label="Voice"
                )
                speed = gr.Slider(0.7, 1.3, value=1.0, step=0.05, label="Speed")
            button = gr.Button("Generate speech", variant="primary")
            output = gr.Audio(label="Generated speech", interactive=False)
            status = gr.Textbox(label="Generation", interactive=False)
            button.click(
                generate,
                [text, voice, speed],
                [output, status],
                api_name="generate",
                concurrency_limit=1,
            )
    demo.queue(max_size=12, default_concurrency_limit=1).launch(
        server_name="0.0.0.0",
        server_port=port,
        share=False,
        allowed_paths=[str(previews), str(generated)],
        show_error=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "serve"))
    parser.add_argument("--directory", type=Path, default=Path("/data/listening"))
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--url", default="localhost:8001")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.directory, args.corpus, args.url)
    else:
        serve(args.directory, args.url, args.port)


if __name__ == "__main__":
    main()
