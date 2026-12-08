"""Signal checks and pinned DNSMOS P.835 estimates (not human MOS)."""

import hashlib
import os
from pathlib import Path
import urllib.request

import numpy as np

DNSMOS_REVISION = "785ab12275d5cf9341c5e946b0eee9f8825ece3b"
DNSMOS_SHA256 = "269fbebdb513aa23cddfbb593542ecc540284a91849ac50516870e1ac78f6edd"
DNSMOS_URL = (
    "https://raw.githubusercontent.com/microsoft/DNS-Challenge/"
    + DNSMOS_REVISION
    + "/DNSMOS/DNSMOS/sig_bak_ovr.onnx"
)


def signal_metrics(audio, rate):
    audio = np.asarray(audio)
    if audio.ndim != 1 or not audio.size or not np.isfinite(audio).all():
        raise ValueError("Expected finite, nonempty mono audio")
    if rate <= 0:
        raise ValueError("Sample rate must be positive")
    rms = float(np.sqrt(np.mean(audio.astype(np.float64) ** 2)))
    frame = max(1, round(rate * 0.02))
    frames = np.array_split(audio, np.arange(frame, audio.size, frame))
    silent = [
        float(np.sqrt(np.mean(x.astype(np.float64) ** 2))) < 10**-2.5 for x in frames
    ]
    return {
        "seconds": audio.size / rate,
        "peak": float(np.max(np.abs(audio))),
        "rms": rms,
        "rms_dbfs": float(20 * np.log10(max(rms, 1e-12))),
        "dc_offset": float(np.mean(audio)),
        "clipped_sample_fraction": float(np.mean(np.abs(audio) >= 1.0)),
        "silent_frame_fraction": float(np.mean(silent)),
        "all_finite": True,
        "sample_rate": rate,
    }


class DNSMOS:
    def __init__(self):
        import onnxruntime as ort

        cache = Path(os.getenv("KOKORO_DATA_DIR", "/data")) / "quality-models"
        cache.mkdir(parents=True, exist_ok=True)
        model = cache / "dnsmos-p835.onnx"
        if (
            not model.exists()
            or hashlib.sha256(model.read_bytes()).hexdigest() != DNSMOS_SHA256
        ):
            with urllib.request.urlopen(DNSMOS_URL, timeout=60) as response:
                data = response.read()
            if hashlib.sha256(data).hexdigest() != DNSMOS_SHA256:
                raise ValueError("DNSMOS model checksum mismatch")
            temporary = model.with_suffix(".tmp")
            temporary.write_bytes(data)
            temporary.replace(model)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(model), options, providers=["CPUExecutionProvider"]
        )

    def score(self, audio, rate):
        signal_metrics(audio, rate)
        import librosa

        audio = librosa.resample(
            np.asarray(audio, dtype=np.float32), orig_sr=rate, target_sr=16000
        )
        size = int(9.01 * 16000)
        while audio.size < size:
            audio = np.concatenate([audio, audio])
        hops = int(np.floor(audio.size / 16000) - 9.01) + 1
        raw, calibrated = [], []
        for index in range(hops):
            clip = audio[index * 16000 : index * 16000 + size]
            if clip.size != size:
                continue
            values = self.session.run(None, {"input_1": clip[None].astype(np.float32)})[
                0
            ][0]
            raw.append(values)
            calibrated.append(
                [
                    np.polyval([-0.08397278, 1.22083953, 0.0052439], values[0]),
                    np.polyval([-0.13166888, 1.60915514, -0.39604546], values[1]),
                    np.polyval([-0.06766283, 1.11546468, 0.04602535], values[2]),
                ]
            )
        if not raw or not np.isfinite(calibrated).all():
            raise ValueError("DNSMOS produced no finite scores")
        means = np.mean(calibrated, axis=0)
        return {
            "sig": float(means[0]),
            "bak": float(means[1]),
            "ovrl": float(means[2]),
            "windows": len(raw),
        }
