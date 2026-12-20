"""Remote GPU worker uploaded to Google Colab for Colab Voice Studio.

Supports mainstream open-source voice models across all 3 core modalities:
1. ASR (Speech-to-Text): Whisper Large v3 Turbo / v3, Faster-Whisper (CTranslate2 + Silero VAD),
   SenseVoice-Small (FunASR emotion & event tags), NVIDIA Parakeet-TDT-0.6B-v2, Qwen3-ASR 1.7B, custom HF ASR.
2. TTS & Zero-Shot Voice Cloning: Kokoro-82M, Qwen3-TTS 1.7B (CustomVoice, VoiceDesign, Base Voice Clone),
   Chatterbox (emotion exaggeration & cloning), F5-TTS (EN/ZH flow-matching cloning), Suno Bark, custom HF TTS.
3. Speech-to-Speech (S2S): Qwen2.5-Omni 3B & 7B (end-to-end Thinker-Talker), Modular Cascade S2S
   (Whisper -> Qwen2.5-Instruct -> Kokoro/Qwen3-TTS with optional voice cloning).

Designed to be completely self-contained (zero package imports from local machine).
"""

from __future__ import annotations

import builtins
import gc
import importlib
import importlib.metadata
import importlib.util
import inspect
import json
import math
import os
import random
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import urllib.parse
import urllib.request
import wave
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

RESULT_SENTINEL = "__COLAB_VOICE_STUDIO_RESULT_JSON__:"

BASE_AUDIO_PIP_DEPS = [
    "transformers>=4.57.3,<5.0.0",
    "accelerate>=1.3.0",
    "huggingface-hub>=0.34.0,<1.0",
    "hf_xet>=1.0.0",
    "soundfile>=0.12.1",
    "librosa>=0.10.2",
    "scipy>=1.11.0",
    "sentencepiece>=0.2.0",
    "protobuf>=7.36.1",
]

MODEL_SPECS: Dict[str, Dict[str, Any]] = {
    # ASR
    "whisper-large-v3-turbo": {"task": "asr", "backend": "transformers_asr", "repo_id": "openai/whisper-large-v3-turbo"},
    "whisper-large-v3": {"task": "asr", "backend": "transformers_asr", "repo_id": "openai/whisper-large-v3"},
    "faster-whisper-large-v3-turbo": {
        "task": "asr",
        "backend": "faster_whisper",
        "repo_id": "deepdml/faster-whisper-large-v3-turbo-ct2",
    },
    "sensevoice-small": {"task": "asr", "backend": "funasr", "repo_id": "FunAudioLLM/SenseVoiceSmall"},
    "parakeet-tdt-0.6b-v2": {"task": "asr", "backend": "nemo_asr", "repo_id": "nvidia/parakeet-tdt-0.6b-v2"},
    "qwen3-asr-1.7b": {"task": "asr", "backend": "qwen_asr", "repo_id": "Qwen/Qwen3-ASR-1.7B"},
    "custom-asr": {"task": "asr", "backend": "transformers_asr", "repo_id": ""},
    # TTS
    "kokoro-82m": {"task": "tts", "backend": "kokoro", "repo_id": "hexgrad/Kokoro-82M", "default_voice": "af_heart"},
    "qwen3-tts-custom": {
        "task": "tts",
        "backend": "qwen_tts",
        "mode": "custom",
        "repo_id": "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
        "default_voice": "Vivian",
    },
    "qwen3-tts-design": {
        "task": "tts",
        "backend": "qwen_tts",
        "mode": "design",
        "repo_id": "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
    },
    "qwen3-tts-clone": {
        "task": "tts",
        "backend": "qwen_tts",
        "mode": "clone",
        "repo_id": "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
    },
    "chatterbox": {"task": "tts", "backend": "chatterbox", "repo_id": "ResembleAI/chatterbox"},
    "f5-tts": {"task": "tts", "backend": "f5_tts", "repo_id": "SWivid/F5-TTS"},
    "bark": {"task": "tts", "backend": "transformers_bark", "repo_id": "suno/bark", "default_voice": "v2/en_speaker_6"},
    "custom-tts": {"task": "tts", "backend": "transformers_tts", "repo_id": ""},
    # S2S
    "qwen2.5-omni-3b": {
        "task": "s2s",
        "backend": "qwen_omni",
        "repo_id": "Qwen/Qwen2.5-Omni-3B",
        "default_voice": "Chelsie",
    },
    "qwen2.5-omni-7b": {
        "task": "s2s",
        "backend": "qwen_omni",
        "repo_id": "Qwen/Qwen2.5-Omni-7B",
        "default_voice": "Chelsie",
        "heavy": True,
    },
    "cascade-s2s": {
        "task": "s2s",
        "backend": "cascade_s2s",
        "repo_id": "Qwen/Qwen2.5-3B-Instruct",
        "default_voice": "af_heart",
    },
    "custom-s2s": {"task": "s2s", "backend": "qwen_omni", "repo_id": ""},
    "demo": {"task": "all", "backend": "demo", "repo_id": "builtin/demo"},
}

KOKORO_LANG_MAP = {
    "a": "a", "en": "a", "en-us": "a", "us": "a", "english": "a",
    "b": "b", "en-gb": "b", "uk": "b", "british": "b",
    "z": "z", "zh": "z", "zh-cn": "z", "chinese": "z", "mandarin": "z",
    "j": "j", "ja": "j", "jp": "j", "japanese": "j",
    "e": "e", "es": "e", "spanish": "e",
    "f": "f", "fr": "f", "french": "f",
    "h": "h", "hi": "h", "hindi": "h",
    "i": "i", "it": "i", "italian": "i",
    "p": "p", "pt": "p", "pt-br": "p", "portuguese": "p",
}


class _Heartbeat:
    def __init__(self, label: str, interval_sec: float = 20.0) -> None:
        self.label = label
        self.interval_sec = interval_sec
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._t0 = 0.0

    def __enter__(self) -> "_Heartbeat":
        self._t0 = time.time()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def _run(self) -> None:
        while not self._stop.wait(self.interval_sec):
            print(f"[voice-worker] {self.label} in progress... ({int(time.time() - self._t0)}s)", flush=True)

    def __exit__(self, *exc: Any) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=1.0)


def _get_cache() -> Dict[str, Any]:
    cache = getattr(builtins, "__colab_voice_studio_cache__", None)
    if cache is None:
        cache = {}
        setattr(builtins, "__colab_voice_studio_cache__", cache)
    return cache


def clear_model_cache() -> None:
    cache = _get_cache()
    cache.clear()
    gc.collect()
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _snapshot_core_versions() -> Dict[str, Optional[str]]:
    out: Dict[str, Optional[str]] = {}
    for pkg in ("torch", "torchaudio", "torchvision", "transformers", "accelerate", "huggingface_hub", "tokenizers", "safetensors"):
        try:
            out[pkg] = importlib.metadata.version(pkg)
        except Exception:
            out[pkg] = None
    return out


def _pip_install(packages: List[str], *, no_deps: bool = False, keep_core: bool = True) -> None:
    before = _snapshot_core_versions()
    uv_bin = shutil.which("uv")
    constraints_path: Optional[str] = None
    extra_flags: List[str] = []
    if no_deps:
        extra_flags.append("--no-deps")
    elif keep_core:
        lines: List[str] = []
        for core_pkg in ("torch", "torchaudio", "torchvision"):
            if before.get(core_pkg):
                lines.append(f"{core_pkg}=={before[core_pkg]}")
        lines.append("transformers>=4.57.3,<5.0.0")
        lines.append("huggingface-hub>=0.34.0,<1.0")
        if lines:
            fd, constraints_path = tempfile.mkstemp(prefix="voice_constraints_", suffix=".txt")
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write("\n".join(lines) + "\n")
            extra_flags.extend(["-c", constraints_path])

    print(f"[voice-worker] Installing packages: {' '.join(packages)}{' (--no-deps)' if no_deps else ''}", flush=True)
    try:
        with _Heartbeat("installing packages", interval_sec=15.0):
            if uv_bin:
                cmd = [uv_bin, "pip", "install", "--python", sys.executable, "--quiet"] + extra_flags + packages
            else:
                cmd = [sys.executable, "-m", "pip", "install", "-q"] + extra_flags + packages
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0 and constraints_path and not no_deps:
                # Retry without constraints if a package has an unavoidable transitive pin
                plain_cmd = (
                    [uv_bin, "pip", "install", "--python", sys.executable, "--quiet"] + packages
                    if uv_bin
                    else [sys.executable, "-m", "pip", "install", "-q"] + packages
                )
                proc = subprocess.run(plain_cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0 and uv_bin:
                pip_cmd = [sys.executable, "-m", "pip", "install", "-q"] + (["--no-deps"] if no_deps else []) + packages
                proc = subprocess.run(pip_cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"Package installation failed:\n{proc.stderr[-1500:]}")
    finally:
        if constraints_path:
            try:
                os.unlink(constraints_path)
            except OSError:
                pass

    importlib.invalidate_caches()
    after = _snapshot_core_versions()
    changed = [k for k in ("transformers", "accelerate", "huggingface_hub") if before.get(k) != after.get(k)]
    if changed:
        print(f"[voice-worker] Core packages updated ({', '.join(changed)}); refreshing in-process modules...", flush=True)
        # Never purge Rust PyO3 extensions (safetensors, tokenizers) as PyO3 cannot re-init in-process
        _purge_modules(("transformers", "accelerate", "huggingface_hub", "peft"))


def _apt_install(packages: List[str]) -> None:
    if shutil.which("apt-get") is None:
        return
    subprocess.run(["apt-get", "update", "-qq"], capture_output=True, check=False)
    subprocess.run(["apt-get", "install", "-y", "-qq"] + packages, capture_output=True, check=False)


def _purge_modules(prefixes: Tuple[str, ...]) -> None:
    for name in list(sys.modules.keys()):
        if any(name == p or name.startswith(p + ".") for p in prefixes):
            sys.modules.pop(name, None)
    importlib.invalidate_caches()


def _parse_ver(ver_str: str) -> Tuple[int, ...]:
    out: List[int] = []
    for part in ver_str.split(".")[:3]:
        digits = "".join(c for c in part if c.isdigit())
        out.append(int(digits) if digits else 0)
    return tuple(out)


def _ensure_base_deps(*, need_bnb: bool = False) -> None:
    state = getattr(builtins, "__colab_voice_deps_state__", None)
    if state is None:
        state = {"base": False, "bnb": False}
        setattr(builtins, "__colab_voice_deps_state__", state)

    if not state["base"]:
        missing = any(
            importlib.util.find_spec(pkg) is None
            for pkg in ("transformers", "accelerate", "soundfile", "librosa", "scipy", "sentencepiece", "google.protobuf")
        )
        if not missing:
            try:
                if _parse_ver(importlib.metadata.version("protobuf")) < (7, 36, 1):
                    missing = True
                tf_ver = _parse_ver(importlib.metadata.version("transformers"))
                if tf_ver < (4, 57, 3) or tf_ver >= (5, 0, 0):
                    missing = True
            except Exception:
                pass
        if missing:
            _pip_install(BASE_AUDIO_PIP_DEPS, keep_core=True)
            _purge_modules(("transformers", "accelerate", "huggingface_hub", "google.protobuf", "sentencepiece"))
        state["base"] = True

    if need_bnb and not state["bnb"]:
        if importlib.util.find_spec("bitsandbytes") is None:
            _pip_install(["bitsandbytes>=0.45.0"])
            _purge_modules(("bitsandbytes", "transformers"))
        state["bnb"] = True


def _prune_orphaned_hf_blobs(hub_dir: Path) -> None:
    """Reclaim unreferenced blobs in huggingface_hub >= 1.x shared hub/blobs/ cache."""
    shared_blobs = hub_dir / "blobs"
    if not shared_blobs.is_dir():
        return
    referenced: set[str] = set()
    for repo_dir in hub_dir.glob("models--*"):
        if not repo_dir.is_dir():
            continue
        for root, _dirs, files in os.walk(repo_dir):
            for fn in files:
                p = os.path.join(root, fn)
                try:
                    if os.path.islink(p):
                        referenced.add(os.path.realpath(p))
                except Exception:
                    continue
    for root, _dirs, files in os.walk(shared_blobs):
        for fn in files:
            fp = os.path.join(root, fn)
            try:
                if os.path.realpath(fp) not in referenced:
                    os.unlink(fp)
            except Exception:
                continue


def _ensure_disk_headroom(min_free_gb: float = 40.0, keep_substr: str = "") -> None:
    target = "/content" if os.path.isdir("/content") else "."
    try:
        free_gb = shutil.disk_usage(target).free / (1024**3)
    except Exception:
        return
    if free_gb >= min_free_gb:
        return
    hub_dir = Path(os.environ.get("HF_HUB_CACHE") or (Path.home() / ".cache" / "huggingface" / "hub"))
    if not hub_dir.is_dir():
        return
    candidates = [
        p for p in hub_dir.glob("models--*")
        if not (keep_substr and keep_substr.lower() in p.name.lower())
    ]
    candidates.sort(key=lambda p: p.stat().st_mtime)
    for victim in candidates:
        try:
            print(f"[voice-worker] Low disk ({free_gb:.1f} GB < {min_free_gb:.0f} GB); pruning {victim}", flush=True)
            shutil.rmtree(victim, ignore_errors=True)
            _prune_orphaned_hf_blobs(hub_dir)
            free_gb = shutil.disk_usage(target).free / (1024**3)
            if free_gb >= min_free_gb:
                break
        except Exception:
            continue
    if free_gb < min_free_gb:
        _prune_orphaned_hf_blobs(hub_dir)
        xet_dir = hub_dir.parent / "xet"
        if xet_dir.is_dir():
            shutil.rmtree(xet_dir, ignore_errors=True)


def probe_runtime() -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "python_version": sys.version.split()[0],
        "platform": sys.platform,
        "cwd": os.getcwd(),
        "cuda_available": False,
        "gpu_name": None,
        "gpu_vram_gb": None,
        "gpu_cc": None,
        "bf16_supported": False,
        "system_ram_gb": None,
        "disk_free_gb": None,
        "ffmpeg_available": bool(shutil.which("ffmpeg")),
        "cached_models": list(_get_cache().keys()),
    }
    try:
        du = shutil.disk_usage("/content" if os.path.exists("/content") else ".")
        info["disk_free_gb"] = round(du.free / (1024**3), 2)
    except Exception:
        pass
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    info["system_ram_gb"] = round(int(line.split()[1]) / (1024**2), 2)
                    break
    except Exception:
        pass
    try:
        import torch  # type: ignore

        info["torch_version"] = getattr(torch, "__version__", None)
        if torch.cuda.is_available():
            info["cuda_available"] = True
            props = torch.cuda.get_device_properties(0)
            info["gpu_name"] = props.name
            info["gpu_vram_gb"] = round(props.total_memory / (1024**3), 2)
            info["gpu_cc"] = f"{props.major}.{props.minor}"
            info["bf16_supported"] = bool(torch.cuda.is_bf16_supported())
    except Exception:
        pass
    return info


def _resolve_dtype(dtype_arg: str, rt: Dict[str, Any]):
    import torch  # type: ignore

    choice = (dtype_arg or "auto").strip().lower()
    if choice == "bfloat16":
        return torch.bfloat16, "bfloat16"
    if choice == "float16":
        return torch.float16, "float16"
    if choice == "float32":
        return torch.float32, "float32"
    if not rt.get("cuda_available"):
        return torch.float32, "float32"
    if rt.get("bf16_supported"):
        return torch.bfloat16, "bfloat16"
    return torch.float16, "float16"


def _set_seed(seed: Optional[int]) -> int:
    s = int(seed) if seed is not None else random.randint(1, 2**31 - 1)
    random.seed(s)
    try:
        import numpy as np  # type: ignore

        np.random.seed(s % (2**32 - 1))
    except Exception:
        pass
    try:
        import torch  # type: ignore

        torch.manual_seed(s)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(s)
    except Exception:
        pass
    return s


def _ensure_mono_wav_16k(src_path: str, target_sr: int = 16000) -> str:
    """Convert any audio or video input (mp4/mp3/m4a/flac/ogg/wav) into clean PCM WAV."""
    ffmpeg = shutil.which("ffmpeg")
    out_wav = os.path.join(tempfile.gettempdir(), f"voice_in_{os.getpid()}_{random.randint(1000,9999)}.wav")
    if ffmpeg:
        cmd = [
            ffmpeg, "-y", "-v", "error", "-i", src_path,
            "-vn", "-ac", "1", "-ar", str(target_sr), "-sample_fmt", "s16", out_wav,
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode == 0 and os.path.isfile(out_wav) and os.path.getsize(out_wav) > 44:
            return out_wav
    return src_path


def _save_audio(waveform: Any, sample_rate: int, output_path: str, output_format: Optional[str] = None) -> Tuple[str, float]:
    """Write numpy/torch audio waveform to wav/mp3/flac/ogg and return (path, duration_sec)."""
    import numpy as np  # type: ignore

    if hasattr(waveform, "detach"):
        arr = waveform.detach().cpu().float().numpy()
    else:
        arr = np.asarray(waveform, dtype=np.float32)
    arr = np.squeeze(arr)
    if arr.ndim == 2 and arr.shape[0] <= 2 and arr.shape[1] > arr.shape[0]:
        arr = arr.T
    arr = np.clip(arr, -1.0, 1.0)
    duration = round(float(arr.shape[0]) / max(1, int(sample_rate)), 3)

    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    ext = (f".{output_format.strip().lower().lstrip('.')}" if output_format else out_p.suffix.lower()) or ".wav"
    if not out_p.suffix:
        out_p = out_p.with_suffix(ext)

    tmp_wav = out_p if ext == ".wav" else out_p.with_suffix(".tmp_encode.wav")
    try:
        import soundfile as sf  # type: ignore

        sf.write(str(tmp_wav), arr, int(sample_rate))
    except Exception:
        # Pure stdlib PCM16 WAV fallback
        pcm = (arr * 32767.0).astype("<i2")
        with wave.open(str(tmp_wav), "wb") as wf:
            wf.setnchannels(1 if pcm.ndim == 1 else pcm.shape[1])
            wf.setsampwidth(2)
            wf.setframerate(int(sample_rate))
            wf.writeframes(pcm.tobytes())

    if ext != ".wav":
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg:
            codec_args = {
                ".mp3": ["-c:a", "libmp3lame", "-q:a", "2"],
                ".flac": ["-c:a", "flac"],
                ".ogg": ["-c:a", "libvorbis", "-q:a", "5"],
            }.get(ext, [])
            proc = subprocess.run(
                [ffmpeg, "-y", "-v", "error", "-i", str(tmp_wav)] + codec_args + [str(out_p)],
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode == 0 and out_p.is_file():
                try:
                    tmp_wav.unlink()
                except OSError:
                    pass
                return str(out_p), duration
        # Fallback to keeping WAV if ffmpeg unavailable
        out_p = out_p.with_suffix(".wav")
        shutil.move(str(tmp_wav), str(out_p))

    return str(out_p), duration


def _fmt_srt_time(sec: float) -> str:
    ms = max(0, int(round(float(sec) * 1000)))
    h, rem = divmod(ms, 3600000)
    m, rem = divmod(rem, 60000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _fmt_vtt_time(sec: float) -> str:
    return _fmt_srt_time(sec).replace(",", ".")


def _write_transcript_file(
    output_path: str,
    fmt: str,
    text: str,
    language: Optional[str],
    segments: List[Dict[str, Any]],
) -> str:
    p = Path(output_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    f = (fmt or "json").strip().lower()
    if f == "txt":
        p.write_text(text.strip() + "\n", encoding="utf-8")
    elif f == "srt":
        lines: List[str] = []
        segs = segments or [{"start": 0.0, "end": 5.0, "text": text.strip()}]
        for idx, seg in enumerate(segs, 1):
            st = float(seg.get("start") or 0.0)
            en = float(seg.get("end") or (st + 3.0))
            lines.append(f"{idx}\n{_fmt_srt_time(st)} --> {_fmt_srt_time(en)}\n{str(seg.get('text', '')).strip()}\n")
        p.write_text("\n".join(lines), encoding="utf-8")
    elif f == "vtt":
        lines = ["WEBVTT\n"]
        segs = segments or [{"start": 0.0, "end": 5.0, "text": text.strip()}]
        for seg in segs:
            st = float(seg.get("start") or 0.0)
            en = float(seg.get("end") or (st + 3.0))
            lines.append(f"{_fmt_vtt_time(st)} --> {_fmt_vtt_time(en)}\n{str(seg.get('text', '')).strip()}\n")
        p.write_text("\n".join(lines), encoding="utf-8")
    else:
        payload = {"text": text, "language": language, "segments": segments}
        p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return str(p)


def _write_sine_wav(path: str, duration_sec: float = 1.5, freq_hz: float = 440.0, sr: int = 24000) -> Tuple[str, float]:
    out_p = Path(path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    n = max(1, int(duration_sec * sr))
    frames = bytearray()
    for i in range(n):
        env = min(1.0, i / 400.0, (n - i) / 400.0)
        val = int(12000 * env * math.sin(2.0 * math.pi * freq_hz * i / sr))
        frames.extend(struct.pack("<h", val))
    with wave.open(str(out_p), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(bytes(frames))
    return str(out_p), round(n / sr, 3)


def _filter_kwargs(fn: Any, candidate: Dict[str, Any]) -> Dict[str, Any]:
    sig = inspect.signature(fn)
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return {k: v for k, v in candidate.items() if v is not None}
    allowed = set(sig.parameters.keys())
    return {k: v for k, v in candidate.items() if k in allowed and v is not None}


# =============================================================================
# ASR Backends
# =============================================================================
def _run_asr(job: Dict[str, Any], rt: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.time()
    model_key = str(job.get("model") or "whisper-large-v3-turbo")
    spec = MODEL_SPECS[model_key]
    params = dict(job.get("params") or {})
    audio_path = str(job["audio_path"])
    output_path = str(job["output_path"])
    output_format = str(params.get("output_format") or "json").lower()
    reload_model = bool(job.get("reload_model", False))

    if spec["backend"] == "demo":
        txt = f"[DEMO ASR] Simulated transcript for {os.path.basename(audio_path)}."
        segs = [{"start": 0.0, "end": 2.0, "text": txt}]
        out_file = _write_transcript_file(output_path, output_format, txt, "en", segs)
        return {
            "ok": True, "model": "demo", "text": txt, "language": "en", "segments": segs,
            "output_path": out_file, "cache_hit": True, "elapsed_seconds": round(time.time() - t0, 3),
            "runtime": rt, "metadata": {"backend": "demo"},
        }

    wav_16k = _ensure_mono_wav_16k(audio_path, target_sr=16000)
    backend = spec["backend"]
    repo_id = str(params.get("model_id") or spec["repo_id"]).strip()
    if not repo_id:
        raise ValueError("`model_id` is required when using `custom-asr`.")

    _ensure_base_deps()
    _ensure_disk_headroom(min_free_gb=35.0, keep_substr=repo_id.replace("/", "--"))

    cache = _get_cache()
    cache_key = f"asr|{model_key}|{repo_id}|{params.get('dtype', 'auto')}"
    cache_hit = (not reload_model) and (cache_key in cache)
    if not cache_hit:
        clear_model_cache()

    text = ""
    language = params.get("language")
    segments: List[Dict[str, Any]] = []
    meta: Dict[str, Any] = {"backend": backend, "repo_id": repo_id}

    if backend == "transformers_asr":
        import torch  # type: ignore
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline  # type: ignore

        torch_dtype, dtype_label = _resolve_dtype(str(params.get("dtype") or "auto"), rt)
        device = "cuda:0" if rt.get("cuda_available") else "cpu"
        tok = os.environ.get("HF_TOKEN") or None

        if cache_hit:
            asr_pipe = cache[cache_key]
        else:
            with _Heartbeat(f"loading {model_key}"):
                kw: Dict[str, Any] = {"torch_dtype": torch_dtype, "low_cpu_mem_usage": True}
                if tok:
                    kw["token"] = tok
                model = AutoModelForSpeechSeq2Seq.from_pretrained(repo_id, **kw).to(device)
                proc = AutoProcessor.from_pretrained(repo_id, **({"token": tok} if tok else {}))
                asr_pipe = pipeline(
                    "automatic-speech-recognition",
                    model=model,
                    tokenizer=proc.tokenizer,
                    feature_extractor=proc.feature_extractor,
                    torch_dtype=torch_dtype,
                    device=device,
                )
                cache[cache_key] = asr_pipe

        ts_mode = str(params.get("timestamps") or "segment").lower()
        ret_ts: Any = "word" if ts_mode == "word" else (True if ts_mode == "segment" else False)
        gen_kw: Dict[str, Any] = {}
        if params.get("language") and str(params["language"]).lower() != "auto":
            gen_kw["language"] = str(params["language"])
        if params.get("task"):
            gen_kw["task"] = str(params["task"])
        if params.get("temperature") is not None:
            gen_kw["temperature"] = float(params["temperature"])
        if params.get("beam_size") is not None:
            gen_kw["num_beams"] = int(params["beam_size"])

        pipe_kw: Dict[str, Any] = {
            "return_timestamps": ret_ts,
            "chunk_length_s": int(params.get("chunk_length_s") or 30),
            "batch_size": int(params.get("batch_size") or 8),
        }
        if gen_kw:
            pipe_kw["generate_kwargs"] = gen_kw
        if isinstance(params.get("extra_params"), dict):
            pipe_kw.update(params["extra_params"])

        with _Heartbeat(f"transcribing with {model_key}"):
            res = asr_pipe(wav_16k, **pipe_kw)

        text = str(res.get("text") or "").strip()
        for ch in res.get("chunks") or []:
            ts = ch.get("timestamp") or (None, None)
            segments.append({
                "start": ts[0] if isinstance(ts, (list, tuple)) and len(ts) > 0 else None,
                "end": ts[1] if isinstance(ts, (list, tuple)) and len(ts) > 1 else None,
                "text": str(ch.get("text") or "").strip(),
            })
        meta["dtype"] = dtype_label

    elif backend == "faster_whisper":
        if importlib.util.find_spec("faster_whisper") is None:
            _pip_install(["faster-whisper>=1.1.0"])
        from faster_whisper import WhisperModel  # type: ignore

        device = "cuda" if rt.get("cuda_available") else "cpu"
        compute_type = str(params.get("compute_type") or ("float16" if device == "cuda" else "int8"))
        if cache_hit:
            fw_model = cache[cache_key]
        else:
            with _Heartbeat(f"loading {model_key}"):
                fw_model = WhisperModel(repo_id, device=device, compute_type=compute_type)
                cache[cache_key] = fw_model

        ts_mode = str(params.get("timestamps") or "segment").lower()
        fw_kw: Dict[str, Any] = {
            "task": str(params.get("task") or "transcribe"),
            "beam_size": int(params.get("beam_size") or 5),
            "vad_filter": bool(params.get("vad_filter", True)),
            "word_timestamps": ts_mode == "word",
        }
        if params.get("language") and str(params["language"]).lower() != "auto":
            fw_kw["language"] = str(params["language"])
        if params.get("initial_prompt"):
            fw_kw["initial_prompt"] = str(params["initial_prompt"])
        if params.get("temperature") is not None:
            fw_kw["temperature"] = float(params["temperature"])
        if isinstance(params.get("extra_params"), dict):
            fw_kw.update(params["extra_params"])

        import librosa  # type: ignore
        import numpy as np  # type: ignore

        with _Heartbeat(f"transcribing with {model_key}"):
            # Pass decoded float32 PCM directly to bypass PyAV>=15 `av.open(metadata_errors=...)` breakage
            audio_f32, _ = librosa.load(wav_16k, sr=16000, mono=True)
            audio_f32 = np.asarray(audio_f32, dtype=np.float32)
            seg_iter, info = fw_model.transcribe(audio_f32, **fw_kw)
            parts: List[str] = []
            for seg in seg_iter:
                seg_dict: Dict[str, Any] = {
                    "start": round(float(seg.start), 3),
                    "end": round(float(seg.end), 3),
                    "text": seg.text.strip(),
                }
                if ts_mode == "word" and getattr(seg, "words", None):
                    seg_dict["words"] = [
                        {"word": w.word, "start": round(float(w.start), 3), "end": round(float(w.end), 3)}
                        for w in seg.words
                    ]
                segments.append(seg_dict)
                parts.append(seg.text.strip())
        text = " ".join(parts).strip()
        language = getattr(info, "language", language)
        meta["language_probability"] = getattr(info, "language_probability", None)
        meta["compute_type"] = compute_type

    elif backend == "funasr":
        if importlib.util.find_spec("funasr") is None:
            _pip_install(["funasr>=1.1.0", "modelscope"])
        from funasr import AutoModel  # type: ignore
        from funasr.utils.postprocess_utils import rich_transcription_postprocess  # type: ignore

        device = "cuda:0" if rt.get("cuda_available") else "cpu"
        if cache_hit:
            sv_model = cache[cache_key]
        else:
            with _Heartbeat(f"loading {model_key}"):
                sv_model = AutoModel(
                    model=repo_id,
                    vad_model="fsmn-vad" if params.get("vad_filter", True) else None,
                    vad_kwargs={"max_single_segment_time": 30000},
                    hub="hf",
                    device=device,
                )
                cache[cache_key] = sv_model

        lang = str(params.get("language") or "auto")
        with _Heartbeat(f"transcribing with {model_key}"):
            res = sv_model.generate(
                input=wav_16k,
                cache={},
                language=lang,
                use_itn=bool(params.get("use_itn", True)),
                batch_size_s=int(params.get("batch_size_s") or 60),
                merge_vad=True,
                merge_length_s=15,
            )
        raw_text = str(res[0].get("text") or "") if res else ""
        text = rich_transcription_postprocess(raw_text).strip()
        meta["raw_rich_text"] = raw_text
        segments = [{"start": 0.0, "end": None, "text": text}]

    elif backend == "nemo_asr":
        if importlib.util.find_spec("nemo") is None:
            _pip_install(["nemo_toolkit[asr]"])
        import nemo.collections.asr as nemo_asr  # type: ignore

        if cache_hit:
            asr_model = cache[cache_key]
        else:
            with _Heartbeat(f"loading {model_key}"):
                asr_model = nemo_asr.models.ASRModel.from_pretrained(model_name=repo_id)
                if rt.get("cuda_available"):
                    asr_model = asr_model.cuda()
                cache[cache_key] = asr_model

        want_ts = str(params.get("timestamps") or "segment").lower() != "none"
        with _Heartbeat(f"transcribing with {model_key}"):
            out = asr_model.transcribe([wav_16k], timestamps=want_ts)
        first = out[0] if out else ""
        if hasattr(first, "text"):
            text = str(first.text).strip()
            ts_dict = getattr(first, "timestamp", None) or {}
            for seg in ts_dict.get("segment") or []:
                segments.append({
                    "start": seg.get("start"),
                    "end": seg.get("end"),
                    "text": seg.get("segment", ""),
                })
        else:
            text = str(first).strip()
        language = "en"

    elif backend == "qwen_asr":
        if importlib.util.find_spec("qwen_asr") is None:
            _pip_install(["nagisa", "soynlp", "qwen-omni-utils", "sox"], keep_core=True)
            _pip_install(["qwen-asr"], no_deps=True)
        import torch  # type: ignore
        from qwen_asr import Qwen3ASRModel  # type: ignore

        torch_dtype, dtype_label = _resolve_dtype(str(params.get("dtype") or "auto"), rt)
        if cache_hit:
            q_model = cache[cache_key]
        else:
            with _Heartbeat(f"loading {model_key}"):
                q_model = Qwen3ASRModel.from_pretrained(
                    repo_id,
                    dtype=torch_dtype,
                    device_map="cuda:0" if rt.get("cuda_available") else "cpu",
                )
                cache[cache_key] = q_model

        lang_arg = params.get("language")
        if lang_arg and str(lang_arg).lower() == "auto":
            lang_arg = None
        with _Heartbeat(f"transcribing with {model_key}"):
            res = q_model.transcribe(audio=wav_16k, language=lang_arg)
        if isinstance(res, list) and res:
            item = res[0]
            text = str(getattr(item, "text", None) or (item.get("text") if isinstance(item, dict) else item)).strip()
            language = getattr(item, "language", None) or (item.get("language") if isinstance(item, dict) else language)
        elif isinstance(res, dict):
            text = str(res.get("text") or "").strip()
            language = res.get("language") or language
        else:
            text = str(res).strip()
        meta["dtype"] = dtype_label

    else:
        raise ValueError(f"Unsupported ASR backend: {backend}")

    out_file = _write_transcript_file(output_path, output_format, text, language, segments)
    return {
        "ok": True,
        "model": model_key,
        "text": text,
        "language": language,
        "segments": segments,
        "output_path": out_file,
        "cache_hit": cache_hit,
        "elapsed_seconds": round(time.time() - t0, 3),
        "runtime": rt,
        "metadata": meta,
    }


# =============================================================================
# TTS & Zero-Shot Voice Cloning Backends
# =============================================================================
def _run_tts(job: Dict[str, Any], rt: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.time()
    model_key = str(job.get("model") or "kokoro-82m")
    spec = MODEL_SPECS[model_key]
    params = dict(job.get("params") or {})
    text = str(job["text"]).strip()
    ref_audio_path = job.get("ref_audio_path")
    output_path = str(job["output_path"])
    output_format = str(params.get("output_format") or "wav").lower()
    reload_model = bool(job.get("reload_model", False))
    seed = _set_seed(params.get("seed"))

    if spec["backend"] == "demo":
        out_f, dur = _write_sine_wav(output_path, duration_sec=1.5, freq_hz=440.0, sr=24000)
        return {
            "ok": True, "model": "demo", "output_path": out_f, "sample_rate": 24000,
            "duration_seconds": dur, "cache_hit": True, "elapsed_seconds": round(time.time() - t0, 3),
            "runtime": rt, "metadata": {"backend": "demo", "seed": seed},
        }

    backend = spec["backend"]
    repo_id = str(params.get("model_id") or spec["repo_id"]).strip()
    if not repo_id:
        raise ValueError("`model_id` is required when using `custom-tts`.")

    _ensure_base_deps()
    _ensure_disk_headroom(min_free_gb=35.0, keep_substr=repo_id.replace("/", "--"))

    cache = _get_cache()
    lang_raw = str(params.get("language") or "").strip().lower()
    cache_key = f"tts|{model_key}|{repo_id}|{lang_raw if backend == 'kokoro' else ''}"
    cache_hit = (not reload_model) and (cache_key in cache)
    if not cache_hit:
        clear_model_cache()

    import numpy as np  # type: ignore

    meta: Dict[str, Any] = {"backend": backend, "repo_id": repo_id, "seed": seed}
    sr = 24000
    wav_arr: Any = None

    if backend == "kokoro":
        if shutil.which("espeak-ng") is None:
            _apt_install(["espeak-ng"])
        if importlib.util.find_spec("kokoro") is None:
            _pip_install(["kokoro>=0.9.4", "misaki[en,zh]>=0.9.4", "soundfile"])
        from kokoro import KPipeline  # type: ignore

        voice = str(params.get("voice") or spec.get("default_voice") or "af_heart")
        lang_code = KOKORO_LANG_MAP.get(lang_raw, voice[0].lower() if voice and voice[0].lower() in "abefhijpz" else "a")
        speed = float(params.get("speed") or 1.0)
        if cache_hit:
            kpipe = cache[cache_key]
        else:
            with _Heartbeat(f"loading {model_key}"):
                kpipe = KPipeline(lang_code=lang_code, repo_id=repo_id)
                cache[cache_key] = kpipe

        chunks: List[Any] = []
        with _Heartbeat(f"synthesizing with {model_key}"):
            for _gs, _ps, audio in kpipe(text, voice=voice, speed=speed):
                if audio is not None:
                    chunks.append(audio.detach().cpu().numpy() if hasattr(audio, "detach") else np.asarray(audio))
        if not chunks:
            raise RuntimeError("Kokoro returned empty audio.")
        wav_arr = np.concatenate(chunks)
        sr = 24000
        meta.update({"voice": voice, "lang_code": lang_code, "speed": speed})

    elif backend == "qwen_tts":
        if importlib.util.find_spec("qwen_tts") is None:
            _pip_install(["sox", "onnxruntime", "einops"], keep_core=True)
            _pip_install(["qwen-tts"], no_deps=True)
        import torch  # type: ignore
        from qwen_tts import Qwen3TTSModel  # type: ignore

        torch_dtype, dtype_label = _resolve_dtype(str(params.get("dtype") or "auto"), rt)
        if cache_hit:
            qmodel = cache[cache_key]
        else:
            with _Heartbeat(f"loading {model_key}"):
                qmodel = Qwen3TTSModel.from_pretrained(
                    repo_id,
                    device_map="cuda:0" if rt.get("cuda_available") else "cpu",
                    dtype=torch_dtype,
                )
                cache[cache_key] = qmodel

        mode = spec.get("mode", "custom")
        language = str(params.get("language") or "Auto")
        instruct = str(params.get("instruct") or "").strip()
        extra = params.get("extra_params") if isinstance(params.get("extra_params"), dict) else {}

        with _Heartbeat(f"synthesizing with {model_key}"):
            if mode == "design":
                if not instruct:
                    instruct = "A warm, clear, expressive studio narrator voice with natural pacing."
                wavs, sr = qmodel.generate_voice_design(
                    text=text, language=language, instruct=instruct, **extra
                )
            elif mode == "clone":
                if not ref_audio_path:
                    raise ValueError("`ref_audio` is required for `qwen3-tts-clone` voice cloning.")
                ref_wav = _ensure_mono_wav_16k(str(ref_audio_path), target_sr=24000)
                clone_kw: Dict[str, Any] = {"text": text, "language": language, "ref_audio": ref_wav}
                if params.get("ref_text"):
                    clone_kw["ref_text"] = str(params["ref_text"])
                else:
                    clone_kw["x_vector_only_mode"] = True
                clone_kw.update(extra)
                wavs, sr = qmodel.generate_voice_clone(**clone_kw)
            else:
                speaker = str(params.get("voice") or spec.get("default_voice") or "Vivian")
                cv_kw: Dict[str, Any] = {"text": text, "language": language, "speaker": speaker}
                if instruct:
                    cv_kw["instruct"] = instruct
                cv_kw.update(extra)
                wavs, sr = qmodel.generate_custom_voice(**cv_kw)
        wav_arr = wavs[0]
        meta.update({"mode": mode, "language": language, "dtype": dtype_label})

    elif backend == "chatterbox":
        if importlib.util.find_spec("chatterbox") is None:
            _pip_install(
                [
                    "s3tokenizer",
                    "resemble-perth>=1.0.0",
                    "conformer==0.3.2",
                    "pykakasi",
                    "pyloudnorm",
                    "omegaconf",
                    "diffusers>=0.29.0,<0.37.0",
                    "spacy-pkuseg",
                ],
                keep_core=True,
            )
            _pip_install(["chatterbox-tts"], no_deps=True)
        from chatterbox.tts import ChatterboxTTS  # type: ignore

        device = "cuda" if rt.get("cuda_available") else "cpu"
        if cache_hit:
            cb = cache[cache_key]
        else:
            with _Heartbeat(f"loading {model_key}"):
                cb = ChatterboxTTS.from_pretrained(device=device)
                cache[cache_key] = cb

        gen_kw: Dict[str, Any] = {
            "exaggeration": float(params.get("exaggeration") if params.get("exaggeration") is not None else 0.5),
            "cfg_weight": float(params.get("cfg_weight") if params.get("cfg_weight") is not None else 0.5),
            "temperature": float(params.get("temperature") if params.get("temperature") is not None else 0.8),
        }
        if ref_audio_path:
            gen_kw["audio_prompt_path"] = _ensure_mono_wav_16k(str(ref_audio_path), target_sr=24000)
        with _Heartbeat(f"synthesizing with {model_key}"):
            wav_arr = cb.generate(text, **_filter_kwargs(cb.generate, gen_kw))
        sr = int(getattr(cb, "sr", 24000))
        meta.update(gen_kw)

    elif backend == "f5_tts":
        if importlib.util.find_spec("f5_tts") is None:
            _pip_install(["f5-tts"])
        from f5_tts.api import F5TTS  # type: ignore

        if not ref_audio_path:
            raise ValueError("`ref_audio` (a 3–12s voice sample) is required for `f5-tts` voice cloning.")
        ref_wav = _ensure_mono_wav_16k(str(ref_audio_path), target_sr=24000)
        if cache_hit:
            f5 = cache[cache_key]
        else:
            with _Heartbeat(f"loading {model_key}"):
                f5 = F5TTS(device="cuda" if rt.get("cuda_available") else "cpu")
                cache[cache_key] = f5

        infer_kw: Dict[str, Any] = {
            "ref_file": ref_wav,
            "ref_text": str(params.get("ref_text") or ""),
            "gen_text": text,
            "speed": float(params.get("speed") or 1.0),
            "nfe_step": int(params.get("nfe_step") or 32),
            "cfg_strength": float(params.get("cfg_weight") if params.get("cfg_weight") is not None else 2.0),
            "remove_silence": bool(params.get("remove_silence", False)),
            "seed": seed,
        }
        with _Heartbeat(f"synthesizing with {model_key}"):
            wav_arr, sr, _spec = f5.infer(**_filter_kwargs(f5.infer, infer_kw))
        meta.update({"speed": infer_kw["speed"], "nfe_step": infer_kw["nfe_step"]})

    elif backend == "transformers_bark":
        import torch  # type: ignore
        from transformers import AutoProcessor, BarkModel  # type: ignore

        device = "cuda" if rt.get("cuda_available") else "cpu"
        torch_dtype = torch.float16 if device == "cuda" else torch.float32
        voice = str(params.get("voice") or spec.get("default_voice") or "v2/en_speaker_6")
        if cache_hit:
            proc, bmodel = cache[cache_key]
        else:
            with _Heartbeat(f"loading {model_key}"):
                proc = AutoProcessor.from_pretrained(repo_id)
                bmodel = BarkModel.from_pretrained(repo_id, torch_dtype=torch_dtype).to(device)
                cache[cache_key] = (proc, bmodel)

        inputs = proc(text, voice_preset=voice).to(device)
        with _Heartbeat(f"synthesizing with {model_key}"), torch.inference_mode():
            audio_out = bmodel.generate(**inputs)
        wav_arr = audio_out[0]
        sr = int(getattr(bmodel.generation_config, "sample_rate", 24000))
        meta["voice"] = voice

    elif backend == "transformers_tts":
        from transformers import pipeline as hf_pipeline  # type: ignore

        device = 0 if rt.get("cuda_available") else -1
        if cache_hit:
            tpipe = cache[cache_key]
        else:
            with _Heartbeat(f"loading {repo_id}"):
                tpipe = hf_pipeline("text-to-speech", model=repo_id, device=device)
                cache[cache_key] = tpipe
        with _Heartbeat(f"synthesizing with {repo_id}"):
            out = tpipe(text)
        wav_arr = out["audio"]
        sr = int(out["sampling_rate"])

    else:
        raise ValueError(f"Unsupported TTS backend: {backend}")

    saved_path, dur = _save_audio(wav_arr, sr, output_path, output_format=output_format)
    return {
        "ok": True,
        "model": model_key,
        "output_path": saved_path,
        "sample_rate": int(sr),
        "duration_seconds": dur,
        "cache_hit": cache_hit,
        "elapsed_seconds": round(time.time() - t0, 3),
        "runtime": rt,
        "metadata": meta,
    }


# =============================================================================
# Speech-to-Speech (S2S) Backends
# =============================================================================
def _run_s2s(job: Dict[str, Any], rt: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.time()
    model_key = str(job.get("model") or "qwen2.5-omni-3b")
    spec = MODEL_SPECS[model_key]
    params = dict(job.get("params") or {})
    audio_path = job.get("audio_path")
    text_prompt = str(job.get("text_prompt") or "").strip()
    ref_audio_path = job.get("ref_audio_path")
    output_path = str(job["output_path"])
    output_format = str(params.get("output_format") or "wav").lower()
    reload_model = bool(job.get("reload_model", False))
    seed = _set_seed(params.get("seed"))

    if spec["backend"] == "demo":
        out_f, dur = _write_sine_wav(output_path, duration_sec=1.5, freq_hz=523.25, sr=24000)
        return {
            "ok": True, "model": "demo", "response_text": "[DEMO S2S] Simulated spoken reply.",
            "input_transcript": "[DEMO] Simulated input.", "output_path": out_f,
            "sample_rate": 24000, "duration_seconds": dur, "cache_hit": True,
            "elapsed_seconds": round(time.time() - t0, 3), "runtime": rt, "metadata": {"backend": "demo"},
        }

    backend = spec["backend"]
    repo_id = str(params.get("model_id") or spec["repo_id"]).strip()
    if not repo_id:
        raise ValueError("`model_id` is required when using `custom-s2s`.")

    vram = float(rt.get("gpu_vram_gb") or 16.0)
    quant = str(params.get("quantization") or "auto").strip().lower()
    if quant == "auto":
        quant = "bnb-4bit" if (spec.get("heavy") and rt.get("cuda_available") and vram <= 26.0) else "none"
    need_bnb = quant in {"bnb-4bit", "bnb-8bit"}

    _ensure_base_deps(need_bnb=need_bnb)
    _ensure_disk_headroom(min_free_gb=45.0, keep_substr=repo_id.replace("/", "--"))

    cache = _get_cache()
    cache_key = f"s2s|{model_key}|{repo_id}|{quant}"
    cache_hit = (not reload_model) and (cache_key in cache)
    if not cache_hit:
        clear_model_cache()

    if backend == "qwen_omni":
        if importlib.util.find_spec("qwen_omni_utils") is None:
            _pip_install(["qwen-omni-utils[decord]", "soundfile"])
        import torch  # type: ignore
        from transformers import Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor  # type: ignore
        from qwen_omni_utils import process_mm_info  # type: ignore

        torch_dtype, dtype_label = _resolve_dtype(str(params.get("dtype") or "auto"), rt)
        speaker = str(params.get("speaker") or params.get("voice") or spec.get("default_voice") or "Chelsie")
        return_audio = bool(params.get("return_audio", True))
        system_prompt = str(
            params.get("system_prompt")
            or "You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, capable of perceiving auditory and visual inputs, as well as generating text and speech."
        )

        if cache_hit:
            omni_model, omni_proc = cache[cache_key]
        else:
            load_kw: Dict[str, Any] = {
                "torch_dtype": torch_dtype,
                "device_map": "auto" if rt.get("cuda_available") else "cpu",
            }
            if need_bnb:
                from transformers import BitsAndBytesConfig  # type: ignore

                load_kw["quantization_config"] = (
                    BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch_dtype)
                    if quant == "bnb-4bit"
                    else BitsAndBytesConfig(load_in_8bit=True)
                )
            with _Heartbeat(f"loading {model_key}"):
                omni_model = Qwen2_5OmniForConditionalGeneration.from_pretrained(repo_id, **load_kw)
                omni_proc = Qwen2_5OmniProcessor.from_pretrained(repo_id)
                cache[cache_key] = (omni_model, omni_proc)

        user_content: List[Dict[str, Any]] = []
        if audio_path:
            wav_in = _ensure_mono_wav_16k(str(audio_path), target_sr=16000)
            user_content.append({"type": "audio", "audio": wav_in})
        if text_prompt:
            user_content.append({"type": "text", "text": text_prompt})

        conversation = [
            {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
            {"role": "user", "content": user_content},
        ]
        prompt_text = omni_proc.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)
        audios, images, videos = process_mm_info(conversation, use_audio_in_video=True)
        inputs = omni_proc(
            text=prompt_text,
            audio=audios,
            images=images,
            videos=videos,
            return_tensors="pt",
            padding=True,
            use_audio_in_video=True,
        )
        inputs = inputs.to(omni_model.device)
        if hasattr(omni_model, "dtype") and omni_model.dtype is not None:
            for k, v in list(inputs.items()):
                if hasattr(v, "is_floating_point") and v.is_floating_point():
                    inputs[k] = v.to(omni_model.dtype)

        gen_kw: Dict[str, Any] = {
            "return_audio": return_audio,
            "speaker": speaker,
            "max_new_tokens": int(params.get("max_new_tokens") or 256),
        }
        if params.get("temperature") is not None:
            gen_kw["thinker_do_sample"] = True
            gen_kw["thinker_temperature"] = float(params["temperature"])

        with _Heartbeat(f"conversing with {model_key}"), torch.inference_mode():
            out = omni_model.generate(**inputs, **gen_kw)

        if return_audio and isinstance(out, tuple) and len(out) >= 2:
            text_ids, audio_tensor = out[0], out[1]
        else:
            text_ids = out[0] if isinstance(out, tuple) else out
            audio_tensor = None

        # Strip prompt tokens when decoding
        in_len = inputs["input_ids"].shape[1] if "input_ids" in inputs else 0
        reply_ids = text_ids[:, in_len:] if text_ids.shape[1] > in_len else text_ids
        response_text = omni_proc.batch_decode(reply_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0].strip()

        saved_path = None
        dur = None
        if audio_tensor is not None:
            saved_path, dur = _save_audio(audio_tensor.reshape(-1), 24000, output_path, output_format=output_format)

        return {
            "ok": True,
            "model": model_key,
            "response_text": response_text,
            "input_transcript": None,
            "output_path": saved_path,
            "sample_rate": 24000 if saved_path else None,
            "duration_seconds": dur,
            "cache_hit": cache_hit,
            "elapsed_seconds": round(time.time() - t0, 3),
            "runtime": rt,
            "metadata": {
                "backend": "qwen_omni",
                "repo_id": repo_id,
                "speaker": speaker,
                "dtype": dtype_label,
                "quantization": quant,
                "seed": seed,
            },
        }

    if backend == "cascade_s2s":
        # Stage 1: ASR (if audio provided)
        input_transcript = ""
        if audio_path:
            asr_res = _run_asr(
                {
                    "model": str(params.get("asr_model") or "whisper-large-v3-turbo"),
                    "audio_path": audio_path,
                    "output_path": os.path.join(tempfile.gettempdir(), f"cascade_asr_{seed}.json"),
                    "params": {"output_format": "json", "timestamps": "none", "language": params.get("language")},
                    "reload_model": False,
                },
                rt,
            )
            input_transcript = str(asr_res.get("text") or "").strip()

        # Stage 2: LLM response
        import torch  # type: ignore
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore

        llm_repo = str(params.get("llm_model_id") or repo_id)
        torch_dtype, dtype_label = _resolve_dtype(str(params.get("dtype") or "auto"), rt)
        clear_model_cache()
        with _Heartbeat(f"loading cascade LLM {llm_repo}"):
            tok = AutoTokenizer.from_pretrained(llm_repo)
            llm = AutoModelForCausalLM.from_pretrained(
                llm_repo,
                torch_dtype=torch_dtype,
                device_map="auto" if rt.get("cuda_available") else "cpu",
            )
        sys_p = str(
            params.get("system_prompt")
            or "You are a concise, natural conversational voice assistant. Reply in 1–3 spoken sentences without markdown."
        )
        user_msg = "\n".join(p for p in (input_transcript, text_prompt) if p).strip()
        messages = [{"role": "system", "content": sys_p}, {"role": "user", "content": user_msg}]
        prompt_str = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        model_in = tok([prompt_str], return_tensors="pt").to(llm.device)
        with _Heartbeat("generating LLM reply"), torch.inference_mode():
            gen_ids = llm.generate(
                **model_in,
                max_new_tokens=int(params.get("max_new_tokens") or 180),
                do_sample=True,
                temperature=float(params.get("temperature") or 0.7),
            )
        reply_ids = gen_ids[:, model_in["input_ids"].shape[1] :]
        response_text = tok.batch_decode(reply_ids, skip_special_tokens=True)[0].strip()

        # Stage 3: TTS synthesis (with optional voice cloning)
        tts_model = str(params.get("tts_model") or ("qwen3-tts-clone" if ref_audio_path else "kokoro-82m"))
        tts_res = _run_tts(
            {
                "model": tts_model,
                "text": response_text,
                "ref_audio_path": ref_audio_path,
                "output_path": output_path,
                "params": {
                    "voice": params.get("speaker") or params.get("voice"),
                    "language": params.get("language"),
                    "speed": params.get("speed"),
                    "ref_text": params.get("ref_text"),
                    "output_format": output_format,
                    "seed": seed,
                },
                "reload_model": False,
            },
            rt,
        )
        return {
            "ok": True,
            "model": model_key,
            "response_text": response_text,
            "input_transcript": input_transcript,
            "output_path": tts_res["output_path"],
            "sample_rate": tts_res["sample_rate"],
            "duration_seconds": tts_res["duration_seconds"],
            "cache_hit": False,
            "elapsed_seconds": round(time.time() - t0, 3),
            "runtime": rt,
            "metadata": {
                "backend": "cascade_s2s",
                "llm_repo": llm_repo,
                "tts_model": tts_model,
                "dtype": dtype_label,
                "seed": seed,
            },
        }

    raise ValueError(f"Unsupported S2S backend: {backend}")


def _materialize_remote_url(value: Optional[str], label: str, jid: str, default_ext: str = ".wav") -> Optional[str]:
    if not value or not str(value).strip():
        return None
    raw = str(value).strip()
    if not raw.lower().startswith(("http://", "https://")):
        return raw
    root = os.environ.get("COLAB_VOICE_REMOTE_ROOT") or "/content/colab_voice_studio_worker"
    in_dir = Path(root) / "inputs"
    in_dir.mkdir(parents=True, exist_ok=True)
    ct_map = {
        "audio/wav": ".wav",
        "audio/x-wav": ".wav",
        "audio/mpeg": ".mp3",
        "audio/flac": ".flac",
        "audio/ogg": ".ogg",
        "audio/mp4": ".m4a",
        "audio/aac": ".aac",
        "video/mp4": ".mp4",
        "video/quicktime": ".mov",
        "video/webm": ".webm",
    }
    valid_exts = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".opus", ".mp4", ".mov", ".mkv", ".webm"}
    last_exc: Optional[Exception] = None
    data = b""
    ctype = ""
    for attempt in range(4):
        req = urllib.request.Request(raw, headers={"User-Agent": "colab-voice-studio/1.0.4"})
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                data = resp.read()
                ctype = (resp.headers.get("Content-Type") or "").split(";")[0].strip().lower()
            last_exc = None
            break
        except Exception as exc:
            last_exc = exc
            if attempt < 3:
                time.sleep(1.5 * (attempt + 1))
    if last_exc is not None:
        raise RuntimeError(f"Colab worker failed to download {label} URL: {last_exc}") from last_exc
    if not data:
        raise RuntimeError(f"Colab worker downloaded empty {label} URL.")
    ext = Path(urllib.parse.urlparse(raw).path).suffix.lower()
    if ext not in valid_exts:
        ext = ct_map.get(ctype, default_ext)
    dest = in_dir / f"{label}_{jid}{ext}"
    dest.write_bytes(data)
    print(f"[colab-voice-studio] Downloaded {label} directly on Colab ({len(data)} bytes) -> {dest}", flush=True)
    return str(dest)


def _materialize_job_urls(job: Dict[str, Any]) -> Dict[str, Any]:
    jid = str(job.get("job_id") or "job")
    out = dict(job)
    for key, label, dext in (
        ("audio_path", "audio", ".wav"),
        ("ref_audio_path", "ref_audio", ".wav"),
    ):
        if out.get(key):
            out[key] = _materialize_remote_url(str(out[key]), label, jid, default_ext=dext)
    return out


def _run_job(job: Dict[str, Any]) -> Dict[str, Any]:
    action = str(job.get("action") or "probe").strip().lower()
    rt = probe_runtime()
    if action == "probe":
        return {"ok": True, "action": "probe", "runtime": rt}
    if action == "warmup":
        _ensure_base_deps()
        return {"ok": True, "action": "warmup", "model": job.get("model"), "runtime": probe_runtime()}
    job = _materialize_job_urls(job)
    if action == "transcribe":
        return _run_asr(job, rt)
    if action == "synthesize":
        return _run_tts(job, rt)
    if action == "converse":
        return _run_s2s(job, rt)
    raise ValueError(f"Unsupported remote voice action: {action}")


def main_from_env() -> None:
    job_path = os.environ.get("COLAB_VOICE_JOB_PATH")
    if not job_path or not os.path.isfile(job_path):
        raise RuntimeError(f"COLAB_VOICE_JOB_PATH not found: {job_path}")
    job = json.loads(Path(job_path).read_text(encoding="utf-8"))
    result_path = job.get("result_path")
    try:
        res = _run_job(job)
    except Exception as exc:
        res = {
            "ok": False,
            "error": f"{exc.__class__.__name__}: {exc}",
            "traceback": traceback.format_exc(),
        }
    if result_path:
        try:
            Path(result_path).parent.mkdir(parents=True, exist_ok=True)
            Path(result_path).write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass
    print(f"{RESULT_SENTINEL}{json.dumps(res, ensure_ascii=False)}", flush=True)


if __name__ == "__main__":
    main_from_env()
