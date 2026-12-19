"""Registry of mainstream open-source ASR, TTS / Voice Cloning, and Speech-to-Speech models."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple


@dataclass(frozen=True)
class VoiceModelSpec:
    key: str
    task: str  # "asr" | "tts" | "s2s"
    display_name: str
    family: str
    backend: str
    repo_id: str
    license: str
    gated: bool
    recommended_gpu: str
    min_gpu: str
    capabilities: Tuple[str, ...]
    default_sample_rate: int
    default_voice: Optional[str] = None
    voices: Tuple[str, ...] = ()
    languages: Tuple[str, ...] = ()
    notes: str = ""
    extra_defaults: Dict[str, Any] = field(default_factory=dict)


DEFAULT_ASR_MODEL = "whisper-large-v3-turbo"
DEFAULT_TTS_MODEL = "kokoro-82m"
DEFAULT_S2S_MODEL = "qwen2.5-omni-3b"

VOICE_MODELS: Dict[str, VoiceModelSpec] = {
    # =========================================================================
    # ASR — Automatic Speech Recognition (Speech -> Text + Timestamps + Tags)
    # =========================================================================
    "whisper-large-v3-turbo": VoiceModelSpec(
        key="whisper-large-v3-turbo",
        task="asr",
        display_name="Whisper Large v3 Turbo (809M, 8x faster)",
        family="whisper",
        backend="transformers_asr",
        repo_id="openai/whisper-large-v3-turbo",
        license="MIT",
        gated=False,
        recommended_gpu="L4",
        min_gpu="T4",
        capabilities=("asr", "multilingual", "timestamps_segment", "timestamps_word", "translate_to_en"),
        default_sample_rate=16000,
        languages=("auto", "en", "zh", "ja", "ko", "es", "fr", "de", "99+ languages"),
        notes="Default ungated fast multilingual ASR with near-large-v3 accuracy and segment/word timestamps.",
    ),
    "whisper-large-v3": VoiceModelSpec(
        key="whisper-large-v3",
        task="asr",
        display_name="Whisper Large v3 (1.55B, highest accuracy)",
        family="whisper",
        backend="transformers_asr",
        repo_id="openai/whisper-large-v3",
        license="MIT",
        gated=False,
        recommended_gpu="L4",
        min_gpu="T4",
        capabilities=("asr", "multilingual", "timestamps_segment", "timestamps_word", "translate_to_en"),
        default_sample_rate=16000,
        languages=("auto", "en", "zh", "ja", "ko", "es", "fr", "de", "99+ languages"),
        notes="Full 32-layer Whisper Large v3 decoder for maximum multilingual transcription & translation accuracy.",
    ),
    "faster-whisper-large-v3-turbo": VoiceModelSpec(
        key="faster-whisper-large-v3-turbo",
        task="asr",
        display_name="Faster-Whisper Large v3 Turbo (CTranslate2 + Silero VAD)",
        family="faster_whisper",
        backend="faster_whisper",
        repo_id="deepdml/faster-whisper-large-v3-turbo-ct2",
        license="MIT",
        gated=False,
        recommended_gpu="L4",
        min_gpu="T4",
        capabilities=("asr", "multilingual", "vad_filter", "timestamps_segment", "timestamps_word", "translate_to_en"),
        default_sample_rate=16000,
        languages=("auto", "en", "zh", "ja", "ko", "es", "fr", "de", "99+ languages"),
        notes="CTranslate2 GPU-accelerated Whisper with built-in Silero VAD filtering, beam search, and word-level timestamps.",
    ),
    "sensevoice-small": VoiceModelSpec(
        key="sensevoice-small",
        task="asr",
        display_name="SenseVoice-Small (FunAudioLLM, Rich Emotion & Events)",
        family="sensevoice",
        backend="funasr",
        repo_id="FunAudioLLM/SenseVoiceSmall",
        license="MIT",
        gated=False,
        recommended_gpu="L4",
        min_gpu="T4",
        capabilities=("asr", "multilingual", "emotion_detection", "audio_event_tagging", "itn"),
        default_sample_rate=16000,
        languages=("auto", "zh", "en", "yue", "ja", "ko"),
        notes="Ultra-low-latency non-autoregressive ASR with emotion recognition (HAPPY/SAD/ANGRY) & acoustic event tagging (Laughter/Applause/BGM).",
    ),
    "parakeet-tdt-0.6b-v2": VoiceModelSpec(
        key="parakeet-tdt-0.6b-v2",
        task="asr",
        display_name="NVIDIA Parakeet-TDT-0.6B-v2 (SOTA English ASR)",
        family="parakeet",
        backend="nemo_asr",
        repo_id="nvidia/parakeet-tdt-0.6b-v2",
        license="CC-BY-4.0",
        gated=False,
        recommended_gpu="L4",
        min_gpu="T4",
        capabilities=("asr", "english", "timestamps_segment", "timestamps_word", "punctuation"),
        default_sample_rate=16000,
        languages=("en",),
        notes="NVIDIA FastConformer-TDT 600M model with SOTA English WER, automatic punctuation, capitalization, and word timestamps.",
    ),
    "qwen3-asr-1.7b": VoiceModelSpec(
        key="qwen3-asr-1.7b",
        task="asr",
        display_name="Qwen3-ASR 1.7B (30 Languages + 22 Chinese Dialects)",
        family="qwen3_asr",
        backend="qwen_asr",
        repo_id="Qwen/Qwen3-ASR-1.7B",
        license="Apache-2.0",
        gated=False,
        recommended_gpu="L4",
        min_gpu="T4",
        capabilities=("asr", "multilingual", "dialects", "context_prompting"),
        default_sample_rate=16000,
        languages=("auto", "zh", "en", "yue", "ja", "ko", "30 languages + 22 dialects"),
        notes="Alibaba Qwen3-ASR 1.7B built on Qwen3-Omni audio understanding with strong Mandarin/dialect and English accuracy.",
    ),
    "custom-asr": VoiceModelSpec(
        key="custom-asr",
        task="asr",
        display_name="Custom Hugging Face Transformers ASR Model",
        family="custom",
        backend="transformers_asr",
        repo_id="",
        license="varies",
        gated=False,
        recommended_gpu="L4",
        min_gpu="T4",
        capabilities=("asr", "custom_repo"),
        default_sample_rate=16000,
        notes="Load any Hugging Face automatic-speech-recognition repo via `model_id`.",
    ),
    # =========================================================================
    # TTS — Text-to-Speech, Voice Design & Zero-Shot Voice Cloning
    # =========================================================================
    "kokoro-82m": VoiceModelSpec(
        key="kokoro-82m",
        task="tts",
        display_name="Kokoro-82M (Ultra-Fast High-Naturalness TTS)",
        family="kokoro",
        backend="kokoro",
        repo_id="hexgrad/Kokoro-82M",
        license="Apache-2.0",
        gated=False,
        recommended_gpu="T4",
        min_gpu="T4",
        capabilities=("tts", "multilingual", "multi_voice", "speed_control"),
        default_sample_rate=24000,
        default_voice="af_heart",
        voices=(
            "af_heart", "af_bella", "af_nova", "af_sarah", "af_sky",
            "am_adam", "am_michael", "am_fenrir", "am_echo",
            "bf_emma", "bf_isabella", "bm_george", "bm_lewis",
            "zf_xiaobei", "zf_xiaoni", "zf_xiaoxiao", "zm_yunjian", "zm_yunxi",
            "jf_alpha", "jm_kumo", "ef_dora", "ff_siwis",
        ),
        languages=("en-us", "en-gb", "zh", "ja", "es", "fr", "it", "pt", "hi"),
        notes="Default blazing-fast 82M Apache-2.0 TTS producing studio-clean 24kHz audio with rich multi-language voice packs.",
    ),
    "qwen3-tts-custom": VoiceModelSpec(
        key="qwen3-tts-custom",
        task="tts",
        display_name="Qwen3-TTS 1.7B CustomVoice (10 Languages + Style Instruct)",
        family="qwen3_tts",
        backend="qwen_tts",
        repo_id="Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
        license="Apache-2.0",
        gated=False,
        recommended_gpu="L4",
        min_gpu="T4",
        capabilities=("tts", "multilingual", "multi_voice", "style_instruct", "emotion_control"),
        default_sample_rate=24000,
        default_voice="Vivian",
        voices=("Vivian", "Serena", "Uncle_Fu", "Dylan", "Eric", "Ryan", "Aiden", "Ono_Anna", "Sohee"),
        languages=("Auto", "Chinese", "English", "Japanese", "Korean", "German", "French", "Russian", "Portuguese", "Spanish", "Italian"),
        notes="Multilingual 1.7B Qwen3-TTS with built-in expressive voices and natural-language `instruct` emotion/prosody control.",
    ),
    "qwen3-tts-design": VoiceModelSpec(
        key="qwen3-tts-design",
        task="tts",
        display_name="Qwen3-TTS 1.7B VoiceDesign (Prompt-to-Voice Creation)",
        family="qwen3_tts",
        backend="qwen_tts",
        repo_id="Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
        license="Apache-2.0",
        gated=False,
        recommended_gpu="L4",
        min_gpu="T4",
        capabilities=("tts", "multilingual", "voice_design", "style_instruct"),
        default_sample_rate=24000,
        languages=("Auto", "Chinese", "English", "Japanese", "Korean", "German", "French", "Russian", "Portuguese", "Spanish", "Italian"),
        notes="Design completely novel speaker personas (age, gender, timbre, accent, emotion) purely from `instruct` text.",
    ),
    "qwen3-tts-clone": VoiceModelSpec(
        key="qwen3-tts-clone",
        task="tts",
        display_name="Qwen3-TTS 1.7B Base (3-Second Zero-Shot Voice Clone)",
        family="qwen3_tts",
        backend="qwen_tts",
        repo_id="Qwen/Qwen3-TTS-12Hz-1.7B-Base",
        license="Apache-2.0",
        gated=False,
        recommended_gpu="L4",
        min_gpu="T4",
        capabilities=("tts", "voice_clone", "multilingual", "cross_lingual_clone"),
        default_sample_rate=24000,
        languages=("Auto", "Chinese", "English", "Japanese", "Korean", "German", "French", "Russian", "Portuguese", "Spanish", "Italian"),
        notes="Zero-shot & cross-lingual voice cloning from a 3–15s `ref_audio` clip (with optional `ref_text`).",
    ),
    "chatterbox": VoiceModelSpec(
        key="chatterbox",
        task="tts",
        display_name="Chatterbox TTS (Resemble AI, Emotion Exaggeration & Cloning)",
        family="chatterbox",
        backend="chatterbox",
        repo_id="ResembleAI/chatterbox",
        license="MIT",
        gated=False,
        recommended_gpu="L4",
        min_gpu="T4",
        capabilities=("tts", "voice_clone", "emotion_exaggeration", "cfg_weight"),
        default_sample_rate=24000,
        languages=("en",),
        notes="Expressive zero-shot TTS with explicit `exaggeration` (0.0–2.0) emotion intensity and `cfg_weight` pacing control.",
    ),
    "f5-tts": VoiceModelSpec(
        key="f5-tts",
        task="tts",
        display_name="F5-TTS v1 Base (DiT Flow-Matching EN/ZH Voice Cloning)",
        family="f5_tts",
        backend="f5_tts",
        repo_id="SWivid/F5-TTS",
        license="MIT",
        gated=False,
        recommended_gpu="L4",
        min_gpu="T4",
        capabilities=("tts", "voice_clone", "bilingual_en_zh", "speed_control", "nfe_step"),
        default_sample_rate=24000,
        languages=("en", "zh"),
        notes="High-fidelity non-autoregressive DiT flow-matching voice cloning (pass `ref_audio` + optional `ref_text`).",
    ),
    "bark": VoiceModelSpec(
        key="bark",
        task="tts",
        display_name="Suno Bark (Expressive Speech + Laughter/Sighs/SFX)",
        family="bark",
        backend="transformers_bark",
        repo_id="suno/bark",
        license="MIT",
        gated=False,
        recommended_gpu="L4",
        min_gpu="T4",
        capabilities=("tts", "multilingual", "non_verbal_cues", "multi_voice"),
        default_sample_rate=24000,
        default_voice="v2/en_speaker_6",
        voices=(
            "v2/en_speaker_0", "v2/en_speaker_3", "v2/en_speaker_6", "v2/en_speaker_9",
            "v2/zh_speaker_0", "v2/zh_speaker_4", "v2/zh_speaker_9",
            "v2/ja_speaker_1", "v2/es_speaker_1", "v2/fr_speaker_1",
        ),
        languages=("en", "zh", "ja", "ko", "es", "fr", "de", "it", "pt", "ru"),
        notes="Native Transformers Bark supporting [laughter], [sighs], [music], and 100+ speaker presets.",
    ),
    "custom-tts": VoiceModelSpec(
        key="custom-tts",
        task="tts",
        display_name="Custom Hugging Face Transformers TTS Model",
        family="custom",
        backend="transformers_tts",
        repo_id="",
        license="varies",
        gated=False,
        recommended_gpu="L4",
        min_gpu="T4",
        capabilities=("tts", "custom_repo"),
        default_sample_rate=24000,
        notes="Load any Hugging Face text-to-speech pipeline repo via `model_id` (e.g., facebook/mms-tts-eng).",
    ),
    # =========================================================================
    # S2S — Speech-to-Speech (Audio In -> Text + Spoken Audio Out)
    # =========================================================================
    "qwen2.5-omni-3b": VoiceModelSpec(
        key="qwen2.5-omni-3b",
        task="s2s",
        display_name="Qwen2.5-Omni 3B (End-to-End Thinker-Talker S2S)",
        family="qwen25_omni",
        backend="qwen_omni",
        repo_id="Qwen/Qwen2.5-Omni-3B",
        license="Apache-2.0",
        gated=False,
        recommended_gpu="L4",
        min_gpu="T4",
        capabilities=("s2s", "native_audio_in_out", "multilingual", "return_text", "speaker_select"),
        default_sample_rate=24000,
        default_voice="Chelsie",
        voices=("Chelsie", "Ethan"),
        languages=("auto", "zh", "en", "ja", "ko", "es", "fr", "de"),
        notes="Default ungated end-to-end Speech-to-Speech multimodal model; fits cleanly on L4/T4 and returns both text and 24kHz natural speech.",
    ),
    "qwen2.5-omni-7b": VoiceModelSpec(
        key="qwen2.5-omni-7b",
        task="s2s",
        display_name="Qwen2.5-Omni 7B (Flagship End-to-End Thinker-Talker S2S)",
        family="qwen25_omni",
        backend="qwen_omni",
        repo_id="Qwen/Qwen2.5-Omni-7B",
        license="Apache-2.0",
        gated=False,
        recommended_gpu="A100",
        min_gpu="L4",
        capabilities=("s2s", "native_audio_in_out", "multilingual", "return_text", "speaker_select"),
        default_sample_rate=24000,
        default_voice="Chelsie",
        voices=("Chelsie", "Ethan"),
        languages=("auto", "zh", "en", "ja", "ko", "es", "fr", "de"),
        notes="Flagship 7B Thinker-Talker Omni S2S model; auto-uses 4-bit quantization on <=24GB GPUs when `quantization='auto'`.",
    ),
    "cascade-s2s": VoiceModelSpec(
        key="cascade-s2s",
        task="s2s",
        display_name="Modular Cascade S2S (Whisper v3 Turbo -> Qwen2.5-3B -> Kokoro/Qwen3-TTS)",
        family="cascade",
        backend="cascade_s2s",
        repo_id="Qwen/Qwen2.5-3B-Instruct",
        license="Apache-2.0",
        gated=False,
        recommended_gpu="L4",
        min_gpu="T4",
        capabilities=("s2s", "multilingual", "voice_clone", "custom_llm", "custom_tts", "speech_translation"),
        default_sample_rate=24000,
        default_voice="af_heart",
        languages=("auto", "en", "zh", "ja", "ko", "es", "fr", "de"),
        notes="Composable ASR -> LLM -> TTS pipeline allowing arbitrary system prompts, speech-to-speech translation, and zero-shot voice cloning on output.",
    ),
    "custom-s2s": VoiceModelSpec(
        key="custom-s2s",
        task="s2s",
        display_name="Custom Hugging Face Omni / S2S Model",
        family="custom",
        backend="qwen_omni",
        repo_id="",
        license="varies",
        gated=False,
        recommended_gpu="A100",
        min_gpu="L4",
        capabilities=("s2s", "custom_repo"),
        default_sample_rate=24000,
        notes="Load a custom Qwen2.5-Omni-compatible Hugging Face repo via `model_id`.",
    ),
    # =========================================================================
    # Demo / Offline Smoke-Test Preset
    # =========================================================================
    "demo": VoiceModelSpec(
        key="demo",
        task="all",
        display_name="Built-in Sine/Text Demo (No GPU / Instant Smoke Test)",
        family="demo",
        backend="demo",
        repo_id="builtin/demo",
        license="MIT",
        gated=False,
        recommended_gpu="CPU",
        min_gpu="CPU",
        capabilities=("asr", "tts", "s2s", "smoke_test"),
        default_sample_rate=24000,
        notes="Zero-download smoke test for verifying Colab connectivity and audio roundtrip.",
    ),
}

MODEL_ALIASES: Dict[str, str] = {
    "whisper": "whisper-large-v3-turbo",
    "whisper-turbo": "whisper-large-v3-turbo",
    "whisper-v3-turbo": "whisper-large-v3-turbo",
    "whisper-v3": "whisper-large-v3",
    "faster-whisper": "faster-whisper-large-v3-turbo",
    "sensevoice": "sensevoice-small",
    "parakeet": "parakeet-tdt-0.6b-v2",
    "parakeet-tdt": "parakeet-tdt-0.6b-v2",
    "qwen3-asr": "qwen3-asr-1.7b",
    "kokoro": "kokoro-82m",
    "qwen3-tts": "qwen3-tts-custom",
    "qwen3-tts-customvoice": "qwen3-tts-custom",
    "qwen3-tts-voicedesign": "qwen3-tts-design",
    "qwen3-tts-base": "qwen3-tts-clone",
    "chatterbox-tts": "chatterbox",
    "f5tts": "f5-tts",
    "suno-bark": "bark",
    "qwen2.5-omni": "qwen2.5-omni-3b",
    "qwen-omni": "qwen2.5-omni-3b",
    "qwen-omni-3b": "qwen2.5-omni-3b",
    "qwen-omni-7b": "qwen2.5-omni-7b",
    "cascade": "cascade-s2s",
}


def normalize_voice_model(model: Optional[str], *, expected_task: Optional[str] = None) -> str:
    if not model or not str(model).strip():
        if expected_task == "asr":
            return DEFAULT_ASR_MODEL
        if expected_task == "tts":
            return DEFAULT_TTS_MODEL
        if expected_task == "s2s":
            return DEFAULT_S2S_MODEL
        return DEFAULT_TTS_MODEL

    raw = str(model).strip().lower()
    if raw == "custom":
        if expected_task == "asr":
            return "custom-asr"
        if expected_task == "s2s":
            return "custom-s2s"
        return "custom-tts"

    key = MODEL_ALIASES.get(raw, raw)
    if key not in VOICE_MODELS:
        valid = ", ".join(sorted(VOICE_MODELS.keys()))
        raise ValueError(f"Unsupported voice model '{model}'. Valid presets: {valid}")
    spec = VOICE_MODELS[key]
    if expected_task and spec.task not in {expected_task, "all"}:
        valid_task = ", ".join(sorted(k for k, v in VOICE_MODELS.items() if v.task in {expected_task, "all"}))
        raise ValueError(
            f"Model '{key}' is for task '{spec.task}', not '{expected_task}'. Valid {expected_task} presets: {valid_task}"
        )
    return key


def list_models_payload(task: Optional[str] = None) -> List[Dict[str, Any]]:
    t = (task or "all").strip().lower()
    rows: List[Dict[str, Any]] = []
    for spec in VOICE_MODELS.values():
        if t not in {"all", ""} and spec.task not in {t, "all"}:
            continue
        rows.append(asdict(spec))
    return rows
