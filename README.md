# Colab Voice Studio MCP

Universal one-click MCP service to run mainstream open-source **ASR**, **TTS / Zero-Shot Voice Cloning**, and **Speech-to-Speech (S2S)** models on Google Colab GPUs from macOS, Linux, or Windows — zero local repo cloning required.

## Built-in Open-Source Models (All Ungated!)

### 1. ASR (`voice_transcribe`)
| Preset | Hugging Face Repo | Highlights |
|---|---|---|
| `whisper-large-v3-turbo` | `openai/whisper-large-v3-turbo` | Default fast multilingual ASR (99+ languages, segment/word timestamps, translate) |
| `whisper-large-v3` | `openai/whisper-large-v3` | Full 1.55B decoder for peak multilingual accuracy |
| `faster-whisper-large-v3-turbo` | `deepdml/faster-whisper-large-v3-turbo-ct2` | CTranslate2 GPU acceleration + Silero VAD + beam search + word timestamps |
| `sensevoice-small` | `FunAudioLLM/SenseVoiceSmall` | Ultra-fast ZH/EN/YUE/JA/KO ASR + emotion & acoustic event tags |
| `parakeet-tdt-0.6b-v2` | `nvidia/parakeet-tdt-0.6b-v2` | NVIDIA SOTA English FastConformer-TDT with punctuation & timestamps |
| `qwen3-asr-1.7b` | `Qwen/Qwen3-ASR-1.7B` | 30 languages + 22 Chinese dialects |
| `custom-asr` | Any HF `model_id` | Arbitrary Transformers ASR pipeline |

### 2. TTS & Zero-Shot Voice Cloning (`voice_synthesize`)
| Preset | Hugging Face Repo | Highlights |
|---|---|---|
| `kokoro-82m` | `hexgrad/Kokoro-82M` | Default ultra-fast 82M 24kHz TTS across EN/ZH/JA/ES/FR/IT/PT/HI |
| `qwen3-tts-custom` | `Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice` | 10 languages + built-in voices + natural-language `instruct` emotion/style |
| `qwen3-tts-design` | `Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign` | Create novel voices purely from natural-language persona descriptions |
| `qwen3-tts-clone` | `Qwen/Qwen3-TTS-12Hz-1.7B-Base` | 3-second zero-shot & cross-lingual voice cloning |
| `chatterbox` | `ResembleAI/chatterbox` | Zero-shot cloning + explicit `exaggeration` & `cfg_weight` emotion control |
| `f5-tts` | `SWivid/F5-TTS` | High-fidelity EN/ZH DiT flow-matching voice cloning |
| `bark` | `suno/bark` | Expressive speech + `[laughter]`/`[sighs]`/`[music]` cues |
| `custom-tts` | Any HF `model_id` | Arbitrary Transformers TTS pipeline |

### 3. Speech-to-Speech (`voice_converse`)
| Preset | Hugging Face Repo | Highlights |
|---|---|---|
| `qwen2.5-omni-3b` | `Qwen/Qwen2.5-Omni-3B` | Default end-to-end Thinker-Talker S2S (audio-in -> text + 24kHz audio-out, Chelsie/Ethan) |
| `qwen2.5-omni-7b` | `Qwen/Qwen2.5-Omni-7B` | Flagship 7B Thinker-Talker S2S (auto NF4 4-bit on <=24GB GPUs) |
| `cascade-s2s` | `Qwen/Qwen2.5-3B-Instruct` | Composable ASR -> LLM -> TTS/Voice Clone S2S pipeline |
| `custom-s2s` | Any HF `model_id` | Custom Omni S2S checkpoint |

## Quick Start
```bash
# 1. Authenticate Google Colab once
uvx --from google-colab-cli colab --auth oauth2 sessions

# 2. Launch MCP server directly via uvx
uvx --from git+https://github.com/juliusyolo/colab-voice-studio-mcp@v1.0.0 colab-voice-studio-mcp
```
