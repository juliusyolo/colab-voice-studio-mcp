"""Universal Zero-Dependency Stdio MCP Server for Colab Voice Studio.

Unified single MCP service covering all 3 open-source voice modalities on Google Colab GPUs:
- ASR (`voice_transcribe`): Whisper Large v3 Turbo/v3, Faster-Whisper (CTranslate2 + Silero VAD), SenseVoice-Small, NVIDIA Parakeet-TDT-0.6B-v2, Qwen3-ASR 1.7B, custom HF ASR.
- TTS & Voice Clone (`voice_synthesize`): Kokoro-82M, Qwen3-TTS 1.7B (CustomVoice / VoiceDesign / Base Voice Clone), Chatterbox, F5-TTS, Suno Bark, custom HF TTS.
- Speech-to-Speech (`voice_converse`): Qwen2.5-Omni 3B & 7B (end-to-end Thinker-Talker), Modular Cascade S2S (Whisper -> Qwen2.5-Instruct -> Kokoro/Qwen3-TTS).
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from typing import Any, Dict, List, Optional, TextIO

from . import __version__
from .client import ColabVoiceClient, ColabVoiceError
from .config import VoiceStudioConfig, load_config
from .jobs import cancel_job, get_job_status, start_background_job
from .models import VOICE_MODELS

SERVER_NAME = "colab-voice-studio-mcp"
DEFAULT_PROTOCOL_VERSION = "2024-11-05"

SERVER_INSTRUCTIONS = (
    "Colab Voice Studio runs mainstream open-source AI voice models on Google Colab GPUs across all 3 modalities in one unified service:\n"
    "- ASR (`voice_transcribe`): `whisper-large-v3-turbo`, `whisper-large-v3`, `faster-whisper-large-v3-turbo`, `sensevoice-small` (emotion + event tags), `parakeet-tdt-0.6b-v2`, `qwen3-asr-1.7b`, `custom-asr`\n"
    "- TTS & Voice Cloning (`voice_synthesize`): `kokoro-82m` (fast 24kHz multi-voice), `qwen3-tts-custom`, `qwen3-tts-design`, `qwen3-tts-clone`, `chatterbox` (emotion exaggeration + cloning), `f5-tts` (EN/ZH flow-matching cloning), `bark`, `custom-tts`\n"
    "- Speech-to-Speech (`voice_converse`): `qwen2.5-omni-3b`, `qwen2.5-omni-7b` (end-to-end audio-in -> text+audio-out), `cascade-s2s` (ASR -> LLM -> TTS/Voice Clone), `custom-s2s`\n\n"
    "Workflow:\n"
    "1. Call `voice_list_models(task='all'|'asr'|'tts'|'s2s')` or `voice_doctor` to inspect models and Colab readiness.\n"
    "2. Call `voice_transcribe`, `voice_synthesize`, or `voice_converse`. Long downloads/inference run detached in the background and return `job_id` within `wait_seconds`.\n"
    "3. If `status == 'running'`, poll `voice_job_status(job_id=..., wait_seconds=60)` until `status == 'completed'`.\n"
    "4. Always call `voice_stop_session` when finished to stop Google Colab Compute Units billing."
)

_MAX_MCP_WAIT_SECONDS = 540.0
_GPU_ENUM = ["AUTO", "H100", "A100", "L4", "G4", "T4", "CPU"]
_ALL_MODELS = list(VOICE_MODELS.keys())
_ASR_MODELS = [k for k, v in VOICE_MODELS.items() if v.task in {"asr", "all"}]
_TTS_MODELS = [k for k, v in VOICE_MODELS.items() if v.task in {"tts", "all"}]
_S2S_MODELS = [k for k, v in VOICE_MODELS.items() if v.task in {"s2s", "all"}]


def _clamp_wait(raw: Any, default: float = 20.0) -> float:
    if raw is None:
        return default
    try:
        return max(0.0, min(_MAX_MCP_WAIT_SECONDS, float(raw)))
    except Exception:
        return default


TOOL_DEFINITIONS: List[Dict[str, Any]] = [
    {
        "name": "voice_list_models",
        "description": "List all built-in mainstream open-source ASR, TTS/Voice Clone, and Speech-to-Speech models with repo IDs, voices, languages, capabilities, license, and GPU recommendations.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "task": {
                    "type": "string",
                    "enum": ["all", "asr", "tts", "s2s"],
                    "description": "Optional filter: all (default), asr, tts, or s2s.",
                }
            },
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": True},
    },
    {
        "name": "voice_doctor",
        "description": "Check bundled/local Google Colab CLI, OAuth/ADC login status, Compute Units balance, HF_TOKEN readiness, and setup steps.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
        "annotations": {"readOnlyHint": True},
    },
    {
        "name": "voice_sessions",
        "description": "List all active Google Colab sessions on the authenticated account.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
        "annotations": {"readOnlyHint": True},
    },
    {
        "name": "voice_status",
        "description": "Check target Colab session status and Compute Units balance; optionally probe remote GPU hardware and cached voice models.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "session_name": {"type": "string"},
                "probe_remote": {"type": "boolean"},
            },
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": True},
    },
    {
        "name": "voice_start_session",
        "description": "Provision or reuse a persistent Colab GPU VM (with AUTO fallback L4 -> A100 -> T4), sync worker, and optionally pre-install base voice dependencies.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "session_name": {"type": "string"},
                "gpu": {"type": "string", "enum": _GPU_ENUM},
                "high_mem": {"type": "boolean"},
                "model": {"type": "string", "enum": _ALL_MODELS},
                "warmup": {"type": "boolean"},
                "force_recreate": {"type": "boolean"},
                "wait_seconds": {"type": "number", "minimum": 0, "maximum": 540},
            },
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": False},
    },
    {
        "name": "voice_transcribe",
        "description": "ASR (Speech-to-Text): transcribe or translate an audio or video file (wav/mp3/m4a/flac/ogg/mp4) on Google Colab using Whisper v3 Turbo/v3, Faster-Whisper + Silero VAD, SenseVoice-Small (emotion/events), Parakeet-TDT, Qwen3-ASR 1.7B, or custom HF ASR, returning transcript, timestamps, and optional JSON/SRT/VTT/TXT export.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "audio_path": {"type": "string", "minLength": 1, "description": "Local path to input audio or video file (audio track extracted automatically)."},
                "model": {"type": "string", "enum": _ASR_MODELS},
                "model_id": {"type": "string", "description": "Custom Hugging Face ASR repo ID (required for custom-asr)."},
                "language": {"type": "string", "description": "Language code (e.g. 'auto', 'en', 'zh', 'ja', 'ko', 'yue')."},
                "task": {"type": "string", "enum": ["transcribe", "translate"], "description": "Whisper task: transcribe (original language) or translate (to English)."},
                "timestamps": {"type": "string", "enum": ["none", "segment", "word"], "description": "Timestamp granularity (default 'segment')."},
                "vad_filter": {"type": "boolean", "description": "Enable voice activity detection filtering (Faster-Whisper Silero VAD / FunASR FSMN-VAD)."},
                "use_itn": {"type": "boolean", "description": "Enable Inverse Text Normalization (SenseVoice)."},
                "beam_size": {"type": "integer", "minimum": 1, "maximum": 16},
                "temperature": {"type": "number", "minimum": 0, "maximum": 2},
                "initial_prompt": {"type": "string", "description": "Optional vocabulary/context prompt (Faster-Whisper)."},
                "chunk_length_s": {"type": "integer", "minimum": 5, "maximum": 60},
                "batch_size": {"type": "integer", "minimum": 1, "maximum": 32},
                "compute_type": {"type": "string", "enum": ["float16", "int8_float16", "int8", "float32"]},
                "dtype": {"type": "string", "enum": ["auto", "bfloat16", "float16", "float32"]},
                "output_format": {"type": "string", "enum": ["json", "srt", "vtt", "txt"]},
                "output_dir": {"type": "string"},
                "output_name": {"type": "string"},
                "session_name": {"type": "string"},
                "gpu": {"type": "string", "enum": _GPU_ENUM},
                "extra_params": {"type": "object"},
                "reload_model": {"type": "boolean"},
                "stop_after": {"type": "boolean"},
                "wait_seconds": {"type": "number", "minimum": 0, "maximum": 540},
            },
            "required": ["audio_path"],
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": False},
    },
    {
        "name": "voice_synthesize",
        "description": "TTS, Voice Design & Zero-Shot Voice Cloning: synthesize natural speech from text on Google Colab using Kokoro-82M, Qwen3-TTS 1.7B (CustomVoice/VoiceDesign/VoiceClone), Chatterbox (emotion exaggeration), F5-TTS (EN/ZH cloning), Bark, or custom HF TTS, and download wav/mp3/flac/ogg locally.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "text": {"type": "string", "minLength": 1, "description": "Text to synthesize into speech."},
                "model": {"type": "string", "enum": _TTS_MODELS},
                "model_id": {"type": "string", "description": "Custom Hugging Face TTS repo ID (required for custom-tts)."},
                "voice": {"type": "string", "description": "Built-in speaker/voice preset (e.g. Kokoro 'af_heart'/'zm_yunxi', Qwen3-TTS 'Vivian'/'Ryan', Bark 'v2/en_speaker_6')."},
                "language": {"type": "string", "description": "Target language (e.g. 'en-us', 'zh', 'English', 'Chinese', 'Auto')."},
                "instruct": {"type": "string", "description": "Style, emotion, or voice persona instruction (Qwen3-TTS CustomVoice & VoiceDesign)."},
                "ref_audio": {"type": "string", "description": "Local path to 3–15s reference voice clip for zero-shot voice cloning (Qwen3-TTS-Clone, Chatterbox, F5-TTS)."},
                "ref_text": {"type": "string", "description": "Exact transcript of `ref_audio` (recommended for F5-TTS and Qwen3-TTS-Clone)."},
                "speed": {"type": "number", "minimum": 0.4, "maximum": 2.5},
                "exaggeration": {"type": "number", "minimum": 0.0, "maximum": 2.0, "description": "Emotion intensity (Chatterbox, default 0.5)."},
                "cfg_weight": {"type": "number", "minimum": 0.0, "maximum": 5.0, "description": "Guidance weight / pacing control (Chatterbox / F5-TTS)."},
                "temperature": {"type": "number", "minimum": 0.0, "maximum": 2.0},
                "nfe_step": {"type": "integer", "minimum": 8, "maximum": 128, "description": "Diffusion/flow-matching steps (F5-TTS, default 32)."},
                "remove_silence": {"type": "boolean"},
                "seed": {"type": "integer"},
                "dtype": {"type": "string", "enum": ["auto", "bfloat16", "float16", "float32"]},
                "output_format": {"type": "string", "enum": ["wav", "mp3", "flac", "ogg"]},
                "output_dir": {"type": "string"},
                "output_name": {"type": "string"},
                "session_name": {"type": "string"},
                "gpu": {"type": "string", "enum": _GPU_ENUM},
                "extra_params": {"type": "object"},
                "reload_model": {"type": "boolean"},
                "stop_after": {"type": "boolean"},
                "wait_seconds": {"type": "number", "minimum": 0, "maximum": 540},
            },
            "required": ["text"],
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": False},
    },
    {
        "name": "voice_converse",
        "description": "Speech-to-Speech (S2S): send spoken audio (and/or a text prompt) to an open-source multimodal voice model (Qwen2.5-Omni 3B/7B end-to-end Thinker-Talker or Modular Cascade S2S with optional voice cloning) and receive both text and spoken audio reply locally.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "audio_path": {"type": "string", "description": "Local path to spoken input audio or video file."},
                "text_prompt": {"type": "string", "description": "Optional accompanying text prompt or instruction (or text-only turn)."},
                "system_prompt": {"type": "string", "description": "System persona or instruction (e.g. translator, coach, studio director)."},
                "model": {"type": "string", "enum": _S2S_MODELS},
                "model_id": {"type": "string", "description": "Custom Omni model repo ID (required for custom-s2s)."},
                "speaker": {"type": "string", "description": "Output voice speaker (Qwen2.5-Omni: 'Chelsie' or 'Ethan'; Cascade: Kokoro/Qwen3-TTS voice)."},
                "ref_audio": {"type": "string", "description": "Optional reference voice clip for cloned S2S reply (cascade-s2s)."},
                "ref_text": {"type": "string", "description": "Optional transcript of `ref_audio` (cascade-s2s)."},
                "language": {"type": "string"},
                "return_audio": {"type": "boolean", "description": "Return spoken audio waveform (default true; set false for text-only Qwen2.5-Omni)."},
                "max_new_tokens": {"type": "integer", "minimum": 16, "maximum": 1024},
                "temperature": {"type": "number", "minimum": 0.0, "maximum": 2.0},
                "quantization": {"type": "string", "enum": ["auto", "none", "bnb-4bit", "bnb-8bit"]},
                "dtype": {"type": "string", "enum": ["auto", "bfloat16", "float16", "float32"]},
                "asr_model": {"type": "string", "description": "Override ASR stage model for cascade-s2s."},
                "llm_model_id": {"type": "string", "description": "Override LLM Hugging Face repo ID for cascade-s2s."},
                "tts_model": {"type": "string", "description": "Override TTS stage model for cascade-s2s."},
                "seed": {"type": "integer"},
                "output_format": {"type": "string", "enum": ["wav", "mp3", "flac", "ogg"]},
                "output_dir": {"type": "string"},
                "output_name": {"type": "string"},
                "session_name": {"type": "string"},
                "gpu": {"type": "string", "enum": _GPU_ENUM},
                "extra_params": {"type": "object"},
                "reload_model": {"type": "boolean"},
                "stop_after": {"type": "boolean"},
                "wait_seconds": {"type": "number", "minimum": 0, "maximum": 540},
            },
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": False},
    },
    {
        "name": "voice_job_status",
        "description": "Poll a running background voice job (start_session / transcribe / synthesize / converse) waiting up to wait_seconds, or list recent jobs if job_id is omitted.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "job_id": {"type": "string"},
                "wait_seconds": {"type": "number", "minimum": 0, "maximum": 540},
            },
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": True},
    },
    {
        "name": "voice_job_cancel",
        "description": "Cancel a running local background voice job process by job_id.",
        "inputSchema": {
            "type": "object",
            "properties": {"job_id": {"type": "string"}},
            "required": ["job_id"],
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": False},
    },
    {
        "name": "voice_restart_kernel",
        "description": "Restart the remote Colab Python kernel to clear VRAM and cached voice models without terminating the VM.",
        "inputSchema": {
            "type": "object",
            "properties": {"session_name": {"type": "string"}},
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": False},
    },
    {
        "name": "voice_stop_session",
        "description": "Terminate one or all active Google Colab sessions immediately to stop Compute Units billing.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "session_name": {"type": "string"},
                "stop_all": {"type": "boolean"},
            },
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": False, "destructiveHint": True},
    },
]


def _extract_params(args: Dict[str, Any], keys: Tuple[str, ...]) -> Dict[str, Any]:
    return {k: args[k] for k in keys if k in args and args[k] is not None}


class VoiceMCPServer:
    def __init__(self, config: VoiceStudioConfig) -> None:
        self.config = config
        self.client = ColabVoiceClient(config)

    def _call_tool(self, name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        args = arguments or {}
        if name == "voice_list_models":
            return self.client.list_models(task=args.get("task"))
        if name == "voice_doctor":
            return self.client.doctor()
        if name == "voice_sessions":
            return self.client.list_sessions()
        if name == "voice_status":
            return self.client.status(
                session_name=args.get("session_name"),
                probe_remote=bool(args.get("probe_remote", False)),
            )
        if name == "voice_start_session":
            return start_background_job(
                self.config,
                action="start_session",
                kwargs={
                    "session_name": args.get("session_name"),
                    "gpu": args.get("gpu"),
                    "high_mem": args.get("high_mem"),
                    "warmup": bool(args.get("warmup", False)),
                    "model": args.get("model"),
                    "force_recreate": bool(args.get("force_recreate", False)),
                },
                wait_seconds=_clamp_wait(args.get("wait_seconds"), default=20.0),
            )
        if name == "voice_transcribe":
            if not args.get("audio_path"):
                raise ValueError("`audio_path` is required for `voice_transcribe`.")
            params = _extract_params(
                args,
                (
                    "model_id", "language", "task", "timestamps", "vad_filter", "use_itn",
                    "beam_size", "temperature", "initial_prompt", "chunk_length_s",
                    "batch_size", "compute_type", "dtype", "output_format", "extra_params",
                ),
            )
            return start_background_job(
                self.config,
                action="transcribe",
                kwargs={
                    "audio_path": str(args["audio_path"]),
                    "model": args.get("model"),
                    "output_dir": args.get("output_dir"),
                    "output_name": args.get("output_name"),
                    "session_name": args.get("session_name"),
                    "gpu": args.get("gpu"),
                    "params": params,
                    "reload_model": bool(args.get("reload_model", False)),
                    "stop_after": bool(args.get("stop_after", False)),
                },
                wait_seconds=_clamp_wait(args.get("wait_seconds"), default=20.0),
            )
        if name == "voice_synthesize":
            if not args.get("text"):
                raise ValueError("`text` is required for `voice_synthesize`.")
            params = _extract_params(
                args,
                (
                    "model_id", "voice", "language", "instruct", "ref_text", "speed",
                    "exaggeration", "cfg_weight", "temperature", "nfe_step",
                    "remove_silence", "seed", "dtype", "output_format", "extra_params",
                ),
            )
            return start_background_job(
                self.config,
                action="synthesize",
                kwargs={
                    "text": str(args["text"]),
                    "model": args.get("model"),
                    "ref_audio": args.get("ref_audio"),
                    "output_dir": args.get("output_dir"),
                    "output_name": args.get("output_name"),
                    "session_name": args.get("session_name"),
                    "gpu": args.get("gpu"),
                    "params": params,
                    "reload_model": bool(args.get("reload_model", False)),
                    "stop_after": bool(args.get("stop_after", False)),
                },
                wait_seconds=_clamp_wait(args.get("wait_seconds"), default=20.0),
            )
        if name == "voice_converse":
            if not args.get("audio_path") and not args.get("text_prompt"):
                raise ValueError("Provide at least `audio_path` or `text_prompt` for `voice_converse`.")
            params = _extract_params(
                args,
                (
                    "model_id", "system_prompt", "speaker", "ref_text", "language",
                    "return_audio", "max_new_tokens", "temperature", "quantization",
                    "dtype", "asr_model", "llm_model_id", "tts_model", "seed",
                    "output_format", "extra_params",
                ),
            )
            return start_background_job(
                self.config,
                action="converse",
                kwargs={
                    "audio_path": args.get("audio_path"),
                    "text_prompt": args.get("text_prompt"),
                    "model": args.get("model"),
                    "ref_audio": args.get("ref_audio"),
                    "output_dir": args.get("output_dir"),
                    "output_name": args.get("output_name"),
                    "session_name": args.get("session_name"),
                    "gpu": args.get("gpu"),
                    "params": params,
                    "reload_model": bool(args.get("reload_model", False)),
                    "stop_after": bool(args.get("stop_after", False)),
                },
                wait_seconds=_clamp_wait(args.get("wait_seconds"), default=20.0),
            )
        if name == "voice_job_status":
            return get_job_status(
                self.config,
                job_id=args.get("job_id"),
                wait_seconds=_clamp_wait(args.get("wait_seconds"), default=0.0),
            )
        if name == "voice_job_cancel":
            if not args.get("job_id"):
                raise ValueError("`job_id` is required for `voice_job_cancel`.")
            return cancel_job(self.config, job_id=str(args["job_id"]))
        if name == "voice_restart_kernel":
            return self.client.restart_kernel(session_name=args.get("session_name"))
        if name == "voice_stop_session":
            return self.client.stop_session(
                session_name=args.get("session_name"),
                stop_all=bool(args.get("stop_all", False)),
            )
        raise ValueError(f"Unknown tool: {name}")

    def handle_message(self, msg: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        method = msg.get("method")
        req_id = msg.get("id")
        if method == "notifications/initialized":
            return None
        if method == "initialize":
            params = msg.get("params") or {}
            pv = params.get("protocolVersion") or DEFAULT_PROTOCOL_VERSION
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": pv,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {"name": SERVER_NAME, "version": __version__},
                    "instructions": SERVER_INSTRUCTIONS,
                },
            }
        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}
        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOL_DEFINITIONS}}
        if method == "tools/call":
            params = msg.get("params") or {}
            tool_name = str(params.get("name") or "")
            tool_args = params.get("arguments") or {}
            try:
                payload = self._call_tool(tool_name, tool_args)
                is_err = payload.get("ok") is False
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False, indent=2)}],
                        "isError": is_err,
                    },
                }
            except (ColabVoiceError, ValueError, FileNotFoundError) as exc:
                err_obj: Dict[str, Any] = {"ok": False, "error": str(exc)}
                if isinstance(exc, ColabVoiceError) and exc.remote_traceback:
                    err_obj["remote_traceback"] = exc.remote_traceback
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps(err_obj, ensure_ascii=False, indent=2)}],
                        "isError": True,
                    },
                }
            except Exception as exc:
                err_obj = {"ok": False, "error": f"{exc.__class__.__name__}: {exc}", "traceback": traceback.format_exc()}
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps(err_obj, ensure_ascii=False, indent=2)}],
                        "isError": True,
                    },
                }
        if req_id is None:
            return None
        return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Method not found: {method}"}}

    def serve_stdio(self, inp: TextIO = sys.stdin, out: TextIO = sys.stdout) -> int:
        for line in inp:
            raw = line.strip()
            if not raw:
                continue
            try:
                msg = json.loads(raw)
            except json.JSONDecodeError as exc:
                resp = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"Parse error: {exc}"}}
                out.write(json.dumps(resp) + "\n")
                out.flush()
                continue
            resp = self.handle_message(msg)
            if resp is not None:
                out.write(json.dumps(resp, ensure_ascii=False) + "\n")
                out.flush()
        return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Colab Voice Studio stdio MCP server")
    parser.add_argument("--config", default=None, help="Optional JSON config file path")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    return VoiceMCPServer(cfg).serve_stdio()


if __name__ == "__main__":
    sys.exit(main())
