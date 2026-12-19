"""CLI entrypoint for Colab Voice Studio."""

from __future__ import annotations

import argparse
import json
import sys
from typing import List, Optional

from .client import ColabVoiceClient
from .config import load_config


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="colab-voice-studio", description="Run open-source ASR, TTS, Voice Clone & S2S models on Google Colab GPUs")
    parser.add_argument("--config", default=None)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_models = sub.add_parser("models")
    p_models.add_argument("--task", default="all", choices=["all", "asr", "tts", "s2s"])
    sub.add_parser("doctor")
    sub.add_parser("sessions")

    p_trans = sub.add_parser("transcribe")
    p_trans.add_argument("audio_path")
    p_trans.add_argument("--model", default=None)
    p_trans.add_argument("--language", default=None)
    p_trans.add_argument("--format", default="json")
    p_trans.add_argument("--output-dir", default=None)

    p_tts = sub.add_parser("synthesize")
    p_tts.add_argument("text")
    p_tts.add_argument("--model", default=None)
    p_tts.add_argument("--voice", default=None)
    p_tts.add_argument("--ref-audio", default=None)
    p_tts.add_argument("--instruct", default=None)
    p_tts.add_argument("--output-dir", default=None)

    p_s2s = sub.add_parser("converse")
    p_s2s.add_argument("--audio", default=None)
    p_s2s.add_argument("--text", default=None)
    p_s2s.add_argument("--model", default=None)
    p_s2s.add_argument("--speaker", default=None)
    p_s2s.add_argument("--output-dir", default=None)

    p_stop = sub.add_parser("stop")
    p_stop.add_argument("--all", action="store_true")

    args = parser.parse_args(argv)
    client = ColabVoiceClient(load_config(args.config))

    if args.cmd == "models":
        res = client.list_models(task=args.task)
    elif args.cmd == "doctor":
        res = client.doctor()
    elif args.cmd == "sessions":
        res = client.list_sessions()
    elif args.cmd == "transcribe":
        res = client.transcribe(
            audio_path=args.audio_path,
            model=args.model,
            output_dir=args.output_dir,
            params={"language": args.language, "output_format": args.format},
        )
    elif args.cmd == "synthesize":
        res = client.synthesize(
            text=args.text,
            model=args.model,
            ref_audio=args.ref_audio,
            output_dir=args.output_dir,
            params={"voice": args.voice, "instruct": args.instruct},
        )
    elif args.cmd == "converse":
        res = client.converse(
            audio_path=args.audio,
            text_prompt=args.text,
            model=args.model,
            output_dir=args.output_dir,
            params={"speaker": args.speaker},
        )
    elif args.cmd == "stop":
        res = client.stop_session(stop_all=args.all)
    else:
        raise ValueError(f"Unknown command: {args.cmd}")

    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0 if res.get("ok", True) else 1


if __name__ == "__main__":
    sys.exit(main())
