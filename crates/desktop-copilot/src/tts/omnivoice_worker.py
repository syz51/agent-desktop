#!/usr/bin/env python3
"""Persistent local OmniVoice 4-bit MLX TTS worker for agent-desktop Copilot HUD.

Speaks a strict line-oriented JSON protocol on original stdout (fd 1) while
redirecting all library/MLX/HuggingFace stdout noise to stderr so protocol
frames are never corrupted.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any

# Cap MLX's Metal allocator cache so variable-length clauses do not retain gigabytes
# of freed intermediate buffers across turns (especially important on 16 GiB Macs
# during the 600s idle-unload window) while still reusing buffers within a clause's
# diffusion steps.
MLX_CACHE_LIMIT_BYTES = 256 * 1024 * 1024  # 256 MiB


def _set_mlx_cache_limit(mx: Any, limit_bytes: int) -> None:
    """Bound MLX's Metal cache, preferring top-level API over deprecated mx.metal."""
    fn = getattr(mx, "set_cache_limit", None)
    if fn is None:
        metal = getattr(mx, "metal", None)
        fn = getattr(metal, "set_cache_limit", None) if metal is not None else None
    if callable(fn):
        try:
            fn(limit_bytes)
        except Exception as exc:
            log(f"warning: MLX set_cache_limit({limit_bytes}) failed: {exc}")


def _clear_mlx_cache(mx: Any) -> None:
    """Best-effort release of cached free MLX Metal buffers back to the OS."""
    fn = getattr(mx, "clear_cache", None)
    if fn is None:
        metal = getattr(mx, "metal", None)
        fn = getattr(metal, "clear_cache", None) if metal is not None else None
    if callable(fn):
        try:
            fn()
        except Exception as exc:
            log(f"warning: MLX clear_cache() failed: {exc}")


def _isolate_protocol_stdout():
    """Duplicate fd 1 for JSON protocol output and point fd 1 + sys.stdout at stderr."""
    proto_fd = os.dup(1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    return os.fdopen(proto_fd, "w", encoding="utf-8", buffering=1)


PROTO_OUT: Any = sys.stdout


def emit(payload: dict[str, Any]) -> None:
    PROTO_OUT.write(json.dumps(payload, ensure_ascii=False) + "\n")
    PROTO_OUT.flush()


def log(msg: str) -> None:
    sys.stderr.write(f"[omnivoice-worker] {msg}\n")
    sys.stderr.flush()


def resolve_model_path(
    model_spec: str,
    *,
    snapshot_download_fn: Any = None,
    local_entry_not_found_exc: type[BaseException] | tuple[type[BaseException], ...] | None = None,
) -> tuple[str, str]:
    """Resolve an OmniVoice model spec offline-first before handing it to `load_model()`.

    - Existing local directories are returned directly (`source="local_dir"`).
    - HuggingFace repo IDs first attempt `snapshot_download(model_spec, local_files_only=True)`
      so wake-from-idle never triggers network calls (`HfApi.repo_info()`) or surprise
      downloads (`source="local_cache"`).
    - Only on cache miss (`LocalEntryNotFoundError` / `FileNotFoundError`) does this fall back
      to online `snapshot_download(model_spec, local_files_only=False)` (`source="online_download"`).
    """
    local_candidate = Path(model_spec).expanduser()
    if local_candidate.is_dir():
        return str(local_candidate.resolve()), "local_dir"

    if snapshot_download_fn is None:
        try:
            from huggingface_hub import snapshot_download as snapshot_download_fn
        except Exception as exc:
            log(
                f"huggingface_hub unavailable ({exc}); passing {model_spec!r} directly to load_model"
            )
            return model_spec, "passthrough"

    if local_entry_not_found_exc is None:
        exc_types: list[type[BaseException]] = [FileNotFoundError]
        for mod_name in ("huggingface_hub.errors", "huggingface_hub.utils"):
            try:
                mod = __import__(mod_name, fromlist=["LocalEntryNotFoundError"])
                cls = getattr(mod, "LocalEntryNotFoundError", None)
                if (
                    isinstance(cls, type)
                    and issubclass(cls, BaseException)
                    and cls not in exc_types
                ):
                    exc_types.append(cls)
            except Exception:
                continue
        local_entry_not_found_exc = tuple(exc_types)

    try:
        local_snapshot = snapshot_download_fn(model_spec, local_files_only=True)
        if local_snapshot:
            return str(local_snapshot), "local_cache"
    except local_entry_not_found_exc as exc:
        log(
            f"local HF snapshot miss for {model_spec} "
            f"(HF_HUB_CACHE={os.environ.get('HF_HUB_CACHE', '<default>')}): {exc}; "
            "falling back to online download"
        )

    downloaded = snapshot_download_fn(model_spec, local_files_only=False)
    return str(downloaded), "online_download"


def load_voice_refs(voice_dir: Path, model: Any) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """Load optional ~/.config/agent-desktop/voice/voice-refs.json and cache ref_tokens."""
    from mlx_audio.tts.models.omnivoice.utils import create_voice_clone_prompt
    import mlx.core as mx

    refs_path = voice_dir / "voice-refs.json"
    if not refs_path.is_file():
        return {}, []

    try:
        raw = json.loads(refs_path.read_text(encoding="utf-8"))
    except Exception as exc:
        log(f"failed reading {refs_path}: {exc}; falling back to Voice Design")
        return {}, []

    if not isinstance(raw, dict):
        log(f"invalid voice-refs.json root (expected object); falling back to Voice Design")
        return {}, []

    cached: dict[str, dict[str, Any]] = {}
    loaded_slots: list[str] = []
    voice_dir_resolved = voice_dir.resolve()

    for slot in ("en", "zh"):
        entry = raw.get(slot)
        if not isinstance(entry, dict):
            continue
        rel_file = entry.get("file")
        ref_text = entry.get("text")
        if not isinstance(rel_file, str) or not rel_file.strip():
            continue
        if not isinstance(ref_text, str) or not ref_text.strip():
            continue

        candidate = Path(rel_file).expanduser()
        if not candidate.is_absolute():
            candidate = voice_dir_resolved / candidate
        try:
            resolved = candidate.resolve()
        except Exception as exc:
            log(f"could not resolve ref clip for {slot}: {exc}")
            continue
        if not resolved.is_file():
            log(f"voice ref clip for {slot} missing at {resolved}; skipping slot")
            continue

        t0 = time.perf_counter()
        toks = create_voice_clone_prompt(str(resolved), tokenizer=model.audio_tokenizer)
        mx.eval(toks)
        dt_ms = int((time.perf_counter() - t0) * 1000)
        cached[slot] = {
            "tokens": toks,
            "text": ref_text.strip(),
            "file": resolved.name,
        }
        loaded_slots.append(slot)
        log(f"cached ref-{slot} prompt tokens from {resolved.name} in {dt_ms}ms")

    return cached, loaded_slots


def main() -> int:
    global PROTO_OUT
    PROTO_OUT = _isolate_protocol_stdout()

    parser = argparse.ArgumentParser(description="OmniVoice 4-bit MLX stdio JSON worker")
    parser.add_argument("--model", default="mlx-community/OmniVoice-bf16")
    parser.add_argument("--voice-dir", default="")
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--instruct", default="female, young adult, clear, warm, natural")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()

    load_t0 = time.perf_counter()
    try:
        import mlx.core as mx
        import mlx.nn as nn
        import numpy as np
        from mlx_audio.tts.utils import load_model
    except Exception as exc:
        emit({"type": "error", "fatal": True, "message": f"failed importing MLX OmniVoice stack: {exc}"})
        return 1

    try:
        _set_mlx_cache_limit(mx, MLX_CACHE_LIMIT_BYTES)
        resolved_model_path, model_source = resolve_model_path(args.model)
        log(
            f"loading model {args.model} -> {resolved_model_path} "
            f"(source={model_source}, hf_hub_cache={os.environ.get('HF_HUB_CACHE', '<default>')}, "
            f"mlx_cache_limit_mb={MLX_CACHE_LIMIT_BYTES // (1024 * 1024)})..."
        )
        model = load_model(resolved_model_path)
        # In-memory 4-bit MLX backbone quantization; keep audio_tokenizer,
        # audio_embeddings, audio_heads, embed_tokens, and norm in full precision.
        nn.quantize(
            model.backbone,
            group_size=64,
            bits=4,
            class_predicate=lambda _p, m: isinstance(m, nn.Linear),
        )
        mx.eval(model.parameters())
        # Release pre-quantization bf16 backbone buffers before ref prompt encoding.
        _clear_mlx_cache(mx)

        sample_rate = int(getattr(model, "sample_rate", 24000) or 24000)
        voice_dir = Path(args.voice_dir).expanduser() if args.voice_dir else None
        cached_refs: dict[str, dict[str, Any]] = {}
        loaded_slots: list[str] = []
        if voice_dir is not None and voice_dir.is_dir():
            cached_refs, loaded_slots = load_voice_refs(voice_dir, model)
            _clear_mlx_cache(mx)

        mode = (
            "dual_ref"
            if ("en" in cached_refs and "zh" in cached_refs)
            else ("partial_ref" if cached_refs else "voice_design")
        )
        load_ms = int((time.perf_counter() - load_t0) * 1000)
        emit(
            {
                "type": "ready",
                "model": args.model,
                "sample_rate": sample_rate,
                "refs_loaded": loaded_slots,
                "mode": mode,
                "load_ms": load_ms,
            }
        )
    except Exception as exc:
        log(traceback.format_exc())
        emit({"type": "error", "fatal": True, "message": f"OmniVoice startup failed: {exc}"})
        return 1

    if args.verify_only:
        return 0

    default_steps = max(1, min(32, int(args.steps)))
    default_instruct = str(args.instruct or "female, young adult, clear, warm, natural")

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except Exception as exc:
            emit({"type": "error", "fatal": False, "message": f"invalid JSON request: {exc}"})
            continue

        req_type = req.get("type")
        if req_type == "ping":
            emit({"type": "pong"})
            continue
        if req_type == "shutdown":
            emit({"type": "bye"})
            return 0
        if req_type != "synthesize":
            emit({"type": "error", "fatal": False, "message": f"unknown request type: {req_type}"})
            continue

        req_id = int(req.get("id", 0))
        generation = int(req.get("generation", 0))
        text = str(req.get("text", "")).strip()
        language = str(req.get("language", "en")).strip().lower()
        if language not in ("en", "zh"):
            language = "en"
        steps = int(req.get("steps", default_steps))
        steps = max(1, min(32, steps))
        instruct = str(req.get("instruct", default_instruct) or default_instruct)

        if not text:
            emit(
                {
                    "type": "done",
                    "id": req_id,
                    "generation": generation,
                    "route": "empty",
                    "total_samples": 0,
                    "total_ms": 0,
                }
            )
            continue

        synth_t0 = time.perf_counter()
        total_samples = 0
        used_route = "voice_design"
        gen_iter: Any = None
        chunk: Any = None
        audio: Any = None
        try:
            ref_slot = cached_refs.get(language)
            if ref_slot is not None:
                used_route = f"ref-{language}"
                # Omit `language` (keeping OmniVoice's default "None") when cloning from
                # cached ref_tokens, matching tts-pilot so code-switched ZH+EN clauses
                # render naturally without forcing a single-language prompt tag.
                gen_iter = model.generate(
                    text=text,
                    ref_tokens=ref_slot["tokens"],
                    ref_text=ref_slot["text"],
                    num_steps=steps,
                )
            else:
                used_route = "voice_design"
                gen_iter = model.generate(
                    text=text,
                    language=language,
                    instruct=instruct,
                    num_steps=steps,
                )

            for chunk in gen_iter:
                audio = np.asarray(chunk.audio, dtype=np.float32).reshape(-1)
                if audio.size == 0:
                    continue
                clipped = np.clip(audio, -1.0, 1.0)
                pcm_i16 = np.rint(clipped * 32767.0).astype("<i2")
                pcm_b64 = base64.b64encode(pcm_i16.tobytes()).decode("ascii")
                chunk_sr = int(getattr(chunk, "sample_rate", sample_rate) or sample_rate)
                n_samples = int(pcm_i16.size)
                total_samples += n_samples
                emit(
                    {
                        "type": "audio",
                        "id": req_id,
                        "generation": generation,
                        "route": used_route,
                        "sample_rate": chunk_sr,
                        "encoding": "pcm_i16le",
                        "samples": n_samples,
                        "pcm_b64": pcm_b64,
                        "rtf": float(getattr(chunk, "real_time_factor", 0.0) or 0.0),
                        "gen_ms": int((time.perf_counter() - synth_t0) * 1000),
                    }
                )

            emit(
                {
                    "type": "done",
                    "id": req_id,
                    "generation": generation,
                    "route": used_route,
                    "total_samples": total_samples,
                    "total_ms": int((time.perf_counter() - synth_t0) * 1000),
                }
            )
        except Exception as exc:
            log(traceback.format_exc())
            emit(
                {
                    "type": "error",
                    "id": req_id,
                    "generation": generation,
                    "fatal": False,
                    "message": f"synthesis failed: {exc}",
                }
            )
        finally:
            # Drop references to the generator, final chunk, and zero-copy NumPy audio
            # view before clearing MLX's Metal cache so per-clause intermediates and
            # chunk.audio buffers return to the OS immediately.
            gen_iter = None
            chunk = None
            audio = None
            _clear_mlx_cache(mx)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
