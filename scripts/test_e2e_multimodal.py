#!/usr/bin/env python3
"""
End-to-end test of the Gemma 4 CLI (`generate`, `chat` REPL) and OpenAI-compatible
HTTP API server (`serve`) with real PNG image and WAV audio multimodal inputs.
"""

import base64
import json
import math
import struct
import subprocess
import tempfile
import time
import urllib.request
import wave
import zlib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
RUST_BIN = REPO_ROOT / "target" / "release" / "gemma4"
E2B_DIR = REPO_ROOT / "dummy_models" / "dummy_gemma4_e2b"
MOE_DIR = REPO_ROOT / "dummy_models" / "dummy_gemma4_26b_a4b"


def write_test_png(path: Path, width: int = 32, height: int = 32) -> bytes:
    """Write a valid 8-bit RGB PNG file using stdlib zlib."""
    def chunk(ctype: bytes, data: bytes) -> bytes:
        c = ctype + data
        return struct.pack(">I", len(data)) + c + struct.pack(">I", zlib.crc32(c) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    raw = bytearray()
    for y in range(height):
        raw.append(0)  # filter None
        for x in range(width):
            raw.extend([(x * 8) % 256, (y * 8) % 256, ((x + y) * 4) % 256])
    idat = zlib.compress(bytes(raw))
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b"")
    path.write_bytes(png)
    return png


def write_test_wav(path: Path, duration_s: float = 0.25, sr: int = 16000) -> bytes:
    """Write a 16-bit PCM mono 16kHz WAV file with a 440Hz sine wave."""
    n_samples = int(duration_s * sr)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        frames = bytearray()
        for i in range(n_samples):
            val = int(16000 * math.sin(2.0 * math.pi * 440.0 * i / sr))
            frames.extend(struct.pack("<h", val))
        wf.writeframes(bytes(frames))
    return path.read_bytes()


def http_json(url: str, payload: dict | None = None) -> dict:
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"} if data else {},
    )
    with urllib.request.urlopen(req, timeout=15) as resp:
        assert resp.status == 200, f"HTTP {resp.status} for {url}"
        return json.loads(resp.read().decode())


def http_sse(url: str, payload: dict) -> list[str]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    lines = []
    with urllib.request.urlopen(req, timeout=15) as resp:
        assert resp.status == 200
        for raw in resp:
            s = raw.decode().strip()
            if s.startswith("data: "):
                lines.append(s[6:])
    return lines


def main() -> None:
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        png_path = td_path / "test.png"
        wav_path = td_path / "test.wav"
        png_bytes = write_test_png(png_path, 32, 32)
        wav_bytes = write_test_wav(wav_path, 0.25)

        # 1. CLI `generate` (CPU & GPU, multimodal image + audio on E2B, image on 26B-A4B)
        for dev in ("cpu", "gpu"):
            proc = subprocess.run(
                [
                    str(RUST_BIN), "generate",
                    "--model", str(E2B_DIR),
                    "--prompt", "describe this image and audio",
                    "--image", str(png_path),
                    "--audio", str(wav_path),
                    "--device", dev,
                    "--max-tokens", "8",
                ],
                capture_output=True, text=True, check=True,
            )
            print(f"[PASS] CLI generate E2B image+audio ({dev}): stdout={proc.stdout.strip()!r}")

        proc = subprocess.run(
            [
                str(RUST_BIN), "generate",
                "--model", str(MOE_DIR),
                "--prompt", "what do you see",
                "--image", str(png_path),
                "--device", "gpu",
                "--max-tokens", "8",
            ],
            capture_output=True, text=True, check=True,
        )
        print(f"[PASS] CLI generate 26B-A4B MoE+image (gpu): stdout={proc.stdout.strip()!r}")

        # 2. CLI `chat` REPL with /image, /audio, message, /reset, /quit
        repl_input = f"/image {png_path}\n/audio {wav_path}\nhello world\n/reset\nhi again\n/quit\n"
        proc = subprocess.run(
            [
                str(RUST_BIN), "chat",
                "--model", str(E2B_DIR),
                "--device", "cpu",
                "--max-tokens", "6",
            ],
            input=repl_input, capture_output=True, text=True, check=True,
        )
        assert "Attached image" in proc.stdout
        assert "Attached audio" in proc.stdout
        assert "Conversation reset." in proc.stdout
        print("[PASS] CLI chat REPL (text + /image + /audio + /reset + /quit)")

        # 3. OpenAI-compatible HTTP server (`serve`)
        port = 18089
        srv = subprocess.Popen(
            [
                str(RUST_BIN), "serve",
                "--model", str(E2B_DIR),
                "--host", "127.0.0.1",
                "--port", str(port),
                "--device", "gpu",
                "--model-name", "gemma-4-e2b-dummy",
            ],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        try:
            base = f"http://127.0.0.1:{port}"
            for _ in range(50):
                try:
                    h = http_json(f"{base}/health")
                    if h.get("status") == "ok":
                        break
                except Exception:
                    time.sleep(0.1)
            else:
                raise RuntimeError("server did not start in time")
            print("[PASS] Server GET /health")

            models = http_json(f"{base}/v1/models")
            assert models["object"] == "list"
            assert models["data"][0]["id"] == "gemma-4-e2b-dummy"
            print("[PASS] Server GET /v1/models")

            # Legacy /v1/completions
            cmpl = http_json(
                f"{base}/v1/completions",
                {"model": "gemma-4-e2b-dummy", "prompt": "hello world", "max_tokens": 6},
            )
            assert cmpl["object"] == "text_completion"
            assert len(cmpl["choices"]) == 1
            print("[PASS] Server POST /v1/completions (non-streaming)")

            # Streaming /v1/completions
            sse = http_sse(
                f"{base}/v1/completions",
                {"model": "gemma-4-e2b-dummy", "prompt": "hello", "max_tokens": 5, "stream": True},
            )
            assert sse[-1] == "[DONE]"
            print(f"[PASS] Server POST /v1/completions (SSE stream, {len(sse)} events)")

            # Multimodal /v1/chat/completions (base64 PNG + base64 WAV + text)
            img_b64 = base64.b64encode(png_bytes).decode()
            wav_b64 = base64.b64encode(wav_bytes).decode()
            chat_payload = {
                "model": "gemma-4-e2b-dummy",
                "max_tokens": 6,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "describe this"},
                            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img_b64}"}},
                            {"type": "input_audio", "input_audio": {"data": wav_b64, "format": "wav"}},
                        ],
                    }
                ],
            }
            chat_resp = http_json(f"{base}/v1/chat/completions", chat_payload)
            assert chat_resp["object"] == "chat.completion"
            assert chat_resp["choices"][0]["message"]["role"] == "assistant"
            assert chat_resp["usage"]["prompt_tokens"] > 0
            print("[PASS] Server POST /v1/chat/completions (multimodal image+audio+text, non-streaming)")

            # Streaming multimodal /v1/chat/completions
            chat_payload["stream"] = True
            chat_sse = http_sse(f"{base}/v1/chat/completions", chat_payload)
            assert chat_sse[-1] == "[DONE]"
            first_chunk = json.loads(chat_sse[0])
            assert first_chunk["object"] == "chat.completion.chunk"
            assert first_chunk["choices"][0]["delta"]["role"] == "assistant"
            print(f"[PASS] Server POST /v1/chat/completions (multimodal SSE stream, {len(chat_sse)} events)")
        finally:
            srv.terminate()
            srv.wait(timeout=5)

    print("\nALL END-TO-END CLI, REPL, AND OPENAI SERVER MULTIMODAL TESTS PASSED!")


if __name__ == "__main__":
    main()
