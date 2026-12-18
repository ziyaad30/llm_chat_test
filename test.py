from __future__ import annotations

import argparse
import base64
import io
import json
import mimetypes
import sys
import time
from pathlib import Path

import app


def make_image_url(path: Path) -> str:
    """Prepare the image using the same resize settings as app.py."""
    from PIL import Image

    raw = path.read_bytes()
    mime = mimetypes.guess_type(path.name)[0] or "image/png"

    with Image.open(io.BytesIO(raw)) as source:
        width, height = source.size
        if app.IMAGE_SCALE >= 1.0:
            payload = raw
            output_mime = mime
        else:
            target = (
                max(1, round(width * app.IMAGE_SCALE)),
                max(1, round(height * app.IMAGE_SCALE)),
            )
            mode = "RGBA" if "A" in source.getbands() else "RGB"
            image = source.convert(mode)
            import scalerack

            resized = scalerack.lanczos(image, width=target[0], height=target[1])
            output = io.BytesIO()
            resized.save(output, format="PNG", optimize=False)
            payload = output.getvalue()
            output_mime = "image/png"
            print(
                f"Image resize: {width}x{height} -> "
                f"{target[0]}x{target[1]} ({app.IMAGE_SCALE:.0%}, Lanczos)"
            )

    return f"data:{output_mime};base64,{base64.b64encode(payload).decode('ascii')}"


def print_result(label: str, result: dict) -> None:
    choices = result.get("choices") or []
    choice = choices[0] if choices else {}
    message = (choice or {}).get("message") or {}
    answer = app._completion_text(result).strip()

    print(f"\n--- {label} RESULT ---")
    print("finish_reason:", (choice or {}).get("finish_reason"))
    print("usage:", json.dumps(result.get("usage"), ensure_ascii=False))
    print("message content type:", type(message.get("content")).__name__)
    print("message content:", repr(message.get("content"))[:1200])

    logprobs = (choice or {}).get("logprobs")
    if logprobs:
        content = logprobs.get("content") if isinstance(logprobs, dict) else None
        if content:
            first = content[:5]
            print("first token logprobs:", json.dumps(first, ensure_ascii=False)[:1600])
        else:
            print("logprobs:", repr(logprobs)[:800])
    else:
        print("logprobs: unavailable")

    if answer:
        print("EXTRACTED ANSWER:")
        print(answer[:2000])
    else:
        print("EXTRACTED ANSWER: <EMPTY>")


def run_test(llm, label: str, messages: list[dict]) -> dict:
    print(f"\n{'=' * 18} {label} {'=' * 18}")
    print("Calling create_chat_completion(stream=False)...")
    started = time.perf_counter()

    result = llm.create_chat_completion(
        messages=messages,
        max_tokens=app.MAX_TOKENS,
        temperature=app.TEMPERATURE,
        top_p=app.TOP_P,
        repeat_penalty=app.REPEAT_PENALTY,
        stream=False,
    )

    print(f"Elapsed: {time.perf_counter() - started:.2f}s")
    print_result(label, result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Console-only Qwen Q8 text and image generation diagnostic."
    )
    parser.add_argument(
        "image",
        nargs="?",
        help="Image path. If omitted, the script asks for one after the text test.",
    )
    args = parser.parse_args()

    print("Qwen console diagnostic")
    print("Model:     ", app.MODEL_PATH)
    print("MMProj:    ", app.MMPROJ_PATH)
    print("Context:   ", app.N_CTX)
    print("GPU layers:", app.N_GPU_LAYERS)
    print("Batch:     ", app.N_BATCH)
    print("Image scale:", app.IMAGE_SCALE)
    print("\nLoading model with the same get_model() used by app.py...")

    try:
        llm = app.get_model()
    except Exception as exc:
        print(f"\nMODEL LOAD FAILED: {type(exc).__name__}: {exc}")
        return 1

    print("Model loaded.")

    system = {"role": "system", "content": app.SYSTEM_PROMPT}
    try:
        run_test(
            llm,
            "TEXT ONLY",
            [
                system,
                {"role": "user", "content": "Reply with exactly: Q8 WORKS"},
            ],
        )
    except Exception as exc:
        print(f"TEXT TEST FAILED: {type(exc).__name__}: {exc}")
        return 2

    image_arg = args.image
    if image_arg is None:
        image_arg = input("\nImage file path (Enter to skip image test): ").strip()

    if not image_arg:
        print("\nImage test skipped.")
        return 0

    image_path = Path(image_arg.strip('"')).expanduser()
    if not image_path.is_file():
        print(f"\nIMAGE NOT FOUND: {image_path}")
        return 3

    try:
        image_url = make_image_url(image_path)
        image_messages = [
            system,
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Describe the image."},
                    {"type": "image_url", "image_url": {"url": image_url}},
                ],
            },
        ]
        run_test(llm, "IMAGE + TEXT", image_messages)
    except Exception as exc:
        print(f"IMAGE TEST FAILED: {type(exc).__name__}: {exc}")
        return 4

    print("\nDiagnostic finished.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
