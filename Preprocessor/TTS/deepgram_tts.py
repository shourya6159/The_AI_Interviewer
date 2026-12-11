#!/usr/bin/env python3
"""
Deepgram Aura text-to-speech helper for the AI interviewer.

Usage from another Python file:
    from deepgram_tts import speak
    speak("Hello, welcome to the interview.")

Requires DEEPGRAM_API_KEY in the environment.
"""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path

import requests
import sounddevice as sd
import soundfile as sf


# ==================================================
# CONFIGURATION
# ==================================================

API_URL = "https://api.deepgram.com/v1/speak"

DEFAULT_MODEL = "aura-2-thalia-en"

SAMPLE_RATE = 24000

# Cache WAV files next to this script.
# Repeated static prompts can then play without another API request.
CACHE_DIR = Path(__file__).resolve().parent / "cache"


# ==================================================
# DEEPGRAM TEXT-TO-SPEECH
# ==================================================

def synthesize(
    text: str,
    model: str = DEFAULT_MODEL,
    use_cache: bool = True,
) -> Path:
    """
    Convert text to speech through Deepgram Aura.

    Returns the path to the generated WAV file.
    """

    text = (text or "").strip()

    if not text:
        raise ValueError("TTS text cannot be empty.")

    api_key = os.getenv("DEEPGRAM_API_KEY")

    if not api_key:
        raise RuntimeError(
            "DEEPGRAM_API_KEY is missing.\n"
            "Set it in your terminal before starting the interviewer."
        )

    CACHE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Unique cache filename for this voice and text.
    cache_key = hashlib.sha256(
        f"{model}\0{text}".encode("utf-8")
    ).hexdigest()

    output_path = CACHE_DIR / f"{cache_key}.wav"

    # Reuse existing audio for identical prompts.
    if (
        use_cache
        and output_path.is_file()
        and output_path.stat().st_size > 44
    ):
        return output_path

    params = {
        "model": model,
        "encoding": "linear16",
        "sample_rate": SAMPLE_RATE,
        "container": "wav",
    }

    headers = {
        "Authorization": f"Token {api_key}",
        "Content-Type": "application/json",
        "Accept": "audio/wav",
    }

    print("[TTS] Sending text to Deepgram...", flush=True)

    try:
        response = requests.post(
            API_URL,
            params=params,
            headers=headers,
            json={"text": text},
            timeout=(10, 120),
        )

    except requests.RequestException as exc:
        raise RuntimeError(
            f"Deepgram TTS connection failed: {exc}"
        ) from exc

    if not response.ok:
        raise RuntimeError(
            f"Deepgram TTS returned HTTP "
            f"{response.status_code}:\n"
            f"{response.text[:1500]}"
        )

    if not response.content:
        raise RuntimeError(
            "Deepgram TTS returned an empty audio response."
        )

    # Save the returned WAV.
    output_path.write_bytes(response.content)

    # Check that the result is readable audio.
    try:
        sf.info(str(output_path))

    except Exception as exc:
        output_path.unlink(missing_ok=True)

        raise RuntimeError(
            "Deepgram returned audio that could not be "
            "read as WAV. Check the encoding/container settings."
        ) from exc

    print(
        f"[TTS] Audio generated: {output_path.name}",
        flush=True,
    )

    return output_path


# ==================================================
# PLAY AUDIO THROUGH THE DEFAULT SPEAKER
# ==================================================

def play_wav(path: str | Path) -> None:
    """Play a WAV file and wait until playback finishes."""

    audio, sample_rate = sf.read(
        str(path),
        dtype="float32",
        always_2d=True,
    )

    if audio.size == 0:
        raise RuntimeError(
            f"Audio file is empty: {path}"
        )

    print("[TTS] Playing speech...", flush=True)

    try:
        sd.play(
            audio,
            samplerate=sample_rate,
            blocking=True,
        )

    except Exception as exc:
        raise RuntimeError(
            "Could not play TTS audio through the default "
            f"output device: {exc}"
        ) from exc

    print("[TTS] Playback finished.", flush=True)


# ==================================================
# PUBLIC FUNCTION FOR THE INTEGRATOR
# ==================================================

def speak(
    text: str,
    model: str = DEFAULT_MODEL,
    use_cache: bool = True,
) -> Path:
    """
    Generate and play speech.

    The integrator calls this function for greetings,
    interview questions and the final thank-you message.

    Returns the WAV file path.
    """

    print(f"[TTS] {text}", flush=True)

    audio_path = synthesize(
        text,
        model=model,
        use_cache=use_cache,
    )

    play_wav(audio_path)

    return audio_path


# ==================================================
# STANDALONE TEST
# ==================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Test Deepgram Aura text-to-speech."
    )

    parser.add_argument(
        "text",
        nargs="*",
        help="Text to synthesize and play.",
    )

    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help="Deepgram voice model.",
    )

    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Generate new audio instead of reusing cached audio.",
    )

    args = parser.parse_args()

    text = (
        " ".join(args.text).strip()
        or "Hello, welcome to the interview. "
           "Please introduce yourself."
    )

    try:
        speak(
            text,
            model=args.model,
            use_cache=not args.no_cache,
        )

    except (RuntimeError, ValueError) as exc:
        parser.exit(1, f"\nERROR: {exc}\n")


if __name__ == "__main__":
    main()
