#!/usr/bin/env python3
"""Laptop state-machine prototype for The AI Interviewer."""

from __future__ import annotations

import asyncio
import gc
import hashlib
import importlib
import importlib.util
import json
import os
import queue
import sys
import threading
import time

from collections import Counter
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

import matplotlib
# stream_audio_fast.py draws spectrograms with pyplot in a background
# thread; the non-GUI Agg backend must be chosen before it is imported.
matplotlib.use("Agg")
import numpy as np
import sounddevice as sd
import torch
import torch.nn as nn
import torch.nn.functional as F

from websockets.asyncio.client import connect


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

CLOTH_DIR = PROJECT_ROOT / "Cloth-Detector"
LLM_DIR = PROJECT_ROOT / "LLM"
STT_DIR = PROJECT_ROOT / "Preprocessor" / "STT"
TTS_DIR = PROJECT_ROOT / "Preprocessor" / "TTS"
AUDIO_CNN_DIR = PROJECT_ROOT / "The Audio CNN"
REPORT_DIR = PROJECT_ROOT / "Reports"

CLOTH_CHECKPOINT = CLOTH_DIR / "clothing_best_300_gray.pth"
LLM_CHECKPOINT = LLM_DIR / "checkpoints_v2" / "best.pt"
AUDIO_CNN_CHECKPOINT = AUDIO_CNN_DIR / "tiny_cnn_weights.pth"
AUDIO_CNN_STREAM_PATH = AUDIO_CNN_DIR / "stream_audio_fast.py"
STT_PREPROCESSOR_PATH = STT_DIR / "deepgram_mic_vocab_test.py"

CAMERA_INDEX = 0

CLOTHING_ANALYSIS_SECONDS = 10.0
CLOTHING_INFERENCE_INTERVAL = 0.5
POST_INTERVIEW_WAIT_SECONDS = 120.0

# Microphone settings for the Deepgram stream.
# The Audio CNN's own settings (window, step, thresholds, cooldown)
# live in stream_audio_fast.py and are used from there unchanged.
AUDIO_SAMPLE_RATE = 22050
AUDIO_STEP_SECONDS = 0.25
AUDIO_BLOCKSIZE = int(AUDIO_SAMPLE_RATE * AUDIO_STEP_SECONDS)

# AI_INTERVIEWER_AUDIO_VERBOSE=1 prints every CNN step, like the standalone script.
AUDIO_CNN_VERBOSE = os.getenv("AI_INTERVIEWER_AUDIO_VERBOSE", "0") == "1"

# Deepgram STT
# Model, endpointing, keyterms and turn-end silence are defined in
# Preprocessor/STT/deepgram_mic_vocab_test.py (shared with the standalone test).
STT_LANGUAGE = os.getenv("DEEPGRAM_LANGUAGE", "en-US")

STT_MAX_TURN_SECONDS = 30.0
MIN_TRANSCRIPT_CHARS = 10

RETRY_PROMPT_TEXT = (
    "Sorry, didn't catch that. Can you repeat?"
)

# Deepgram Aura TTS
TTS_MODEL = "aura-2-thalia-en"

GREETING_TEXT = (
    "Hello, welcome to the interview. "
    "Please introduce yourself."
)

FINAL_PROMPT_TEXT = (
    "Thank you. Is there anything else you would like to add?"
)

GOODBYE_TEXT = "Thank you, you may leave now."

DRESS_GRADES = {
    "suit": 10,
    "shirt": 8,
    "tshirt": 4,
}


# ============================================================
# STATE MACHINE
# ============================================================

class State(str, Enum):
    DRESS_ANALYZE = "DRESS ANALYZE"
    GREET = "GREET"
    HEARING_INTRO = "HEARING — INTRODUCTION"
    SPEAKING_Q1 = "SPEAKING — QUESTION 1"
    HEARING_A1 = "HEARING — ANSWER 1"
    SPEAKING_Q2 = "SPEAKING — QUESTION 2"
    HEARING_A2 = "HEARING — ANSWER 2"
    SPEAKING_Q3 = "SPEAKING — FINAL PROMPT"
    WAITING_FOR_END = "WAITING FOR END"
    THANKS = "THANKS"
    WAITING = "WAITING FOR NEXT INTERVIEW"


def state(name: State) -> None:
    print(
        f"\n{'=' * 16} STATE: {name.value} {'=' * 16}",
        flush=True,
    )


# ============================================================
# CHECKPOINT LOADER
# ============================================================

def load_torch_checkpoint(
    path: Path,
    map_location: str = "cpu",
) -> dict:

    if not path.is_file():
        raise FileNotFoundError(
            f"Required checkpoint not found: {path}"
        )

    try:
        return torch.load(
            path,
            map_location=map_location,
            weights_only=False,
        )
    except TypeError:
        return torch.load(
            path,
            map_location=map_location,
        )


# ============================================================
# CLOTHING CNN
# Grayscale 300x300
# ============================================================

def conv_block(
    cin: int,
    cout: int,
    stride: int,
) -> nn.Sequential:

    return nn.Sequential(
        nn.Conv2d(
            cin,
            cout,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False,
        ),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
    )


class TinyClothingCNN(nn.Module):

    def __init__(self, num_classes: int = 3):
        super().__init__()

        self.features = nn.Sequential(
            conv_block(1, 16, 2),
            conv_block(16, 24, 2),
            conv_block(24, 32, 2),
            conv_block(32, 48, 2),
            conv_block(48, 64, 2),
        )

        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(64, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x).flatten(1)
        return self.classifier(x)


class ClothingRunner:

    def __init__(self, checkpoint_path: Path):

        ck = load_torch_checkpoint(checkpoint_path)

        self.classes = ck["classes"]

        if (
            ck.get("image_size", 300) != 300
            or ck.get("input_channels", 1) != 1
        ):
            raise ValueError(
                "Expected the 300x300 grayscale clothing checkpoint."
            )

        self.model = TinyClothingCNN(len(self.classes))
        self.model.load_state_dict(ck["state_dict"])
        self.model.eval()

        self.grade_map = {
            key.lower(): value
            for key, value in DRESS_GRADES.items()
        }

    def unload(self) -> None:
        self.model = None
        gc.collect()

    @torch.inference_mode()
    def predict_bgr_frame(self, frame):

        import cv2

        gray = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY,
        )

        resized = cv2.resize(
            gray,
            (300, 300),
            interpolation=cv2.INTER_LINEAR,
        )

        tensor = (
            torch.from_numpy(resized.copy())
            .unsqueeze(0)
            .float()
            .div_(255.0)
        )

        logits = self.model(tensor.unsqueeze(0))
        probabilities = torch.softmax(logits, dim=1)[0]

        index = int(torch.argmax(probabilities))

        scores = {
            self.classes[i].lower(): float(probabilities[i])
            for i in range(len(self.classes))
        }

        return (
            self.classes[index].lower(),
            float(probabilities[index]),
            scores,
        )

    def analyse_for_ten_seconds(
        self,
        camera_index: int = CAMERA_INDEX,
    ):

        import cv2

        cap = cv2.VideoCapture(
            camera_index,
            cv2.CAP_V4L2,
        )

        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(camera_index)

        if not cap.isOpened():
            cap.release()
            raise RuntimeError(
                f"Cannot open camera {camera_index}. "
                "Try --camera 1."
            )

        start_time = time.monotonic()
        next_inference_at = start_time
        end_time = start_time + CLOTHING_ANALYSIS_SECONDS

        votes = Counter()
        score_sums = Counter()

        frame_count = 0
        latest_label = "analysing"
        latest_confidence = 0.0

        print(
            "Analysing clothing for 10 seconds "
            "at approximately 2 inference FPS."
        )

        try:
            while time.monotonic() < end_time:

                ok, frame = cap.read()

                if not ok:
                    time.sleep(0.01)
                    continue

                now = time.monotonic()
                remaining = max(0, end_time - now)

                if now >= next_inference_at:

                    label, confidence, _ = (
                        self.predict_bgr_frame(frame)
                    )

                    votes[label] += 1
                    score_sums[label] += confidence
                    frame_count += 1

                    latest_label = label
                    latest_confidence = confidence

                    next_inference_at += (
                        CLOTHING_INFERENCE_INTERVAL
                    )

                    after_inference = time.monotonic()

                    if next_inference_at <= after_inference:
                        next_inference_at = (
                            after_inference
                            + CLOTHING_INFERENCE_INTERVAL
                        )

                    print(
                        f"Frame {frame_count}: "
                        f"{label.upper()} "
                        f"({confidence * 100:.1f}%)",
                        flush=True,
                    )

                cv2.rectangle(
                    frame,
                    (8, 8),
                    (620, 100),
                    (25, 25, 25),
                    -1,
                )

                cv2.putText(
                    frame,
                    f"Dress: {latest_label.upper()} "
                    f"({latest_confidence * 100:.1f}%)",
                    (18, 42),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (90, 240, 120),
                    2,
                    cv2.LINE_AA,
                )

                cv2.putText(
                    frame,
                    f"Remaining: {remaining:.1f}s | "
                    f"Votes: {dict(votes)} | Q: cancel",
                    (18, 75),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.48,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )

                cv2.imshow(
                    "AI Interviewer - Dress Analysis",
                    frame,
                )

                key = cv2.waitKey(1) & 0xFF

                if key in (ord("q"), 27):
                    raise KeyboardInterrupt(
                        "Clothing analysis cancelled."
                    )

        finally:
            cap.release()
            cv2.destroyAllWindows()

        if not votes:
            raise RuntimeError(
                "No camera frames were classified."
            )

        # Majority vote; tie-break by accumulated confidence.
        dress, count = sorted(
            votes.items(),
            key=lambda item: (
                item[1],
                score_sums[item[0]],
                item[0],
            ),
            reverse=True,
        )[0]

        dress = dress.lower()
        grade = self.grade_map.get(dress, 0)

        details = {
            "vote_counts": dict(votes),
            "score_sums": dict(score_sums),
            "frames": frame_count,
            "seconds": CLOTHING_ANALYSIS_SECONDS,
        }

        print(
            f"Final dress vote: {dress.upper()} "
            f"({count}/{frame_count}); grade={grade}/10",
            flush=True,
        )

        return dress, grade, details


# ============================================================
# AUDIO CNN
# Runs the exact code in "The Audio CNN/stream_audio_fast.py":
# same model, same spectrogram, same sliding-window loop on its
# own microphone stream, in a background thread.
# ============================================================

_stream_audio_module = None


def load_stream_audio_module():
    """Import stream_audio_fast.py once (its folder name has a space)."""

    global _stream_audio_module

    if _stream_audio_module is not None:
        return _stream_audio_module

    spec = importlib.util.spec_from_file_location(
        "stream_audio_fast",
        AUDIO_CNN_STREAM_PATH,
    )

    if spec is None or spec.loader is None:
        raise RuntimeError(
            f"Could not import {AUDIO_CNN_STREAM_PATH}"
        )

    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)

    # Don't write live_debug_spectrogram.png four times a second.
    module.SAVE_DEBUG_SPECTROGRAM = os.getenv(
        "AI_INTERVIEWER_AUDIO_DEBUG", "0"
    ) == "1"

    _stream_audio_module = module
    return module


class FillerCounts:

    def __init__(self):
        self._lock = threading.Lock()
        self.likes = 0
        self.umm = 0

    def add(self, label: str):
        with self._lock:
            if label == "like":
                self.likes += 1
            elif label == "umm":
                self.umm += 1

    def snapshot(self):
        with self._lock:
            return {
                "likes": self.likes,
                "umm": self.umm,
            }


class AudioCNNMonitor:
    """
    Background Audio CNN monitor.

    Calls stream_audio_fast.run_stream() in a daemon thread. It opens its
    own microphone stream (the same as running the script by hand), so the
    CNN never depends on Deepgram's audio queue.
    """

    def __init__(self, counts: FillerCounts):

        self.stream_audio = load_stream_audio_module()
        self.counts = counts

        self.stop_event = threading.Event()

        self.thread = threading.Thread(
            target=self._worker,
            daemon=True,
            name="AudioCNNMonitor",
        )

        self.error = None
        self.count_events = True
        self._started = False

    def start(self, count_events: bool = True):

        if self._started:
            raise RuntimeError(
                "Audio CNN monitor has already been started."
            )

        self.count_events = count_events
        self._started = True
        self.thread.start()

    def stop(self):

        self.stop_event.set()

        if self.thread.is_alive():
            # run_stream checks the event after every 0.25-second read.
            self.thread.join(timeout=5.0)

        if self.thread.is_alive():
            print(
                "[Audio CNN] Warning: worker did not stop within 5 seconds.",
                flush=True,
            )

    def _on_detect(self, label: str, confidence: float):

        if self.count_events:
            self.counts.add(label)
            current = self.counts.snapshot()

            print(
                f"[Audio CNN] counted | Likes={current['likes']} "
                f"Umm={current['umm']}",
                flush=True,
            )

        else:
            print(
                "[Audio CNN] (introduction; not counted toward A1-A3)",
                flush=True,
            )

    def _worker(self):

        print(
            "[Audio CNN] Background monitor active "
            "(stream_audio_fast.run_stream).",
            flush=True,
        )

        try:
            self.stream_audio.run_stream(
                stop_event=self.stop_event,
                on_detect=self._on_detect,
                verbose=AUDIO_CNN_VERBOSE,
            )

        except Exception as exc:
            self.error = str(exc)

            print(
                f"[Audio CNN] ERROR: {exc}",
                flush=True,
            )


# ============================================================
# DEEPGRAM STT + BACKGROUND AUDIO CNN
# ============================================================

@dataclass
class HeardTurn:
    raw_text: str
    processed_text: str
    counts: dict[str, int]


def put_latest(q: queue.Queue, item: Any):
    try:
        q.put_nowait(item)

    except queue.Full:
        try:
            q.get_nowait()
        except queue.Empty:
            pass

        try:
            q.put_nowait(item)
        except queue.Full:
            pass


async def listen_until_pause(
    turn_name: str,
    api_key: str,
    preprocessor: Any,
    vocab: dict[str, str],
    count_fillers: bool = True,
) -> HeardTurn:
    """
    Listen for one turn.

    The turn ends after preprocessor.TURN_END_SILENCE_SECONDS of silence
    (short thinking pauses do not cut the speaker off) or after 30 seconds.
    Deepgram receives linear16 PCM from this function's mic stream, with
    keyterm hints for names and technical terms; the Audio CNN runs
    stream_audio_fast.run_stream() on its own stream.
    """

    stt_queue = queue.Queue(maxsize=100)
    filler_counts = FillerCounts()

    monitor = AudioCNNMonitor(filler_counts)

    stop_sender = threading.Event()

    uri = preprocessor.listen_url(
        AUDIO_SAMPLE_RATE,
        language=STT_LANGUAGE,
    )

    turn = preprocessor.TurnAssembler()

    def audio_callback(
        indata,
        frames,
        time_info,
        status,
    ):

        chunk_float32 = np.asarray(
            indata[:, 0],
            dtype=np.float32,
        ).copy()

        # Convert the same input to int16 for Deepgram's linear16 stream.
        clipped = np.clip(
            chunk_float32,
            -1.0,
            1.0,
        )

        chunk_int16 = (
            clipped * 32767.0
        ).astype(np.int16)

        put_latest(
            stt_queue,
            chunk_int16.tobytes(),
        )

    async def sender(websocket):

        while not stop_sender.is_set():

            try:
                data = await asyncio.to_thread(
                    stt_queue.get,
                    True,
                    0.25,
                )

            except queue.Empty:
                continue

            await websocket.send(data)

    async def drain_finals(websocket, seconds: float):
        """After Finalize, collect the last finalised words for a moment."""

        deadline = time.monotonic() + seconds

        while time.monotonic() < deadline:
            try:
                message = await asyncio.wait_for(
                    websocket.recv(),
                    timeout=max(0.01, deadline - time.monotonic()),
                )
            except (asyncio.TimeoutError, Exception):
                return

            try:
                turn.handle(json.loads(message))
            except (json.JSONDecodeError, TypeError):
                continue

            if not turn.pending_interim and turn.text:
                return

    print(
        f"Listening ({turn_name}). Speak after the microphone opens; "
        f"the turn ends after {preprocessor.TURN_END_SILENCE_SECONDS:.1f} s of silence. "
        f"Maximum {STT_MAX_TURN_SECONDS:.0f} seconds.",
        flush=True,
    )

    mic_started_at = None
    sender_task = None
    result_raw = ""

    try:

        async with connect(
            uri,
            additional_headers={
                "Authorization": f"Token {api_key}"
            },
            open_timeout=20,
            ping_interval=20,
            ping_timeout=20,
            max_size=None,
        ) as websocket:

            print(
                "[STT] Connected to Deepgram; opening microphone...",
                flush=True,
            )

            with sd.InputStream(
                samplerate=AUDIO_SAMPLE_RATE,
                channels=1,
                dtype="float32",
                blocksize=AUDIO_BLOCKSIZE,
                callback=audio_callback,
            ):

                # CNN runs stream_audio_fast's loop alongside STT.
                monitor.start(
                    count_events=count_fillers
                )

                mic_started_at = time.monotonic()

                print(
                    f"[STT] Microphone is live; "
                    f"{STT_MAX_TURN_SECONDS:.0f}-second timer started.",
                    flush=True,
                )

                sender_task = asyncio.create_task(
                    sender(websocket)
                )

                while True:

                    remaining = STT_MAX_TURN_SECONDS - (
                        time.monotonic() - mic_started_at
                    )

                    if remaining <= 0:

                        # Ask Deepgram to finalise what it has heard so far.
                        stop_sender.set()

                        try:
                            await websocket.send(
                                json.dumps({"type": "Finalize"})
                            )
                            await drain_finals(websocket, 2.0)
                        except Exception:
                            pass

                        result_raw = turn.best_text()

                        if result_raw:
                            print(
                                "\n[STT] 30-second limit reached; ending hearing.",
                                flush=True,
                            )
                            break

                        raise TimeoutError(
                            "No transcript received within 30 seconds."
                        )

                    if turn.complete():
                        result_raw = turn.text
                        print("", flush=True)
                        break

                    try:
                        message = await asyncio.wait_for(
                            websocket.recv(),
                            timeout=min(
                                0.2,
                                max(0.01, remaining),
                            ),
                        )

                    except asyncio.TimeoutError:
                        continue

                    try:
                        data = json.loads(message)

                    except (
                        json.JSONDecodeError,
                        TypeError,
                    ):
                        continue

                    turn.handle(data)

                    if turn.pending_interim:
                        shown = (turn.text + " " + turn.interim).strip()
                        print(
                            f"\r[STT interim] {shown[-180:]:180s}",
                            end="",
                            flush=True,
                        )

            try:
                await websocket.send(
                    json.dumps({"type": "CloseStream"})
                )
            except Exception:
                pass

        result_raw = result_raw.strip()
        processed = result_raw

        if result_raw:

            try:
                processed, changes = (
                    preprocessor.correct_text(
                        result_raw,
                        vocab,
                        turn.low_confidence_words(),
                    )
                )

                processed = processed.strip()

                if changes:
                    print(
                        f"[Preprocessor] {result_raw} -> {processed}",
                        flush=True,
                    )
                else:
                    print(
                        f"[Transcript] {processed}",
                        flush=True,
                    )

            except Exception as exc:

                print(
                    "[Preprocessor] Correction failed; "
                    f"using raw transcript: {exc}",
                    flush=True,
                )

                processed = result_raw

        # Microphone has closed before worker shutdown.
        monitor.stop()

        return HeardTurn(
            raw_text=result_raw,
            processed_text=processed,
            counts=filler_counts.snapshot(),
        )

    finally:

        stop_sender.set()

        if sender_task is not None:
            sender_task.cancel()

            await asyncio.gather(
                sender_task,
                return_exceptions=True,
            )

        monitor.stop()

        if monitor.error:
            print(
                f"[Audio CNN] warning: {monitor.error}",
                flush=True,
            )


# ============================================================
# HEARING WITH RETRIES
# ============================================================

def listen_with_retry(
    turn_name: str,
    api_key: str,
    preprocessor: Any,
    vocab: dict[str, str],
    speak,
    count_fillers: bool = True,
) -> HeardTurn:
    """
    Restart the same hearing turn if transcript is under 10 characters.

    Each attempt gets a fresh 30-second microphone session.
    Mic and Audio CNN are stopped before apology TTS plays.
    """

    while True:

        result = None
        retry_reason = None

        try:
            result = asyncio.run(
                listen_until_pause(
                    turn_name,
                    api_key,
                    preprocessor,
                    vocab,
                    count_fillers=count_fillers,
                )
            )

        except TimeoutError as exc:
            retry_reason = str(exc)

        if result is not None:

            transcript = (
                result.processed_text.strip()
            )

            if len(transcript) >= MIN_TRANSCRIPT_CHARS:
                return result

            retry_reason = (
                f"Recognized text is only "
                f"{len(transcript)} characters; "
                f"at least {MIN_TRANSCRIPT_CHARS} are required."
            )

        print(
            f"[Hearing] {retry_reason or 'No usable transcript.'}",
            flush=True,
        )

        print(
            "[Hearing] Repeating the same turn.",
            flush=True,
        )

        speak(
            RETRY_PROMPT_TEXT,
            model=TTS_MODEL,
        )


# ============================================================
# PREPROCESSOR
# ============================================================

def load_preprocessor_and_vocab():

    if not STT_PREPROCESSOR_PATH.is_file():
        raise FileNotFoundError(
            f"STT preprocessor not found: "
            f"{STT_PREPROCESSOR_PATH}"
        )

    if not (LLM_DIR / "gen_pools.py").is_file():
        raise FileNotFoundError(
            f"LLM vocabulary files not found: {LLM_DIR}"
        )

    if str(LLM_DIR) not in sys.path:
        sys.path.insert(0, str(LLM_DIR))

    spec = importlib.util.spec_from_file_location(
        "interviewer_stt_preprocessor",
        STT_PREPROCESSOR_PATH,
    )

    if spec is None or spec.loader is None:
        raise RuntimeError(
            "Could not import STT preprocessor."
        )

    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)

    module.BASE_DIR = LLM_DIR
    vocab = module.build_vocabulary()

    print(
        f"Loaded {len(vocab):,} vocabulary words.",
        flush=True,
    )

    return module, vocab


# ============================================================
# LOCAL LLM
# ============================================================

def load_llm():

    if str(LLM_DIR) not in sys.path:
        sys.path.insert(0, str(LLM_DIR))

    llm_module = importlib.import_module(
        "train_interviewer"
    )

    model, checkpoint = llm_module.load_model(
        str(LLM_CHECKPOINT),
        "cpu",
    )

    return (
        model,
        checkpoint["vocab"],
        checkpoint["cfg"],
        checkpoint.get("casing", {}),
        llm_module,
    )


def generate_question1(intro: str) -> str:

    model, vocab, cfg, casing, module = load_llm()

    try:
        question = module.run_generate(
            model,
            vocab,
            cfg,
            intro,
            temperature=0.0,
            top_k=5,
            device="cpu",
            beam=5,
            length_penalty=0.6,
            casing=casing,
        ).strip()

        return question or (
            "Could you tell me about a project you are proud of?"
        )

    finally:
        del model
        gc.collect()


def generate_question2(
    intro: str,
    q1: str,
    a1: str,
) -> str:

    model, vocab, cfg, casing, module = load_llm()

    try:
        question = module.run_generate(
            model,
            vocab,
            cfg,
            intro,
            q1=q1,
            a1=a1,
            temperature=0.0,
            top_k=5,
            device="cpu",
            beam=5,
            length_penalty=0.6,
            casing=casing,
        ).strip()

        return question or (
            "What was the most challenging part of that experience?"
        )

    finally:
        del model
        gc.collect()


# ============================================================
# GRADING AND REPORTING
# ============================================================

def answer_grade(counts: dict[str, int]) -> int:
    """
    Provisional filler-only rubric.

    Grade = 10 - likes - umm, clipped to [0, 10].
    Replace this function if you use a different rubric.
    """

    return max(
        0,
        min(
            10,
            10
            - counts.get("likes", 0)
            - counts.get("umm", 0),
        ),
    )


def describe_heard_turn(turn: HeardTurn) -> str:

    if (
        turn.raw_text
        and turn.raw_text != turn.processed_text
    ):
        return (
            f"{turn.processed_text} "
            f"[ASR raw: {turn.raw_text}]"
        )

    return turn.processed_text


def save_report(
    interviewee_number: int,
    path: Path,
    dress: str,
    dress_grade: int,
    answer_counts: list[dict[str, int]],
    answer_grades: list[int],
    conversation: list[str],
    dress_details: dict[str, Any],
):

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    answer_total = sum(answer_grades)
    overall_total = dress_grade + answer_total

    lines = [
        f"INTERVIEWEE {interviewee_number} DATA:",
        f"DRESS: {dress.upper()} GRADE: {dress_grade}/10",
    ]

    for index, (counts, grade) in enumerate(
        zip(answer_counts, answer_grades),
        start=1,
    ):

        lines.append(
            f"A{index}: Likes: {counts.get('likes', 0)} "
            f"umm: {counts.get('umm', 0)} "
            f"GRADE: {grade}/10"
        )

    lines.extend([
        "",
        f"TOTAL GRADE: {overall_total}/40",
        f"PERSONALITY GRADE (A1-A3): {answer_total}/30",
        f"DRESS GRADE: {dress_grade}/10",
        "",
        "DRESS VOTE DETAILS:",
        json.dumps(dress_details, indent=2),
        "",
        "FIND ENTIRE CONVERSATION BELOW:",
        *conversation,
        "",
    ])

    path.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )

    print(
        f"[Report] Saved: {path}",
        flush=True,
    )


def next_interviewee_number() -> int:

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    existing = []

    for path in REPORT_DIR.glob("interviewee_*.txt"):

        try:
            existing.append(
                int(path.stem.split("_")[-1])
            )
        except ValueError:
            continue

    return max(existing, default=0) + 1


# ============================================================
# INTERVIEW STATE MACHINE
# ============================================================

def run_session(
    interviewee_number: int,
    api_key: str,
    preprocessor: Any,
    vocab: dict[str, str],
    speak,
    camera_index: int,
):

    conversation = []
    answer_counts = []
    answer_grades = []

    # 1. Clothing analysis
    state(State.DRESS_ANALYZE)

    clothing_runner = ClothingRunner(
        CLOTH_CHECKPOINT
    )

    try:
        dress, dress_grade, dress_details = (
            clothing_runner.analyse_for_ten_seconds(
                camera_index
            )
        )

    finally:
        clothing_runner.unload()
        del clothing_runner
        gc.collect()

    # 2. Greeting
    state(State.GREET)

    conversation.append(
        f"INTERVIEWER: {GREETING_TEXT}"
    )

    speak(
        GREETING_TEXT,
        model=TTS_MODEL,
    )

    # 3. Introduction
    state(State.HEARING_INTRO)

    intro_turn = listen_with_retry(
        "introduction",
        api_key,
        preprocessor,
        vocab,
        speak=speak,
        count_fillers=False,
    )

    intro = intro_turn.processed_text.strip()

    conversation.append(
        "INTERVIEWEE INTRODUCTION: "
        + describe_heard_turn(intro_turn)
    )

    # 4. Question 1
    state(State.SPEAKING_Q1)

    q1 = generate_question1(intro)

    conversation.append(
        f"INTERVIEWER Q1: {q1}"
    )

    speak(
        q1,
        model=TTS_MODEL,
    )

    # 5. Answer 1
    state(State.HEARING_A1)

    a1_turn = listen_with_retry(
        "answer 1",
        api_key,
        preprocessor,
        vocab,
        speak=speak,
        count_fillers=True,
    )

    a1 = a1_turn.processed_text.strip()

    answer_counts.append(a1_turn.counts)
    answer_grades.append(
        answer_grade(a1_turn.counts)
    )

    conversation.append(
        "INTERVIEWEE A1: "
        + describe_heard_turn(a1_turn)
    )

    # 6. Question 2
    state(State.SPEAKING_Q2)

    q2 = generate_question2(
        intro,
        q1,
        a1,
    )

    conversation.append(
        f"INTERVIEWER Q2: {q2}"
    )

    speak(
        q2,
        model=TTS_MODEL,
    )

    # 7. Answer 2
    state(State.HEARING_A2)

    a2_turn = listen_with_retry(
        "answer 2",
        api_key,
        preprocessor,
        vocab,
        speak=speak,
        count_fillers=True,
    )

    answer_counts.append(a2_turn.counts)
    answer_grades.append(
        answer_grade(a2_turn.counts)
    )

    conversation.append(
        "INTERVIEWEE A2: "
        + describe_heard_turn(a2_turn)
    )

    # 8. Fixed final prompt.
    # Current LLM script supports two generated question stages.
    state(State.SPEAKING_Q3)

    conversation.append(
        f"INTERVIEWER FINAL PROMPT: {FINAL_PROMPT_TEXT}"
    )

    speak(
        FINAL_PROMPT_TEXT,
        model=TTS_MODEL,
    )

    # 9. Final response.
    # Transcript is kept for report; it is not fed back into LLM.
    state(State.WAITING_FOR_END)

    a3_turn = listen_with_retry(
        "final response / waiting for end",
        api_key,
        preprocessor,
        vocab,
        speak=speak,
        count_fillers=True,
    )

    answer_counts.append(a3_turn.counts)
    answer_grades.append(
        answer_grade(a3_turn.counts)
    )

    conversation.append(
        "INTERVIEWEE A3 (not fed to LLM): "
        + describe_heard_turn(a3_turn)
    )

    # 10. Save report and say goodbye.
    state(State.THANKS)

    conversation.append(
        f"INTERVIEWER: {GOODBYE_TEXT}"
    )

    report_path = (
        REPORT_DIR
        / f"interviewee_{interviewee_number}.txt"
    )

    save_report(
        interviewee_number,
        report_path,
        dress,
        dress_grade,
        answer_counts,
        answer_grades,
        conversation,
        dress_details,
    )

    speak(
        GOODBYE_TEXT,
        model=TTS_MODEL,
    )

    print(
        "Session complete.",
        flush=True,
    )


# ============================================================
# PROJECT VALIDATION
# ============================================================

def verify_paths():

    required = [
        CLOTH_CHECKPOINT,
        AUDIO_CNN_CHECKPOINT,
        AUDIO_CNN_STREAM_PATH,
        LLM_CHECKPOINT,
        LLM_DIR / "train_interviewer.py",
        LLM_DIR / "generate_data_v3.py",
        LLM_DIR / "gen_pools.py",
        LLM_DIR / "gen_projects.py",
        LLM_DIR / "gen_work.py",
        STT_PREPROCESSOR_PATH,
        TTS_DIR / "deepgram_tts.py",
    ]

    missing = [
        str(path)
        for path in required
        if not path.is_file()
    ]

    if missing:
        raise FileNotFoundError(
            "Required project files are missing:\n  - "
            + "\n  - ".join(missing)
        )


# ============================================================
# MAIN
# ============================================================

def main():

    import argparse

    parser = argparse.ArgumentParser(
        description="Laptop prototype of the AI interviewer."
    )

    parser.add_argument(
        "--camera",
        type=int,
        default=CAMERA_INDEX,
        help="Camera index. Default 0.",
    )

    parser.add_argument(
        "--once",
        action="store_true",
        help="Run one interview, then exit.",
    )

    args = parser.parse_args()

    api_key = os.getenv("DEEPGRAM_API_KEY")

    if not api_key:
        raise SystemExit(
            'Set DEEPGRAM_API_KEY first: '
            'export DEEPGRAM_API_KEY="YOUR_NEW_KEY"'
        )

    verify_paths()

    print(
        "Project root:",
        PROJECT_ROOT,
    )

    print(
        "Loading transcript preprocessor vocabulary...",
        flush=True,
    )

    preprocessor, vocab = (
        load_preprocessor_and_vocab()
    )

    print(
        "Loading Audio CNN (stream_audio_fast.py)...",
        flush=True,
    )

    load_stream_audio_module()

    if str(TTS_DIR) not in sys.path:
        sys.path.insert(0, str(TTS_DIR))

    from deepgram_tts import speak

    interviewee_number = next_interviewee_number()

    print("\nAI interviewer ready.", flush=True)

    print(
        "Initial state: DRESS ANALYZE. "
        "Person-detection state is skipped.",
        flush=True,
    )

    print(
        "Press Ctrl+C to stop. Press Q in the camera window "
        "to cancel clothing analysis.",
        flush=True,
    )

    while True:

        run_session(
            interviewee_number,
            api_key,
            preprocessor,
            vocab,
            speak,
            args.camera,
        )

        if args.once:
            break

        interviewee_number += 1

        state(State.WAITING)

        print(
            f"Next session begins in "
            f"{POST_INTERVIEW_WAIT_SECONDS:.0f} seconds.",
            flush=True,
        )

        time.sleep(
            POST_INTERVIEW_WAIT_SECONDS
        )


if __name__ == "__main__":

    try:
        main()

    except KeyboardInterrupt:
        print(
            "\nIntegrator stopped by user.",
            flush=True,
        )

    except Exception as exc:
        print(
            f"\nFATAL: {exc}",
            file=sys.stderr,
            flush=True,
        )
        raise