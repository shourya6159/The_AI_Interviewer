#!/usr/bin/env python3
"""Check the firmware's C model code against the original Python/PyTorch code, on the laptop.

Compiles ESP/src/models/*.c + ESP/src/model_data/*.c with gcc (no ESP32 needed) and compares:
  * clothing CNN probabilities         vs Integrator/integrator.py ClothingRunner
  * OpenCV-style resize + clothing CNN vs cv2.resize + PyTorch
  * mel-spectrogram image + Audio CNN  vs "The Audio CNN/stream_audio_fast.py"
  * generated interview questions      vs LLM/train_interviewer.py run_generate (beam 5)
  * transcript correction              vs Preprocessor/STT/deepgram_mic_vocab_test.py correct_text

    python3 ESP/tools/export_models.py      # first, after any retraining
    python3 ESP/tools/host_test/verify.py
"""
from __future__ import annotations

import importlib.util
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ESP = HERE.parents[1]
ROOT = ESP.parent
BIN = HERE / "build" / "host_test"

FAILURES: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"{'PASS' if ok else 'FAIL'} | {name}" + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILURES.append(name)


def import_path(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def build() -> None:
    BIN.parent.mkdir(parents=True, exist_ok=True)
    sources = [str(HERE / "host_test.c")]
    sources += sorted(str(p) for p in (ESP / "src" / "models").glob("*.c"))
    sources += sorted(str(p) for p in (ESP / "src" / "model_data").glob("*.c"))
    cmd = ["gcc", "-O2", "-std=gnu11", "-Wall", "-Wno-unused-function", "-o", str(BIN), *sources, "-lm"]
    print("Building:", " ".join(Path(c).name if c.endswith(".c") else c for c in cmd))
    subprocess.run(cmd, check=True)


def run(*args: str, stdin: str | None = None) -> str:
    return subprocess.run([str(BIN), *args], input=stdin, capture_output=True, text=True, check=True).stdout


# ----------------------------------------------------------------------------- clothing
def test_clothing(tmp: Path) -> None:
    import cv2
    integrator = import_path("integrator_mod", ROOT / "Integrator" / "integrator.py")
    runner = integrator.ClothingRunner(integrator.CLOTH_CHECKPOINT)
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[0:300, 0:300] / 300.0
    images = [rng.random((300, 300)), (np.sin(xx * 9) * np.cos(yy * 5) + 1) / 2,
              np.clip(yy + 0.2 * rng.standard_normal((300, 300)), 0, 1)]
    worst = 0.0
    for i, img in enumerate(images):
        img = img.astype(np.float32)
        path = tmp / f"cloth{i}.f32"
        img.tofile(path)
        c_probs = np.array(run("cloth", str(path)).split(), dtype=np.float64)
        with torch.inference_mode():
            logits = runner.model(torch.from_numpy(img)[None, None])
            py_probs = torch.softmax(logits, 1)[0].numpy()
        worst = max(worst, float(np.abs(c_probs - py_probs).max()))
    check("clothing CNN matches PyTorch", worst < 1e-4, f"max prob diff {worst:.2e}")

    worst, agree = 0.0, 0
    for i in range(3):
        frame = (rng.random((480, 640)) * 255).astype(np.uint8) if i == 0 else \
            cv2.GaussianBlur((rng.random((480, 640)) * 255).astype(np.uint8), (0, 0), 6 + 4 * i)
        path = tmp / f"frame{i}.u8"
        frame.tofile(path)
        c_probs = np.array(run("clothraw", str(path), "640", "480").split(), dtype=np.float64)
        bgr = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        _, _, scores = runner.predict_bgr_frame(bgr)
        py_probs = np.array([scores[c] for c in runner.classes], dtype=np.float64)
        worst = max(worst, float(np.abs(c_probs - py_probs).max()))
        agree += int(c_probs.argmax() == py_probs.argmax())
    check("640x480 frame resize + CNN matches cv2 + PyTorch", worst < 5e-3 and agree == 3,
          f"max prob diff {worst:.2e}, same class {agree}/3")


# ----------------------------------------------------------------------------- audio CNN
def test_audio(tmp: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    stream = import_path("stream_audio_fast", ROOT / "The Audio CNN" / "stream_audio_fast.py")
    stream.SAVE_DEBUG_SPECTROGRAM = False
    sr = 22050
    t = np.arange(sr) / sr
    rng = np.random.default_rng(1)
    signals = {
        "tone": 0.1 * np.sin(2 * np.pi * 440 * t),
        "noise": 0.05 * rng.standard_normal(sr),
        "chirp": 0.2 * np.sin(2 * np.pi * (100 + 1500 * t) * t),
        "umm-like hum": 0.15 * np.sin(2 * np.pi * 140 * t) * np.exp(-((t - 0.5) ** 2) / 0.05)
                        + 0.1 * np.sin(2 * np.pi * 280 * t) * np.exp(-((t - 0.5) ** 2) / 0.05),
        "speech-like": 0.1 * rng.standard_normal(sr) * (0.5 + 0.5 * np.sin(2 * np.pi * 4 * t)),
    }
    img_diffs, prob_diffs, agree = [], [], 0
    for name, sig in signals.items():
        sig = sig.astype(np.float32)
        path = tmp / f"audio_{name.replace(' ', '_')}.f32"
        sig.tofile(path)
        c_probs = np.array(run("audio", str(path)).split(), dtype=np.float64)
        c_img = np.fromfile(str(path) + ".img", dtype=np.float32).reshape(64, 64)
        tensor = stream.audio_to_tensor(sig)
        with torch.inference_mode():
            py_probs = torch.softmax(stream.model(tensor), 1)[0].numpy()
        py_img = tensor[0, 0].numpy()
        img_diffs.append(float(np.abs(c_img - py_img).mean() * 255))
        prob_diffs.append(float(np.abs(c_probs - py_probs).max()))
        agree += int(c_probs.argmax() == py_probs.argmax())
    check("mel spectrogram image matches librosa + matplotlib", max(img_diffs) < 1.0,
          f"mean |diff| per pixel {max(img_diffs):.3f} grey levels (of 255)")
    check("Audio CNN probabilities match PyTorch", max(prob_diffs) < 0.02 and agree == len(signals),
          f"max prob diff {max(prob_diffs):.2e}, same class {agree}/{len(signals)}")


# ----------------------------------------------------------------------------- LM
def test_lm() -> None:
    sys.path.insert(0, str(ROOT / "LLM"))
    lm = importlib.import_module("train_interviewer")
    model, ck = lm.load_model(str(ROOT / "LLM" / "checkpoints_v2" / "best.pt"), "cpu")
    cases = [
        ("Hello, I am Shourya Sharma. I am a third year electronics student at IIT Guwahati. "
         "I built a line follower robot using an STM32.", None, None),
        ("Hi, I'm Tanishq Monga. I did an internship at NVIDIA working on FPGA verification.", None, None),
        ("My name is Rohit. I like robotics and I made a drone with a PID controller.", None, None),
        ("I am Kaushik Joshi, a final year student. I worked on an IoT weather station with ESP32.",
         "What sensors did you use in the weather station?",
         "I used a BME280 for temperature and humidity and sent the data over WiFi."),
        ("Hello I am Dhruv. I am interested in VLSI and designed a RISC-V processor in Verilog.",
         "How did you verify the processor design?",
         "I wrote testbenches in SystemVerilog and ran simulations."),
    ]
    stdin = "".join(f"{i}\t{q or ''}\t{a or ''}\n" for i, q, a in cases)
    c_out = run("lm", stdin=stdin).splitlines()
    same = 0
    for (intro, q1, a1), c_q in zip(cases, c_out):
        py_q = lm.run_generate(model, ck["vocab"], ck["cfg"], intro, q1=q1, a1=a1, temperature=0.0, top_k=5,
                               device="cpu", beam=5, length_penalty=0.6, casing=ck.get("casing", {}))
        if py_q == c_q:
            same += 1
        else:
            print(f"   python: {py_q}\n   C     : {c_q}")
    print(f"   e.g. Q1: {c_out[0]}\n        Q2: {c_out[3]}")
    check("interview LM questions match PyTorch beam search", same == len(cases), f"{same}/{len(cases)} identical")


# ----------------------------------------------------------------------------- transcript correction
def test_textfix() -> None:
    stt = import_path("stt_pre", ROOT / "Preprocessor" / "STT" / "deepgram_mic_vocab_test.py")
    stt.BASE_DIR = ROOT / "LLM"
    vocab = stt.build_vocabulary()
    cases = [
        ("I am Shada.", None), ("Hello, I'm Tanis Monka.", None), ("I am Sharia Sharma.", None),
        ("My name is Shaurya Joshi and I like robots.", None),
        ("I'm currently doing an internship.", None),
        ("I wrote it in verilogg .", set()), ("I wrote it in verilogg .", {"verilogg"}),
        ("we used a mosfett driver and a kicad layout...  then tested it", None),
        ("I am Rohitt Sharmaa, I built a quadcoptr with an stm32 board", None),
        ("I’m Pawan, I worked on nvidea gpus", None),
        ("The robott   uses lidar , and slam .", {"robott"}),
        ("i am kaushik and my project was a weather staton", None),
    ]
    lines = "".join(f"{t}\t{'-' if low is None else ' '.join(sorted(low)) or 'NONE_'}\n" for t, low in cases)
    c_out = run("fix", stdin=lines).splitlines()
    same = 0
    for (text, low), c_text in zip(cases, c_out):
        py_text, _ = stt.correct_text(text, vocab, low)
        if py_text == c_text:
            same += 1
        else:
            print(f"   input : {text}\n   python: {py_text}\n   C     : {c_text}")
    check("transcript correction matches Python", same == len(cases), f"{same}/{len(cases)} identical")


def main() -> None:
    build()
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        test_clothing(tmp)
        test_audio(tmp)
    test_lm()
    test_textfix()
    if FAILURES:
        raise SystemExit(f"\n{len(FAILURES)} check(s) failed: {', '.join(FAILURES)}")
    print("\nAll checks passed: the firmware models behave like the Python originals.")


if __name__ == "__main__":
    main()
