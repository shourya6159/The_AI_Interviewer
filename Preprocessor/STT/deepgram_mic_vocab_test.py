#!/usr/bin/env python3
"""Live Deepgram microphone transcription + conservative vocabulary correction.

Used two ways:
  * standalone:  python deepgram_mic_vocab_test.py            (live microphone test)
                 python deepgram_mic_vocab_test.py --test-corrections   (offline, no mic/API)
  * imported by Integrator/integrator.py for the interview's hearing turns.

What it does to make the transcript fit the small interview LLM:
  1. Keyterm prompting: names and technical terms the LLM knows are sent to
     Deepgram Nova-3 as `keyterm` hints, so they are recognised correctly in the
     first place (the biggest single improvement).
  2. Turn assembly: a speaking turn ends only after TURN_END_SILENCE_SECONDS of
     real silence, not at Deepgram's first short pause, so a candidate who
     pauses to think is not cut off mid-answer.
  3. Correction: the vocabulary is the LLM's own vocabulary
     (interviewer_vocab.txt) plus every word in the data generators. Names after
     "I'm"/"I am" are matched against the name pools; other out-of-vocabulary
     words are fuzzy-corrected only if Deepgram was unsure of them (word
     confidence below LOW_CONFIDENCE) and there is one clear close candidate.
"""
from __future__ import annotations

import ast
import asyncio
import json
import os
import queue
import re
import sys
import textwrap
import threading
import time
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlencode

from rapidfuzz import fuzz, process
from rapidfuzz.distance import Levenshtein

SCRIPT_DIR = Path(__file__).resolve().parent
SOURCE_FILES = (
    "generate_data_v3.py",
    "gen_pools.py",
    "gen_projects.py",
    "gen_work.py",
)


def _find_generator_dir() -> Path:
    """The generator files live in <project>/LLM; also accept them beside this script."""
    for candidate in (SCRIPT_DIR, SCRIPT_DIR.parent.parent / "LLM"):
        if all((candidate / name).is_file() for name in SOURCE_FILES):
            return candidate
    return SCRIPT_DIR


# The integrator overrides this with the project's LLM folder.
BASE_DIR = _find_generator_dir()

# Exact vocabulary of the trained interview LLM (same order as its checkpoint).
LLM_VOCAB_FILE = SCRIPT_DIR / "interviewer_vocab.txt"

# ----------------------------------------------------------------------------- Deepgram settings
STT_MODEL = "nova-3"
SAMPLE_RATE = 16000
CHANNELS = 1
BLOCK_FRAMES = 1600  # 100 ms at 16 kHz
QUEUE_BLOCKS = 50

# Deepgram finalises a phrase after ENDPOINTING_MS of silence; the turn itself
# only ends after TURN_END_SILENCE_SECONDS with no new words.
ENDPOINTING_MS = 300
UTTERANCE_END_MS = 1000
TURN_END_SILENCE_SECONDS = 1.8
# If an interim phrase never gets finalised, give up waiting after this long.
PENDING_INTERIM_GRACE_SECONDS = 1.5

# Words Deepgram reports with at least this confidence are never fuzzy-corrected.
LOW_CONFIDENCE = 0.90

# Keyterm prompting (Nova-3). Names first: they are what Deepgram gets wrong most.
KEYTERMS = (
    # deployment names (gen_pools.PRIORITY_NAMES / PRIORITY_SURNAMES)
    "Shourya", "Rohit", "Satwik", "Pawan", "Vishnu", "Pradeep", "Tanishq", "Dhruv", "Kaushik",
    "Sharma", "Joshi", "Monga", "Sapliga", "Nawandhar",
    # technical terms from the training data that general ASR often mangles
    "NVIDIA", "FPGA", "ASIC", "VLSI", "SystemVerilog", "Verilog", "KiCad", "ESP32", "STM32",
    "LiDAR", "FreeRTOS", "RTOS", "TensorRT", "TinyML", "LoRa", "MOSFET", "UART", "I2C", "SPI",
    "PWM", "BLDC", "MPPT", "IMU", "SLAM", "ROS", "RISC-V", "CUDA", "MFCC", "mmWave", "EEPROM",
    "RFID", "PCB", "IoT", "IIT", "IIIT", "BTech", "MTech",
)

# ----------------------------------------------------------------------------- correction settings
# A word is replaced only if it is absent from the vocabulary, is close to a
# single clear candidate, and is within a small edit-distance limit.
MIN_SCORE_SHORT = 78.0  # permits one substitution in 5-letter words: Monga -> monka
MIN_SCORE_LONG = 82.0
MIN_SCORE_MARGIN = 5.0
WORD_RE = re.compile(r"[A-Za-z0-9]+(?:['’][A-Za-z0-9]+)*")

# In a name-introduction context only ("I'm X" / "I am X"), these are
# common Deepgram mishearings of the target first name. Context restriction is
# deliberate: e.g. a normal phrase such as "I'm currently doing an internship"
# must not be treated as a name.
FIRST_NAME_ALIASES = {
    "shada": "Shourya",
    "shota": "Shourya",
    "sharra": "Shourya",
    "sharya": "Shourya",
    "sharjah": "Shourya",
    "shoda": "Shourya",
    "shodya": "Shourya",
    "sharda": "Shourya",
    "sharia": "Shourya",
    "shar": "Shourya",
    "shaurya": "Shourya",
    "shorya": "Shourya",
    "tanis": "Tanishq",
    "tanish": "Tanishq",
}

# Recognize name slots only after one of these explicit self-introductions.
# The second token is considered a surname only if the first token resolves to
# a known/corrected first name.
NAME_INTRO_RE = re.compile(
    r"(?i)(\bI['’]m\b|\bI\s+am\b|\bmy\s+name\s+is\b)(\s+)"
    r"([A-Za-z][A-Za-z'’-]*)"
    r"(?:(\s+)([A-Za-z][A-Za-z'’-]*))?"
)

COLUMN_WIDTH = 52


# ============================================================================= vocabulary
def _is_docstring(stmt: ast.stmt) -> bool:
    return (
        isinstance(stmt, ast.Expr)
        and isinstance(stmt.value, ast.Constant)
        and isinstance(stmt.value.value, str)
    )


class _StringLiteralCollector(ast.NodeVisitor):
    """Collect strings used as Python literals, skipping module/function docs."""

    def __init__(self) -> None:
        self.values: list[str] = []

    def visit_Constant(self, node: ast.Constant) -> None:
        if isinstance(node.value, str):
            self.values.append(node.value)

    def visit_Expr(self, node: ast.Expr) -> None:
        # Standalone strings are docstrings/comments-in-string-form, not corpus data.
        if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            return
        self.generic_visit(node)

    def visit_Module(self, node: ast.Module) -> None:
        for stmt in node.body:
            if not _is_docstring(stmt):
                self.visit(stmt)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        for item in node.decorator_list:
            self.visit(item)
        self.visit(node.args)
        if node.returns is not None:
            self.visit(node.returns)
        for stmt in node.body:
            if not _is_docstring(stmt):
                self.visit(stmt)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self.visit_FunctionDef(node)  # same AST fields needed for string literals

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        for item in node.decorator_list:
            self.visit(item)
        for item in node.bases:
            self.visit(item)
        for stmt in node.body:
            if not _is_docstring(stmt):
                self.visit(stmt)


def load_llm_vocab() -> list[str]:
    """Plain words of the interview LLM's vocabulary (no <specials>, no punctuation)."""
    if not LLM_VOCAB_FILE.is_file():
        return []
    words = LLM_VOCAB_FILE.read_text(encoding="utf-8").split("\n")
    return [w for w in words if w and not w.startswith("<") and WORD_RE.fullmatch(w)]


def build_vocabulary() -> dict[str, str]:
    """Return {lowercase_word: canonical_spelling} from the generators + the LLM vocabulary."""
    missing = [name for name in SOURCE_FILES if not (BASE_DIR / name).is_file()]
    if missing:
        joined = ", ".join(missing)
        raise FileNotFoundError(
            "Missing vocabulary source file(s): " + joined +
            f"\nLooked in {BASE_DIR}. Keep the project layout (LLM/ two folders up) "
            "or place the four generator files beside this script."
        )

    literals: list[str] = []
    for filename in SOURCE_FILES:
        source = (BASE_DIR / filename).read_text(encoding="utf-8")
        tree = ast.parse(source, filename=filename)
        collector = _StringLiteralCollector()
        collector.visit(tree)
        literals.extend(collector.values)

    # Select canonical spelling by observed frequency, not first occurrence:
    # a common word such as "verification" often starts sentences as
    # "Verification" but appears lowercase much more often in the corpus.
    forms: dict[str, Counter[str]] = defaultdict(Counter)
    for literal in literals:
        for token in WORD_RE.findall(literal):
            canonical = token.replace("’", "'")
            key = canonical.lower()
            # This is used to synthesize novel one-off words in the generator,
            # not a word the small model is expected to learn.
            if key == "abcdefghijklmnopqrstuvwxyz":
                continue
            if len(key) < 2:
                continue
            forms[key][canonical] += 1

    def case_preference(token: str) -> int:
        if token.isupper():
            return 4  # e.g. FPGA, NVIDIA
        if any(ch.isupper() for ch in token[1:]):
            return 3  # e.g. SystemVerilog
        if token.islower():
            return 2  # ordinary words should generally remain lowercase
        return 1      # title case, common at sentence boundaries

    vocab = {
        key: max(counts, key=lambda spelling: (counts[spelling], case_preference(spelling)))
        for key, counts in forms.items()
    }
    # Every word the LLM can actually read must count as "known".
    for word in load_llm_vocab():
        if len(word) >= 2:
            vocab.setdefault(word.lower(), word)
    if not vocab:
        raise RuntimeError("No words were found in the generator source files.")
    return vocab


def _restore_case(original: str, canonical: str) -> str:
    # Preserve acronyms/proper-noun spelling from the generator when available.
    if canonical.isupper() or (canonical[:1].isupper() and any(c.islower() for c in canonical)):
        return canonical
    if original[:1].isupper():
        return canonical[:1].upper() + canonical[1:]
    return canonical


_CANDIDATE_CACHE: dict[int, tuple[dict[str, str], list[str]]] = {}


def _candidates(vocab: dict[str, str]) -> list[str]:
    """Candidate list for fuzzy matching, built once per vocabulary dict."""
    cached = _CANDIDATE_CACHE.get(id(vocab))
    if cached is None or cached[0] is not vocab or len(cached[1]) != len(vocab):
        cached = (vocab, list(vocab.keys()))
        _CANDIDATE_CACHE[id(vocab)] = cached
    return cached[1]


def correct_word(word: str, vocab: dict[str, str], candidates: list[str]) -> str:
    """Correct one out-of-vocabulary token if a close, unambiguous match exists."""
    query = word.replace("’", "'").lower()

    # Exact words, short words, and numbers are not fuzzy-corrected.
    if query in vocab or len(query) < 4 or not any(ch.isalpha() for ch in query):
        return word

    matches = process.extract(query, candidates, scorer=fuzz.ratio, limit=3)
    if not matches:
        return word

    best_key, best_score, _ = matches[0]
    threshold = MIN_SCORE_SHORT if len(query) <= 5 else MIN_SCORE_LONG
    if best_score < threshold:
        return word

    second_score = matches[1][1] if len(matches) > 1 else 0.0
    if best_score - second_score < MIN_SCORE_MARGIN:
        return word

    allowed_distance = 1 if max(len(query), len(best_key)) <= 6 else 2
    if Levenshtein.distance(query, best_key) > allowed_distance:
        return word

    return _restore_case(word, vocab[best_key])


@lru_cache(maxsize=1)
def build_name_vocab() -> tuple[dict[str, str], dict[str, str]]:
    """Load canonical first names and surnames from gen_pools.py (cached)."""
    if str(BASE_DIR) not in sys.path:
        sys.path.insert(0, str(BASE_DIR))
    from gen_pools import NAMES, SURNAMES, PRIORITY_NAMES, PRIORITY_SURNAMES

    first_names: dict[str, str] = {}
    for name in [*PRIORITY_NAMES, *NAMES]:
        first_names.setdefault(name.lower(), name)
    surnames: dict[str, str] = {}
    for name in [*PRIORITY_SURNAMES, *SURNAMES]:
        surnames.setdefault(name.lower(), name)
    return first_names, surnames


def _fuzzy_name_match(
    word: str,
    name_map: dict[str, str],
    *,
    threshold_short: float = 78.0,
    threshold_long: float = 80.0,
    margin: float = 5.0,
) -> str | None:
    """Return a canonical name only for a close, clear spelling match."""
    query = word.replace("’", "'").lower()
    if query in name_map:
        return name_map[query]
    if len(query) < 4 or not query.isalpha():
        return None

    candidates = list(name_map.keys())
    matches = process.extract(query, candidates, scorer=fuzz.ratio, limit=3)
    if not matches:
        return None
    best_key, best_score, _ = matches[0]
    threshold = threshold_short if len(query) <= 5 else threshold_long
    if best_score < threshold:
        return None
    second_score = matches[1][1] if len(matches) > 1 else 0.0
    if best_score - second_score < margin:
        return None
    allowed_distance = 1 if max(len(query), len(best_key)) <= 6 else 2
    if Levenshtein.distance(query, best_key) > allowed_distance:
        return None
    return name_map[best_key]


def correct_name_introductions(
    text: str,
    first_names: dict[str, str],
    surnames: dict[str, str],
) -> tuple[str, list[tuple[str, str]]]:
    """Prioritize first/last names after "I'm" / "I am" / "my name is", without guessing prose."""
    changes: list[tuple[str, str]] = []

    def replace_intro(match: re.Match[str]) -> str:
        intro, spaces1, first_original, spaces2, last_original = match.groups()
        first_key = first_original.replace("’", "'").lower()

        # Explicit ASR variants take priority over the broad corpus vocabulary:
        # "Shada" may be a real ordinary word candidate, but here it is a name.
        if first_key in FIRST_NAME_ALIASES:
            first_corrected = FIRST_NAME_ALIASES[first_key]
        else:
            first_corrected = _fuzzy_name_match(first_original, first_names)
            if first_corrected is None:
                # Do not touch either token for phrases like "I'm currently doing...".
                return match.group(0)

        if first_corrected != first_original:
            changes.append((first_original, first_corrected))

        last_corrected = last_original
        if last_original and spaces2:
            # The surname is only processed after the first token has been
            # recognized as a name; ordinary following words stay untouched.
            candidate = _fuzzy_name_match(
                last_original, surnames,
                threshold_short=75.0,
                threshold_long=78.0,
                margin=4.0,
            )
            if candidate is not None:
                last_corrected = candidate
                if last_corrected != last_original:
                    changes.append((last_original, last_corrected))

        return intro + spaces1 + first_corrected + (spaces2 or "") + (last_corrected or "")

    return NAME_INTRO_RE.sub(replace_intro, text), changes


def normalize_transcript(text: str) -> str:
    """Collapse whitespace and Deepgram's occasional ellipses."""
    text = text.replace("…", " ").replace("...", " ")
    text = re.sub(r"\s+([,.?!])", r"\1", text)
    return " ".join(text.split())


def correct_text(
    text: str,
    vocab: dict[str, str],
    low_confidence_words: set[str] | None = None,
) -> tuple[str, list[tuple[str, str]]]:
    """Correct names in introductions first, then other out-of-vocabulary words.

    low_confidence_words: lowercase words Deepgram was unsure about. When given,
    only those are fuzzy-corrected; words Deepgram was confident about are kept.
    None (the default) fuzzy-corrects every out-of-vocabulary word.
    """
    text = normalize_transcript(text)
    first_names, surnames = build_name_vocab()
    name_corrected, changes = correct_name_introductions(text, first_names, surnames)
    candidates = _candidates(vocab)

    def replace(match: re.Match[str]) -> str:
        original = match.group(0)
        if (
            low_confidence_words is not None
            and original.replace("’", "'").lower() not in low_confidence_words
        ):
            return original
        corrected = correct_word(original, vocab, candidates)
        if corrected != original:
            changes.append((original, corrected))
        return corrected

    return WORD_RE.sub(replace, name_corrected), changes


# ============================================================================= Deepgram streaming
def keyterms() -> list[str]:
    return list(dict.fromkeys(KEYTERMS))


def listen_url(
    sample_rate: int = SAMPLE_RATE,
    language: str | None = None,
    use_keyterms: bool = True,
) -> str:
    """Deepgram live-transcription websocket URL used by this script and the integrator."""
    params: list[tuple[str, str]] = [
        ("model", STT_MODEL),
        ("language", language or os.getenv("DEEPGRAM_LANGUAGE", "en-US")),
        ("encoding", "linear16"),
        ("sample_rate", str(sample_rate)),
        ("channels", str(CHANNELS)),
        ("interim_results", "true"),
        ("punctuate", "true"),
        ("smart_format", "true"),
        ("vad_events", "true"),
        ("endpointing", str(ENDPOINTING_MS)),
        ("utterance_end_ms", str(UTTERANCE_END_MS)),
    ]
    if use_keyterms and os.getenv("DEEPGRAM_NO_KEYTERMS", "0") != "1":
        params += [("keyterm", term) for term in keyterms()]
    return "wss://api.deepgram.com/v1/listen?" + urlencode(params)


class TurnAssembler:
    """Collect Deepgram messages for one speaking turn and decide when it is over.

    A turn is complete when some text has been finalised and nobody has spoken
    for `end_silence` seconds (an unfinalised interim phrase gets a short grace
    period to be finalised first).
    """

    def __init__(self, end_silence: float = TURN_END_SILENCE_SECONDS, clock=time.monotonic) -> None:
        self.end_silence = end_silence
        self.clock = clock
        self.final_parts: list[str] = []
        self.words: list[tuple[str, float]] = []
        self.interim = ""
        self.pending_interim = False
        self.last_speech_at: float | None = None

    def handle(self, data: dict) -> None:
        kind = data.get("type")
        if kind == "Error":
            raise RuntimeError(f"Deepgram STT API error: {data}")
        if kind != "Results":
            return
        alternatives = data.get("channel", {}).get("alternatives", [])
        if not alternatives:
            return
        best = alternatives[0]
        transcript = (best.get("transcript") or "").strip()
        if not transcript:
            if data.get("is_final"):
                self.pending_interim = False
            return
        self.last_speech_at = self.clock()
        if data.get("is_final"):
            self.final_parts.append(transcript)
            self.interim = ""
            self.pending_interim = False
            for word in best.get("words", []):
                token = str(word.get("word", "")).lower()
                if token:
                    self.words.append((token, float(word.get("confidence", 1.0))))
        else:
            self.interim = transcript
            self.pending_interim = True

    @property
    def text(self) -> str:
        return " ".join(part for part in self.final_parts if part).strip()

    def best_text(self) -> str:
        """Finalised text, or the last interim phrase if nothing was finalised."""
        return self.text or self.interim.strip()

    def low_confidence_words(self, threshold: float = LOW_CONFIDENCE) -> set[str]:
        low: set[str] = set()
        for word, confidence in self.words:
            if confidence < threshold:
                low.update(token.lower() for token in WORD_RE.findall(word))
        return low

    def complete(self, now: float | None = None) -> bool:
        if not self.text or self.last_speech_at is None:
            return False
        silent_for = (now if now is not None else self.clock()) - self.last_speech_at
        if self.pending_interim:
            return silent_for >= self.end_silence + PENDING_INTERIM_GRACE_SECONDS
        return silent_for >= self.end_silence

    def reset(self) -> None:
        self.__init__(self.end_silence, self.clock)


# ============================================================================= offline tests
def run_correction_tests() -> None:
    """Quick offline checks of correction and turn assembly; no mic/API required."""
    vocab = build_vocabulary()
    cases = [
        # (raw, low-confidence words or None, expected)
        ("I am Shada.", None, "I am Shourya."),
        ("I am Shota.", None, "I am Shourya."),
        ("I am Sharra.", None, "I am Shourya."),
        ("I am Sharya.", None, "I am Shourya."),
        ("I am Sharjah.", None, "I am Shourya."),
        ("I am Shoda.", None, "I am Shourya."),
        ("Hello, I'm Tanis Monka.", None, "Hello, I'm Tanishq Monga."),
        ("I am Shodya Sharma.", None, "I am Shourya Sharma."),
        ("I am Sharda.", None, "I am Shourya."),
        ("I am Sharia Sharma.", None, "I am Shourya Sharma."),
        ("My name is Shaurya Joshi.", None, "My name is Shourya Joshi."),
        ("I'm currently doing an internship.", None, "I'm currently doing an internship."),
        # confidence gating: Deepgram was sure about "verilogg" -> keep; unsure -> fix
        ("I wrote it in verilogg .", set(), "I wrote it in verilogg."),
        ("I wrote it in verilogg .", {"verilogg"}, "I wrote it in Verilog."),
        # words the LLM knows are never touched
        ("I spent two years on robotics.", None, "I spent two years on robotics."),
    ]
    failures = 0
    for raw, low, expected in cases:
        processed, _ = correct_text(raw, vocab, low)
        ok = processed == expected
        print(f"{'PASS' if ok else 'FAIL'} | {raw} -> {processed}")
        if not ok:
            print(f"       expected: {expected}")
            failures += 1

    # Turn assembly: a 1-second thinking pause must not end the turn.
    t = [0.0]
    turn = TurnAssembler(end_silence=1.8, clock=lambda: t[0])

    def result(text: str, final: bool, conf: float = 0.99) -> dict:
        words = [{"word": w.lower().strip(".,?!"), "confidence": conf} for w in text.split()]
        return {"type": "Results", "is_final": final,
                "channel": {"alternatives": [{"transcript": text, "words": words}]}}

    turn.handle(result("I built a line", False))
    t[0] = 0.5
    turn.handle(result("I built a line follower.", True))
    t[0] = 1.5
    paused_ok = not turn.complete()
    turn.handle(result("It used an", False))
    t[0] = 2.0
    turn.handle(result("It used an STM32.", True, conf=0.6))
    t[0] = 3.0
    mid_ok = not turn.complete()
    t[0] = 3.9
    done_ok = turn.complete() and turn.text == "I built a line follower. It used an STM32."
    low_ok = turn.low_confidence_words() == {"it", "used", "an", "stm32"}
    for name, ok in (("pause keeps turn open", paused_ok), ("turn open 1.0 s after words", mid_ok),
                     ("turn ends after 1.8 s silence", done_ok), ("low-confidence words", low_ok)):
        print(f"{'PASS' if ok else 'FAIL'} | turn assembly: {name}")
        failures += 0 if ok else 1

    url = listen_url(16000)
    url_ok = "keyterm=Shourya" in url and "model=nova-3" in url
    print(f"{'PASS' if url_ok else 'FAIL'} | listen URL carries keyterms ({len(keyterms())} terms)")
    failures += 0 if url_ok else 1

    total = len(cases) + 5
    if failures:
        raise SystemExit(f"{failures} of {total} test(s) failed.")
    print(f"\nAll {total} tests passed. Vocabulary: {len(vocab):,} words.")


# ============================================================================= live microphone test
def print_side_by_side(raw: str, processed: str, changes: list[tuple[str, str]]) -> None:
    left = textwrap.wrap(raw, width=COLUMN_WIDTH, break_long_words=False) or [""]
    right = textwrap.wrap(processed, width=COLUMN_WIDTH, break_long_words=False) or [""]

    print("\n" + "DEEPGRAM RAW".ljust(COLUMN_WIDTH) + " | PROCESSED FOR SMALL LLM")
    print("-" * COLUMN_WIDTH + "-+-" + "-" * COLUMN_WIDTH)
    for i in range(max(len(left), len(right))):
        ltext = left[i] if i < len(left) else ""
        rtext = right[i] if i < len(right) else ""
        print(ltext.ljust(COLUMN_WIDTH) + " | " + rtext)
    if changes:
        # Preserve occurrence order while avoiding duplicate annotations.
        unique_changes = list(dict.fromkeys(changes))
        print("Corrections: " + ", ".join(f"{a} → {b}" for a, b in unique_changes))
    print(flush=True)


async def transcribe_microphone(use_keyterms: bool = True) -> None:
    # Import here so --help or testing correction code doesn't require these.
    try:
        import sounddevice as sd
        from websockets.asyncio.client import connect
    except ImportError as exc:
        raise SystemExit(
            "Missing dependency. Install with: python -m pip install -r requirements.txt"
        ) from exc

    api_key = os.getenv("DEEPGRAM_API_KEY", "").strip()
    if not api_key:
        raise SystemExit(
            "DEEPGRAM_API_KEY is not set.\n"
            "Linux/macOS: export DEEPGRAM_API_KEY='your_key_here'\n"
            "PowerShell: $env:DEEPGRAM_API_KEY='your_key_here'"
        )

    uri = listen_url(SAMPLE_RATE, use_keyterms=use_keyterms)

    vocab = build_vocabulary()
    print(f"Loaded {len(vocab):,} vocabulary words (generators + LLM vocabulary).")
    print(f"Deepgram model: {STT_MODEL} | sample rate: {SAMPLE_RATE} Hz | "
          f"keyterms: {'on (' + str(len(keyterms())) + ')' if use_keyterms else 'off'}")
    print(f"A turn ends after {TURN_END_SILENCE_SECONDS:.1f} s of silence. Press Ctrl+C to stop.\n")

    audio_queue: queue.Queue[bytes] = queue.Queue(maxsize=QUEUE_BLOCKS)
    stop_audio = threading.Event()

    def audio_callback(indata, frames, time_info, status) -> None:
        # Keep the real-time audio callback lightweight; do networking elsewhere.
        chunk = bytes(indata)
        try:
            audio_queue.put_nowait(chunk)
        except queue.Full:
            # If the network briefly falls behind, discard the oldest block.
            try:
                audio_queue.get_nowait()
            except queue.Empty:
                pass
            try:
                audio_queue.put_nowait(chunk)
            except queue.Full:
                pass

    async def send_audio(websocket) -> None:
        while not stop_audio.is_set():
            try:
                chunk = await asyncio.to_thread(audio_queue.get, True, 0.25)
            except queue.Empty:
                continue
            await websocket.send(chunk)

    turn = TurnAssembler()
    async with connect(
        uri,
        additional_headers={"Authorization": f"Token {api_key}"},
        open_timeout=20,
        ping_interval=20,
        ping_timeout=20,
        max_size=None,
    ) as websocket:
        print("Connected to Deepgram. Microphone is live.\n")
        with sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=CHANNELS,
            dtype="int16",
            blocksize=BLOCK_FRAMES,
            callback=audio_callback,
        ):
            sender_task = asyncio.create_task(send_audio(websocket))
            try:
                while True:
                    try:
                        message = await asyncio.wait_for(websocket.recv(), timeout=0.2)
                        data = json.loads(message)
                    except asyncio.TimeoutError:
                        data = None
                    except (json.JSONDecodeError, TypeError):
                        continue
                    if data is not None:
                        turn.handle(data)
                        if turn.pending_interim:
                            print(f"\r[interim] {turn.interim[:150]:150s}", end="", flush=True)
                    if turn.complete():
                        raw = turn.text
                        processed, changes = correct_text(raw, vocab, turn.low_confidence_words())
                        print("\r" + " " * 162 + "\r", end="")
                        print_side_by_side(raw, processed, changes)
                        turn.reset()
            finally:
                stop_audio.set()
                sender_task.cancel()
                await asyncio.gather(sender_task, return_exceptions=True)
                try:
                    await websocket.send(json.dumps({"type": "CloseStream"}))
                except Exception:
                    pass


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Deepgram microphone transcription with vocabulary correction")
    parser.add_argument(
        "--test-corrections",
        action="store_true",
        help="run offline correction / turn-assembly tests without microphone or Deepgram API access",
    )
    parser.add_argument(
        "--no-keyterms",
        action="store_true",
        help="disable keyterm prompting (to compare recognition with and without it)",
    )
    parser.add_argument(
        "--correct",
        metavar="TEXT",
        help="print the correction of TEXT (offline) and exit",
    )
    args = parser.parse_args()
    try:
        if args.test_corrections:
            run_correction_tests()
        elif args.correct is not None:
            processed, changes = correct_text(args.correct, build_vocabulary())
            print_side_by_side(args.correct, processed, changes)
        else:
            asyncio.run(transcribe_microphone(use_keyterms=not args.no_keyterms))
    except KeyboardInterrupt:
        print("\nStopped.")
    except FileNotFoundError as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    main()
