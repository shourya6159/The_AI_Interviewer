# The AI Interviewer

An interviewer that checks the candidate's dress with a camera, greets them, listens to their
introduction, asks two generated follow-up questions, counts filler words ("like", "umm") while they
answer, and writes a graded report.

It runs in two forms:

* **Laptop prototype**: `Integrator/integrator.py` uses the laptop's webcam, microphone and speakers.
  This README covers testing it.
* **ESP32-S3 device**: `ESP/` holds the firmware for the ESP32-S3 + OV3660 + INMP441 + MAX98357A
  build. See [ESP/README.md](ESP/README.md) for wiring, flashing and on-device tests.

| Folder | What it holds |
|---|---|
| `Cloth-Detector/` | clothing CNN (shirt / suit / tshirt), 300x300 grayscale |
| `The Audio CNN/` | filler-word CNN (garbage / like / nothing / umm) on 1 s mel-spectrograms |
| `LLM/` | tiny interview-question language model + its data generators |
| `Preprocessor/STT/` | Deepgram live speech-to-text + transcript correction for the LLM |
| `Preprocessor/TTS/` | Deepgram Aura text-to-speech |
| `Integrator/` | the laptop state machine that ties everything together |
| `Reports/` | one report per interviewee (`interviewee_N.txt`) |
| `ESP/` | ESP32-S3 firmware (everything that gets flashed) |

All commands below are run from the project root (`The_AI_interviewer/`) unless a `cd` is shown.

---

## 1. One-time setup

```bash
# system audio libraries (Ubuntu / Debian)
sudo apt update
sudo apt install -y libportaudio2 libsndfile1 python3-venv

# optional: an isolated Python environment
python3 -m venv .venv
source .venv/bin/activate

# Python packages
python3 -m pip install -r requirements.txt

# Deepgram API key (used for speech-to-text and text-to-speech)
export DEEPGRAM_API_KEY='YOUR_DEEPGRAM_API_KEY'
export DEEPGRAM_LANGUAGE='en-US'     # optional, this is the default
```

Add the two `export` lines to `~/.bashrc` if you don't want to repeat them in every terminal.

Check that Python sees your microphone, speakers and camera:

```bash
python3 -m sounddevice                         # lists audio devices; ">" = default input, "<" = default output
python3 -c "import cv2; c=cv2.VideoCapture(0); print('camera 0 OK' if c.read()[0] else 'camera 0 NOT available')"
```

The integrator uses the *default* input/output device. To change it, pick the device in your
system sound settings (or `pavucontrol`) before running.

---

## 2. Offline checks (no microphone, camera or API key needed)

```bash
# transcript correction + turn-end logic (20 tests)
python3 Preprocessor/STT/deepgram_mic_vocab_test.py --test-corrections

# see how one sentence would be corrected before it reaches the LLM
python3 Preprocessor/STT/deepgram_mic_vocab_test.py --correct "Hello, I'm Tanis Monka and I used an esp32 with kicad"

# question generation from the trained LLM
cd LLM
python3 train_interviewer.py generate --intro "Hi, I am Rohit. I built a line follower robot using an STM32."
python3 train_interviewer.py generate --intro "Hi, I am Rohit. I built a line follower robot using an STM32." \
    --q1 "How did you tune the line follower?" --a1 "I tuned the PID gains by testing on a track."
cd ..

# the ESP32 firmware's C model code vs. the Python originals (needs only gcc)
python3 ESP/tools/export_models.py
python3 ESP/tools/host_test/verify.py
```

`verify.py` should end with `All checks passed`.

---

## 3. Component tests (hardware and API, one at a time)

**Text-to-speech (speakers + Deepgram):**
```bash
python3 Preprocessor/TTS/deepgram_tts.py "Hello, welcome to the interview. Please introduce yourself."
python3 Preprocessor/TTS/deepgram_tts.py --no-cache "This sentence is generated fresh."
```

**Speech-to-text (microphone + Deepgram):** speak, then pause for about 2 seconds. Each turn prints the raw
Deepgram transcript beside the corrected text that the LLM would get. Ctrl+C stops it.
```bash
python3 Preprocessor/STT/deepgram_mic_vocab_test.py
python3 Preprocessor/STT/deepgram_mic_vocab_test.py --no-keyterms   # compare: without name/term hints
```
Try "My name is Shourya Sharma, I worked on an FPGA and an STM32 board." You can also pause mid-sentence
for about a second; the turn should not end.

**Filler-word CNN (microphone):** say "umm" and "like". Detections print as `*** UMM ***` / `*** LIKE ***`.
```bash
cd "The Audio CNN"
python3 stream_audio_fast.py
cd ..
```

**Clothing CNN (webcam):** a window shows the live prediction; press Q to quit.
```bash
cd Cloth-Detector
python3 test_clothing.py --live --camera 0
python3 test_clothing.py --image /path/to/photo.jpg      # or classify one photo
cd ..
```

---

## 4. Full integration test

```bash
python3 Integrator/integrator.py --once              # one complete interview, then exit
python3 Integrator/integrator.py --once --camera 1   # if the webcam is not camera 0
python3 Integrator/integrator.py                     # continuous: next interview after 120 s
```

What should happen, in order (each step prints `===== STATE: ... =====`):

1. **DRESS ANALYZE**: a camera window for 10 s with live predictions, then `Final dress vote: ...`
2. **GREET**: "Hello, welcome to the interview. Please introduce yourself."
3. **HEARING — INTRODUCTION**: introduce yourself; the turn ends after 1.8 s of silence (30 s max).
   Fillers are shown but not counted here.
4. **SPEAKING — QUESTION 1**: a question generated from your introduction.
5. **HEARING — ANSWER 1**: answer it; `[Audio CNN] counted | Likes=.. Umm=..` appears for fillers.
6. **SPEAKING — QUESTION 2** / **HEARING — ANSWER 2**: the same again.
7. **SPEAKING — FINAL PROMPT** / **WAITING FOR END**: "Is there anything else you would like to add?"
8. **THANKS**: the report is saved and "Thank you, you may leave now." is played.

If you say less than 10 characters (or nothing for 30 s), it says "Sorry, didn't catch that" and
repeats the same turn.

Check the report:
```bash
ls Reports/
cat "Reports/$(ls -t Reports | head -1)"
```

Debug switches:
```bash
AI_INTERVIEWER_AUDIO_VERBOSE=1 python3 Integrator/integrator.py --once   # print every Audio CNN step
AI_INTERVIEWER_AUDIO_DEBUG=1  python3 Integrator/integrator.py --once    # also save live_debug_spectrogram.png
DEEPGRAM_NO_KEYTERMS=1        python3 Integrator/integrator.py --once    # turn off keyterm prompting
```

---

## 5. Speech-to-text: how it was refined

`Preprocessor/STT/deepgram_mic_vocab_test.py` is shared by the standalone test, the integrator and
(exported to C) the ESP32 firmware:

* **Keyterm prompting**: the deployment names (Shourya, Tanishq, Monga, ...) and technical terms from the
  training data (NVIDIA, FPGA, SystemVerilog, KiCad, STM32, LiDAR, ...) are sent to Deepgram Nova-3 as
  `keyterm` hints, so they are recognised correctly in the first place.
* **Turn end on real silence**: Deepgram finalises phrases after 300 ms, but the turn only ends after
  1.8 s without new words. Before, a 1 s thinking pause ended the answer.
* **No lost words at the 30 s limit**: the stream is finalised (`Finalize`) before closing, so the last
  phrase is kept instead of an unfinished interim guess.
* **Correction tuned to the LLM**: the vocabulary now includes the LLM's own word list
  (`interviewer_vocab.txt`), "my name is X" is handled like "I'm X", and fuzzy correction only touches
  words Deepgram itself was unsure of (confidence < 0.90). Before, confident and correct words outside
  the vocabulary could be "corrected" into wrong ones.
* The standalone script now finds the generator files in `LLM/` itself, so it runs from the project
  layout (before, it failed with "Missing vocabulary source file(s)").

Tuning knobs are at the top of that file (`TURN_END_SILENCE_SECONDS`, `ENDPOINTING_MS`,
`LOW_CONFIDENCE`, `KEYTERMS`). After changing them, re-run `python3 ESP/tools/export_models.py` so the
ESP32 firmware gets the same values.

---

## 6. Troubleshooting

| Symptom | Fix |
|---|---|
| `Set DEEPGRAM_API_KEY first` | `export DEEPGRAM_API_KEY='...'` in the same terminal |
| `Deepgram STT API error` / HTTP 401 | the key is wrong or expired; check it in the Deepgram console |
| `PortAudio library not found` / `Error querying device` | `sudo apt install libportaudio2`; check `python3 -m sounddevice` |
| `Cannot open camera 0` | try `--camera 1`; close other apps using the webcam |
| The Audio CNN never fires | speak closer; check the level with `AI_INTERVIEWER_AUDIO_VERBOSE=1` (gate is RMS 0.005) |
| Names still wrong | add the misheard spelling to `FIRST_NAME_ALIASES` or the name to `KEYTERMS` in `deepgram_mic_vocab_test.py` |
