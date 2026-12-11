# ESP32-S3 firmware: The AI Interviewer on a microcontroller

This folder is a complete PlatformIO project: everything that gets flashed onto the ESP32-S3.
It runs the same interview as `Integrator/integrator.py` (same states, prompts, grading and report
format) with the models running **on the ESP32-S3**:

| Part | Where it runs |
|---|---|
| Clothing CNN (shirt / suit / tshirt) from `Cloth-Detector/` | on device, OV3660 camera frames |
| Filler-word CNN (like / umm) from `The Audio CNN/`, incl. the mel spectrogram | on device, INMP441 audio |
| Interview-question LM from `LLM/checkpoints_v2/best.pt` (beam search) | on device |
| Transcript correction (names, vocabulary) from `Preprocessor/STT/` | on device |
| Speech-to-text (Deepgram Nova-3) and text-to-speech (Deepgram Aura) | Deepgram cloud over Wi-Fi, like the laptop version |

The C model code was checked against the Python originals on a laptop (`tools/host_test/verify.py`):
same clothing and filler probabilities, pixel-identical spectrograms, the same generated questions and
the same transcript corrections.

## Hardware

* ESP32-S3 DevKit **N16R8** (16 MB flash, 8 MB octal PSRAM) with the OV3660 on the board's camera socket
* INMP441 I2S MEMS microphone
* MAX98357A I2S 3 W class-D amplifier + a 4–8 Ω speaker
* female-female Dupont wires

### Wiring

| INMP441 | ESP32-S3 |
|---|---|
| VDD | 3V3 |
| GND | GND |
| L/R | GND (left channel) |
| SCK | GPIO 41 |
| WS | GPIO 42 |
| SD | GPIO 40 |

| MAX98357A | ESP32-S3 |
|---|---|
| VIN | 5V (VBUS / 5V pin) |
| GND | GND |
| BCLK | GPIO 21 |
| LRC | GPIO 47 |
| DIN | GPIO 14 |
| SD | not connected (on, mono mix of L+R) |
| GAIN | not connected (9 dB) |
| + / − | speaker |

The camera uses the board's ribbon socket: GPIO 4–13, 15–18 (see `include/config.h`). Those, and
GPIO 35–37 (octal PSRAM), 19/20 (USB) and 0/3/45/46 (strapping), are why the audio pins above were chosen.
**If your board's camera pin map differs** (check its schematic or the vendor's CameraWebServer example),
edit the `CAM_PIN_*` lines in `include/config.h`.

## Files

```
ESP/
├── platformio.ini            board, flash/PSRAM layout, libraries
├── include/
│   ├── config.h              pins, mic gain, volume, interview timings and prompts
│   └── secrets.example.h     copy to secrets.h: Wi-Fi + Deepgram key
├── src/
│   ├── main.cpp              interview state machine, reports, serial test commands
│   ├── audio_io.*            I2S microphone task + speaker output
│   ├── camera_io.*           OV3660 capture -> grayscale
│   ├── deepgram.*            live STT over WebSocket, TTS streamed to the speaker (+ flash cache)
│   ├── filler_detector.*     like/umm sliding-window loop (stream_audio_fast.py)
│   ├── models/               portable C: clothing CNN, audio CNN + mel spectrogram, interview LM, text correction
│   └── model_data/           GENERATED weights / vocabularies (tools/export_models.py)
└── tools/
    ├── export_models.py      checkpoints -> src/model_data/*.c
    └── host_test/            laptop check of the C models against PyTorch (gcc)
```

## Build and flash

1. **Install PlatformIO** (once), either the VS Code "PlatformIO IDE" extension or the command line:
   ```bash
   python3 -m pip install --user platformio
   ```
   On Linux, also allow serial access (log out and back in afterwards):
   ```bash
   sudo usermod -aG dialout $USER
   ```

2. **Secrets:**
   ```bash
   cd ESP
   cp include/secrets.example.h include/secrets.h
   nano include/secrets.h        # Wi-Fi name + password (2.4 GHz) and DEEPGRAM_API_KEY
   ```

3. **(Only after retraining a model)** regenerate and check the model data from the project root:
   ```bash
   python3 ESP/tools/export_models.py
   python3 ESP/tools/host_test/verify.py
   ```
   The generated files are already in `src/model_data/`, so a fresh checkout can skip this.

4. **Connect** the board's **COM / UART** USB port (the one with the USB-serial chip) and flash:
   ```bash
   cd ESP
   pio run                         # build (first time downloads the ESP32 toolchain)
   pio run -t upload               # flash
   pio device monitor              # serial console, 115200 baud (Ctrl+C to exit)
   ```
   If the upload can't connect: hold **BOOT**, tap **RST**, release BOOT, and upload again.
   With several serial ports, add `--upload-port /dev/ttyUSB0` (or `/dev/ttyACM0`).
   Using the native **USB** port for the console instead? Set `-DARDUINO_USB_CDC_ON_BOOT=1` in
   `platformio.ini`.

   Wipe saved reports and the prompt cache with `pio run -t erase` before the upload.

## First power-on: test each part from the serial console

After boot you get 10 s before the first interview starts. **Type any command** within that time to stay
in test mode (the interview then waits for `start` or the BOOT button).

| Command | What to check |
|---|---|
| `status` | Wi-Fi IP, free PSRAM (several MB should be free after loading the LM) |
| `mic` | talk at normal distance: speech should show RMS ~0.02–0.1. Too low? Raise `MIC_GAIN` in `config.h` |
| `say Hello there` | speech from the speaker. Too loud or distorted? Lower `SPK_VOLUME` |
| `listen` | one turn: raw + corrected transcript and the like/umm counts |
| `camera` | 5 s of clothing predictions. Picture upside down or mirrored? Set `CAM_VFLIP` / `CAM_HMIRROR` |
| `ask Hi, I am Rohit. I built a drone.` | an on-device generated question |
| `start` | run a full interview now (or press BOOT) |
| `reports` / `report 1` | list / print saved reports |
| `clearcache` | delete cached prompt audio (after changing the TTS voice or prompt text) |

The full interview prints the same `STATE:` lines as the laptop version. The report is printed to the
serial console and saved in flash as `/reports/interviewee_N.txt` (`report N` prints it again). To
keep it on the laptop:

```bash
pio device monitor | tee -a ../Reports/esp32_session.log
```

The fixed prompts (greeting, retry, final prompt, goodbye) are cached in flash after their first use,
so later interviews play them without waiting for Deepgram.

## Tuning (include/config.h)

| Setting | Default | Meaning |
|---|---|---|
| `MIC_GAIN` | 20 | INMP441 level boost. The filler CNN ignores audio below RMS 0.005 |
| `SPK_VOLUME` | 0.6 | speaker volume, 0–1 |
| `CAM_VFLIP`, `CAM_HMIRROR` | 0 | camera orientation |
| `MIC_USE_RIGHT_CHANNEL` | 0 | set 1 if INMP441 L/R is tied to 3V3 |
| `POST_INTERVIEW_WAIT_MS` | 120000 | pause between interviewees |
| `DEEPGRAM_TTS_MODEL` | aura-2-thalia-en | voice (run `clearcache` after changing it) |

The turn-end silence, keyterms and correction thresholds come from
`Preprocessor/STT/deepgram_mic_vocab_test.py` through `export_models.py`, so the laptop and the device
behave the same.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `#error Create ESP/include/secrets.h` | step 2 above |
| `PSRAM not found` | the board isn't an N16R8 / OPI PSRAM; check `board_build.arduino.memory_type = qio_opi` |
| `camera init failed: 0x105` / `0x20004` | ribbon cable seated (contacts facing the board), or wrong `CAM_PIN_*` map |
| `mic` shows RMS ≈ 0.0000 | check SCK/WS/SD wiring and that L/R is grounded; try `MIC_USE_RIGHT_CHANNEL 1` |
| no sound | MAX98357 VIN on 5V, BCLK/LRC/DIN correct, SD not tied to GND |
| `Could not connect to Deepgram` | Wi-Fi up (`status`), API key correct, network allows outgoing port 443 |
| brownout reset while speaking | power from a good USB port / supply; the amplifier draws peaks of up to 1 A |

Security note: TLS to Deepgram is encrypted but the server certificate is not verified
(`setInsecure()`), which keeps the firmware independent of certificate rotations. Pin Deepgram's root
CA in `deepgram.cpp` if the device runs on untrusted networks.
