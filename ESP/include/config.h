// Hardware pins and interview settings for the ESP32-S3 AI interviewer.
// Wi-Fi name/password and the Deepgram API key go in include/secrets.h (copy secrets.example.h).
#pragma once

// ---------------------------------------------------------------- camera (OV3660 on the board's camera socket)
// Pin map of the ESP32-S3 N16R8 "CAM" dev boards (Freenove ESP32-S3-WROOM layout, same as ESP32-S3-EYE).
// If your board differs, copy the pin numbers from its schematic / vendor camera example.
#define CAM_PIN_PWDN -1
#define CAM_PIN_RESET -1
#define CAM_PIN_XCLK 15
#define CAM_PIN_SIOD 4
#define CAM_PIN_SIOC 5
#define CAM_PIN_D7 16  // Y9
#define CAM_PIN_D6 17  // Y8
#define CAM_PIN_D5 18  // Y7
#define CAM_PIN_D4 12  // Y6
#define CAM_PIN_D3 10  // Y5
#define CAM_PIN_D2 8   // Y4
#define CAM_PIN_D1 9   // Y3
#define CAM_PIN_D0 11  // Y2
#define CAM_PIN_VSYNC 6
#define CAM_PIN_HREF 7
#define CAM_PIN_PCLK 13
#define CAM_XCLK_HZ 20000000
#define CAM_VFLIP 0     // set to 1 if the live picture is upside down
#define CAM_HMIRROR 0   // set to 1 if it is mirrored

// ---------------------------------------------------------------- INMP441 microphone (I2S0)
//   INMP441 VDD -> 3V3, GND -> GND, L/R -> GND (left channel)
#define MIC_PIN_SCK 41  // INMP441 SCK
#define MIC_PIN_WS 42   // INMP441 WS
#define MIC_PIN_SD 40   // INMP441 SD
#define MIC_USE_RIGHT_CHANNEL 0  // set to 1 if L/R is tied to 3V3 instead of GND
// The INMP441 is much quieter than a laptop microphone (no automatic gain).
// Run the "mic" serial command while talking and adjust until speech shows RMS ~0.02-0.1.
#define MIC_GAIN 20.0f

// ---------------------------------------------------------------- MAX98357A amplifier (I2S1)
//   MAX98357 VIN -> 5V, GND -> GND, SD and GAIN unconnected; speaker on the + / - screw terminal
#define SPK_PIN_BCLK 21  // MAX98357 BCLK
#define SPK_PIN_LRC 47   // MAX98357 LRC
#define SPK_PIN_DIN 14   // MAX98357 DIN
#define SPK_VOLUME 0.6f  // 0.0 - 1.0 (the 3 W amplifier is loud on small speakers)

// ---------------------------------------------------------------- button
#define BUTTON_PIN 0  // BOOT button: press to start the next interview without waiting

// ---------------------------------------------------------------- audio formats
#define MIC_SAMPLE_RATE 22050     // the filler-word CNN was trained on 22050 Hz; Deepgram gets the same stream
#define TTS_SAMPLE_RATE 24000     // Deepgram Aura linear16 output rate

// ---------------------------------------------------------------- interview flow (same as Integrator/integrator.py)
#define CLOTHING_ANALYSIS_MS 10000
#define POST_INTERVIEW_WAIT_MS 120000
#define STT_MAX_TURN_MS 30000
#define MIN_TRANSCRIPT_CHARS 10
#define DEEPGRAM_LANGUAGE "en-US"
#define DEEPGRAM_STT_MODEL "nova-3"
#define DEEPGRAM_TTS_MODEL "aura-2-thalia-en"

#define GREETING_TEXT "Hello, welcome to the interview. Please introduce yourself."
#define RETRY_PROMPT_TEXT "Sorry, didn't catch that. Can you repeat?"
#define FINAL_PROMPT_TEXT "Thank you. Is there anything else you would like to add?"
#define GOODBYE_TEXT "Thank you, you may leave now."
#define FALLBACK_Q1 "Could you tell me about a project you are proud of?"
#define FALLBACK_Q2 "What was the most challenging part of that experience?"

#define DRESS_GRADE_SUIT 10
#define DRESS_GRADE_SHIRT 8
#define DRESS_GRADE_TSHIRT 4
