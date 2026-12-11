// The AI Interviewer on an ESP32-S3: the state machine of Integrator/integrator.py, on-device.
//
//   DRESS ANALYZE (camera + clothing CNN, 10 s) -> GREET -> HEARING intro -> Q1 (on-device LM)
//   -> HEARING A1 -> Q2 (LM) -> HEARING A2 -> FINAL PROMPT -> HEARING A3 -> THANKS (report)
//   -> WAITING 120 s -> next interviewee.
//
// Runs on the device: clothing CNN, filler-word CNN, interview LM, transcript correction.
// Uses the internet for: Deepgram speech-to-text and text-to-speech (as the laptop version does).
// Serial commands (115200 baud) are listed by typing "help".

#include <Arduino.h>
#include <LittleFS.h>
#include <WiFi.h>
#include <esp_heap_caps.h>

#include <vector>

#include "audio_io.h"
#include "camera_io.h"
#include "config.h"
#include "deepgram.h"
#include "filler_detector.h"
#include "models/clothing_cnn.h"
#include "models/interview_lm.h"

#if __has_include("secrets.h")
#include "secrets.h"
#else
#error "Create ESP/include/secrets.h from secrets.example.h (Wi-Fi name, password, Deepgram API key)."
#endif

SET_LOOP_TASK_STACK_SIZE(16 * 1024);

static bool g_start_now = false;

// ============================================================ helpers
static void state(const char *name) {
    Serial.printf("\n================ STATE: %s ================\n", name);
}

static bool ensureWifi() {
    if (WiFi.status() == WL_CONNECTED) return true;
    Serial.printf("[WiFi] Connecting to %s", WIFI_SSID);
    WiFi.mode(WIFI_STA);
    WiFi.setSleep(false);  // lower latency for streaming audio
    WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
    for (int i = 0; i < 60 && WiFi.status() != WL_CONNECTED; ++i) {
        delay(500);
        Serial.print('.');
    }
    Serial.println();
    if (WiFi.status() != WL_CONNECTED) {
        Serial.println("[WiFi] Connection failed. Check WIFI_SSID / WIFI_PASSWORD (2.4 GHz only).");
        return false;
    }
    Serial.printf("[WiFi] Connected, IP %s\n", WiFi.localIP().toString().c_str());
    return true;
}

static void speak(const char *text, bool cache) {
    for (int attempt = 0; attempt < 3; ++attempt) {
        if (ensureWifi() && deepgram::speak(text, cache)) return;
        delay(1000);
    }
    Serial.println("[TTS] Giving up on this prompt.");
}

static int dressGrade(const char *dress) {
    if (!strcmp(dress, "suit")) return DRESS_GRADE_SUIT;
    if (!strcmp(dress, "shirt")) return DRESS_GRADE_SHIRT;
    if (!strcmp(dress, "tshirt")) return DRESS_GRADE_TSHIRT;
    return 0;
}

// Provisional filler-only rubric, as in integrator.py: 10 - likes - umm, clipped to [0, 10].
static int answerGrade(int likes, int umms) {
    const int g = 10 - likes - umms;
    return g < 0 ? 0 : (g > 10 ? 10 : g);
}

// ============================================================ dress analysis
struct DressResult {
    String dress = "unknown";
    int grade = 0;
    int votes[3] = {0, 0, 0};
    float score_sums[3] = {0, 0, 0};
    int frames = 0;
};

static DressResult analyseClothing(uint32_t duration_ms) {
    DressResult r;
    if (cloth_init() != 0) {
        Serial.println("[Dress] Not enough memory for the clothing CNN.");
        return r;
    }
    uint8_t *gray = (uint8_t *)heap_caps_malloc(640 * 480, MALLOC_CAP_SPIRAM);
    Serial.printf("Analysing clothing for %lu seconds.\n", (unsigned long)(duration_ms / 1000));
    const uint32_t start = millis();
    while (gray && millis() - start < duration_ms) {
        int w, h;
        if (!camera::captureGray(gray, &w, &h)) {
            delay(20);
            continue;
        }
        cloth_resize_gray(gray, w, h, cloth_input_buffer());
        float probs[3];
        const int k = cloth_predict(cloth_input_buffer(), probs);
        if (k < 0) break;
        r.votes[k] += 1;
        r.score_sums[k] += probs[k];
        r.frames += 1;
        String upper = cloth_class_name(k);
        upper.toUpperCase();
        Serial.printf("Frame %d: %s (%.1f%%)\n", r.frames, upper.c_str(), probs[k] * 100);
    }
    free(gray);
    cloth_free();

    if (r.frames == 0) {
        Serial.println("[Dress] No camera frames were classified.");
        return r;
    }
    // Majority vote; tie-break by accumulated confidence, then by name (as integrator.py).
    int best = 0;
    for (int k = 1; k < 3; ++k) {
        if (r.votes[k] > r.votes[best] ||
            (r.votes[k] == r.votes[best] && r.score_sums[k] > r.score_sums[best]) ||
            (r.votes[k] == r.votes[best] && r.score_sums[k] == r.score_sums[best] &&
             strcmp(cloth_class_name(k), cloth_class_name(best)) > 0))
            best = k;
    }
    r.dress = cloth_class_name(best);
    r.grade = dressGrade(r.dress.c_str());
    String upper = r.dress;
    upper.toUpperCase();
    Serial.printf("Final dress vote: %s (%d/%d); grade=%d/10\n", upper.c_str(), r.votes[best], r.frames, r.grade);
    return r;
}

// ============================================================ hearing with retries
static deepgram::Heard listenWithRetry(const char *turn_name, bool count_fillers) {
    for (;;) {
        deepgram::Heard heard;
        const bool ok = ensureWifi() && deepgram::listenTurn(turn_name, count_fillers, heard);
        if (ok && (int)heard.processed.length() >= MIN_TRANSCRIPT_CHARS) return heard;
        if (ok) {
            Serial.printf("[Hearing] Recognized text is only %d characters; at least %d are required.\n",
                          heard.processed.length(), MIN_TRANSCRIPT_CHARS);
        } else {
            Serial.println("[Hearing] No usable transcript.");
        }
        Serial.println("[Hearing] Repeating the same turn.");
        speak(RETRY_PROMPT_TEXT, true);
    }
}

static String describeTurn(const deepgram::Heard &h) {
    if (h.raw.length() && h.raw != h.processed) return h.processed + " [ASR raw: " + h.raw + "]";
    return h.processed;
}

static String generateQuestion(const String &intro, const String *q1, const String *a1, const char *fallback) {
    static char out[512];
    const uint32_t t0 = millis();
    const int n = lm_generate(intro.c_str(), q1 ? q1->c_str() : nullptr, a1 ? a1->c_str() : nullptr, out, sizeof(out));
    Serial.printf("[LM] generated in %lu ms\n", (unsigned long)(millis() - t0));
    String q = n > 0 ? String(out) : String();
    q.trim();
    return q.length() ? q : String(fallback);
}

// ============================================================ reports
static int nextIntervieweeNumber() {
    int best = 0;
    File dir = LittleFS.open("/reports");
    if (dir && dir.isDirectory()) {
        for (File f = dir.openNextFile(); f; f = dir.openNextFile()) {
            String name = f.name();
            const int us = name.lastIndexOf('_'), dot = name.lastIndexOf('.');
            if (us >= 0 && dot > us) best = max(best, (int)name.substring(us + 1, dot).toInt());
        }
    }
    return best + 1;
}

static void saveReport(int number, const DressResult &dress, const int likes[3], const int umms[3],
                       const int grades[3], const std::vector<String> &conversation) {
    String r;
    String upper = dress.dress;
    upper.toUpperCase();
    const int answers = grades[0] + grades[1] + grades[2];
    r += "INTERVIEWEE " + String(number) + " DATA:\n";
    r += "DRESS: " + upper + " GRADE: " + String(dress.grade) + "/10\n";
    for (int i = 0; i < 3; ++i)
        r += "A" + String(i + 1) + ": Likes: " + String(likes[i]) + " umm: " + String(umms[i]) +
             " GRADE: " + String(grades[i]) + "/10\n";
    r += "\nTOTAL GRADE: " + String(dress.grade + answers) + "/40\n";
    r += "PERSONALITY GRADE (A1-A3): " + String(answers) + "/30\n";
    r += "DRESS GRADE: " + String(dress.grade) + "/10\n\n";
    r += "DRESS VOTE DETAILS:\n{\n  \"vote_counts\": {";
    bool first = true;
    for (int k = 0; k < 3; ++k) {
        if (!dress.votes[k]) continue;
        r += String(first ? "" : ", ") + "\"" + cloth_class_name(k) + "\": " + String(dress.votes[k]);
        first = false;
    }
    r += "},\n  \"score_sums\": {";
    first = true;
    for (int k = 0; k < 3; ++k) {
        if (!dress.votes[k]) continue;
        r += String(first ? "" : ", ") + "\"" + cloth_class_name(k) + "\": " + String(dress.score_sums[k], 4);
        first = false;
    }
    r += "},\n  \"frames\": " + String(dress.frames) + ",\n  \"seconds\": " + String(CLOTHING_ANALYSIS_MS / 1000.0, 1) +
         "\n}\n\nFIND ENTIRE CONVERSATION BELOW:\n";
    for (const auto &line : conversation) r += line + "\n";

    const String path = "/reports/interviewee_" + String(number) + ".txt";
    File f = LittleFS.open(path, "w");
    if (f) {
        f.print(r);
        f.close();
        Serial.printf("[Report] Saved: %s (print it again with: report %d)\n", path.c_str(), number);
    } else {
        Serial.println("[Report] Could not write to flash; report follows.");
    }
    Serial.println("----------------------------------------");
    Serial.print(r);
    Serial.println("----------------------------------------");
}

// ============================================================ the interview
static void runSession(int number) {
    std::vector<String> conversation;
    int likes[3] = {0}, umms[3] = {0}, grades[3] = {0};

    state("DRESS ANALYZE");
    const DressResult dress = analyseClothing(CLOTHING_ANALYSIS_MS);

    state("GREET");
    conversation.push_back("INTERVIEWER: " GREETING_TEXT);
    speak(GREETING_TEXT, true);

    state("HEARING — INTRODUCTION");
    const deepgram::Heard intro_turn = listenWithRetry("introduction", false);
    const String intro = intro_turn.processed;
    conversation.push_back("INTERVIEWEE INTRODUCTION: " + describeTurn(intro_turn));

    state("SPEAKING — QUESTION 1");
    const String q1 = generateQuestion(intro, nullptr, nullptr, FALLBACK_Q1);
    conversation.push_back("INTERVIEWER Q1: " + q1);
    speak(q1.c_str(), false);

    state("HEARING — ANSWER 1");
    const deepgram::Heard a1_turn = listenWithRetry("answer 1", true);
    likes[0] = a1_turn.likes; umms[0] = a1_turn.umms; grades[0] = answerGrade(likes[0], umms[0]);
    conversation.push_back("INTERVIEWEE A1: " + describeTurn(a1_turn));

    state("SPEAKING — QUESTION 2");
    const String q2 = generateQuestion(intro, &q1, &a1_turn.processed, FALLBACK_Q2);
    conversation.push_back("INTERVIEWER Q2: " + q2);
    speak(q2.c_str(), false);

    state("HEARING — ANSWER 2");
    const deepgram::Heard a2_turn = listenWithRetry("answer 2", true);
    likes[1] = a2_turn.likes; umms[1] = a2_turn.umms; grades[1] = answerGrade(likes[1], umms[1]);
    conversation.push_back("INTERVIEWEE A2: " + describeTurn(a2_turn));

    state("SPEAKING — FINAL PROMPT");
    conversation.push_back("INTERVIEWER FINAL PROMPT: " FINAL_PROMPT_TEXT);
    speak(FINAL_PROMPT_TEXT, true);

    state("WAITING FOR END");
    const deepgram::Heard a3_turn = listenWithRetry("final response / waiting for end", true);
    likes[2] = a3_turn.likes; umms[2] = a3_turn.umms; grades[2] = answerGrade(likes[2], umms[2]);
    conversation.push_back("INTERVIEWEE A3 (not fed to LLM): " + describeTurn(a3_turn));

    state("THANKS");
    conversation.push_back("INTERVIEWER: " GOODBYE_TEXT);
    saveReport(number, dress, likes, umms, grades, conversation);
    speak(GOODBYE_TEXT, true);
    Serial.println("Session complete.");
}

// ============================================================ serial test commands
static void printHelp() {
    Serial.println(
        "\nCommands (type and press Enter):\n"
        "  start         start the next interview now\n"
        "  mic           microphone level meter for 10 s (tune MIC_GAIN in config.h)\n"
        "  camera        5 s clothing analysis only\n"
        "  say <text>    speak text through the speaker (Deepgram TTS)\n"
        "  listen        one hearing turn (Deepgram STT + correction + filler CNN)\n"
        "  ask <intro>   generate question 1 for an introduction (on-device LM)\n"
        "  reports       list saved reports\n"
        "  report <n>    print report n\n"
        "  clearcache    delete cached prompt audio\n"
        "  status        memory and Wi-Fi status\n");
}

static void listReports() {
    File dir = LittleFS.open("/reports");
    if (!dir || !dir.isDirectory()) { Serial.println("No reports yet."); return; }
    for (File f = dir.openNextFile(); f; f = dir.openNextFile())
        Serial.printf("  %s  (%u bytes)\n", f.name(), (unsigned)f.size());
}

static void handleCommand(String line) {
    line.trim();
    if (!line.length()) return;
    const int sp = line.indexOf(' ');
    String cmd = sp < 0 ? line : line.substring(0, sp);
    String arg = sp < 0 ? String() : line.substring(sp + 1);
    cmd.toLowerCase();
    arg.trim();

    if (cmd == "help") printHelp();
    else if (cmd == "start") g_start_now = true;
    else if (cmd == "mic") {
        audio::enableStt(false);
        for (int i = 0; i < 40; ++i) {
            const float rms = audio::lastRms();
            const int bars = (int)(rms * 400);
            Serial.printf("RMS %.4f |%-40.*s|%s\n", rms, bars > 40 ? 40 : bars, "########################################",
                          rms < 0.005f ? " (below the CNN noise gate 0.005)" : "");
            delay(250);
        }
    } else if (cmd == "camera") analyseClothing(5000);
    else if (cmd == "say") speak(arg.length() ? arg.c_str() : GREETING_TEXT, false);
    else if (cmd == "listen") {
        deepgram::Heard h;
        if (ensureWifi() && deepgram::listenTurn("test", true, h))
            Serial.printf("RAW: %s\nPROCESSED: %s\nLikes=%d Umm=%d\n", h.raw.c_str(), h.processed.c_str(), h.likes, h.umms);
    } else if (cmd == "ask") {
        const String q = generateQuestion(arg.length() ? arg : String("Hi, I am Rohit. I built a robot."), nullptr, nullptr, FALLBACK_Q1);
        Serial.printf("Q1: %s\n", q.c_str());
    } else if (cmd == "reports") listReports();
    else if (cmd == "report") {
        File f = LittleFS.open("/reports/interviewee_" + arg + ".txt", "r");
        if (!f) Serial.println("No such report.");
        else { while (f.available()) Serial.write(f.read()); f.close(); }
    } else if (cmd == "clearcache") {
        File dir = LittleFS.open("/tts");
        std::vector<String> names;
        if (dir && dir.isDirectory())
            for (File f = dir.openNextFile(); f; f = dir.openNextFile()) names.push_back(String("/tts/") + f.name());
        for (auto &n : names) LittleFS.remove(n);
        Serial.printf("Removed %u cached prompts.\n", (unsigned)names.size());
    } else if (cmd == "status") {
        Serial.printf("Free heap %u, free PSRAM %u, Wi-Fi %s, flash used %u/%u\n", ESP.getFreeHeap(), ESP.getFreePsram(),
                      WiFi.status() == WL_CONNECTED ? WiFi.localIP().toString().c_str() : "disconnected",
                      (unsigned)LittleFS.usedBytes(), (unsigned)LittleFS.totalBytes());
    } else Serial.println("Unknown command. Type help.");
}

// Wait up to ms, handling serial commands and the BOOT button. Returns early on "start" / button.
// hold_after_command: once a command has been typed, keep waiting until "start" / BOOT (hardware testing).
static void waitWithCommands(uint32_t ms, bool hold_after_command = false) {
    static String line;
    const uint32_t start = millis();
    uint32_t last_note = 0;
    g_start_now = false;
    bool holding = false;
    while ((holding || millis() - start < ms) && !g_start_now) {
        while (Serial.available()) {
            const char c = (char)Serial.read();
            if (c == '\n' || c == '\r') {
                if (line.length() && hold_after_command && !holding) {
                    holding = true;
                    Serial.println("[Test mode] Auto-start paused. Type start or press BOOT to begin the interview.");
                }
                handleCommand(line);
                line = "";
            } else {
                line += c;
            }
        }
        if (digitalRead(BUTTON_PIN) == LOW) g_start_now = true;
        if (!holding && millis() - last_note > 30000) {
            last_note = millis();
            Serial.printf("[Waiting] next interview in %lu s (press BOOT or type start; help for commands)\n",
                          (unsigned long)((ms - (millis() - start)) / 1000));
        }
        delay(10);
    }
}

// ============================================================ setup / loop
void setup() {
    Serial.begin(115200);
    delay(1500);
    Serial.println("\n\nThe AI Interviewer - ESP32-S3");
    pinMode(BUTTON_PIN, INPUT_PULLUP);

    if (!psramFound()) Serial.println("WARNING: PSRAM not found - check the board settings (N16R8, OPI PSRAM).");
    if (!LittleFS.begin(true)) Serial.println("WARNING: LittleFS mount failed; reports and prompt cache disabled.");
    LittleFS.mkdir("/reports");
    LittleFS.mkdir("/tts");

    if (!audio::begin()) Serial.println("ERROR: I2S audio init failed (check MIC_PIN_* / SPK_PIN_*).");
    if (!filler::begin()) Serial.println("ERROR: filler CNN init failed.");
    if (!camera::begin()) Serial.println("ERROR: camera init failed (check CAM_PIN_* in config.h and the ribbon cable).");

    Serial.println("Loading the interview LM...");
    if (lm_init() != 0) Serial.println("ERROR: not enough PSRAM for the interview LM.");

    ensureWifi();
    Serial.printf("Free heap %u, free PSRAM %u\n", ESP.getFreeHeap(), ESP.getFreePsram());
    Serial.println("\nAI interviewer ready. Initial state: DRESS ANALYZE. Person-detection state is skipped.");
    printHelp();
    Serial.println("Starting the first interview in 10 s (type a command to test hardware first).");
    waitWithCommands(10000, true);
}

void loop() {
    static int number = 0;
    if (number == 0) number = nextIntervieweeNumber();
    runSession(number);
    ++number;
    state("WAITING FOR NEXT INTERVIEW");
    Serial.printf("Next session begins in %d seconds.\n", POST_INTERVIEW_WAIT_MS / 1000);
    waitWithCommands(POST_INTERVIEW_WAIT_MS);
}
