#include "deepgram.h"

#include <ArduinoJson.h>
#include <HTTPClient.h>
#include <LittleFS.h>
#include <WebSocketsClient.h>
#include <WiFi.h>
#include <WiFiClientSecure.h>

#include <vector>

#include "audio_io.h"
#include "config.h"
#include "filler_detector.h"
#include "models/text_fix.h"
#include "model_data/model_data.h"
#include "secrets.h"

namespace deepgram {

static const char *HOST = "api.deepgram.com";

static String urlEncode(const char *s) {
    static const char *hex = "0123456789ABCDEF";
    String out;
    for (; *s; ++s) {
        const unsigned char c = (unsigned char)*s;
        if (isalnum(c) || c == '-' || c == '_' || c == '.' || c == '~') {
            out += (char)c;
        } else if (c == ' ') {
            out += '+';
        } else {
            out += '%';
            out += hex[c >> 4];
            out += hex[c & 15];
        }
    }
    return out;
}

// ============================================================ speech to text
// Mirrors TurnAssembler in Preprocessor/STT/deepgram_mic_vocab_test.py.
struct Turn {
    String finals;
    String interim;
    bool pending = false;
    bool has_speech = false;
    uint32_t last_speech_ms = 0;
    std::vector<String> low_words;
    bool connected = false;
    bool closed = false;
    String error;

    bool complete(uint32_t now) const {
        if (finals.length() == 0 || !has_speech) return false;
        const uint32_t silent = now - last_speech_ms;
        return silent >= (uint32_t)(TF_TURN_END_SILENCE_MS + (pending ? TF_PENDING_GRACE_MS : 0));
    }
};

static WebSocketsClient s_ws;
static Turn *s_turn = nullptr;

static void handleResult(const char *json, size_t len) {
    JsonDocument filter;
    filter["type"] = true;
    filter["is_final"] = true;
    JsonObject alt = filter["channel"]["alternatives"].add<JsonObject>();
    alt["transcript"] = true;
    JsonObject w = alt["words"].add<JsonObject>();
    w["word"] = true;
    w["confidence"] = true;

    JsonDocument doc;
    if (deserializeJson(doc, json, len, DeserializationOption::Filter(filter))) return;
    const char *type = doc["type"] | "";
    if (!strcmp(type, "Error")) {
        s_turn->error = String(json).substring(0, 300);
        return;
    }
    if (strcmp(type, "Results")) return;
    JsonObject best = doc["channel"]["alternatives"][0];
    String transcript = best["transcript"] | "";
    transcript.trim();
    const bool is_final = doc["is_final"] | false;
    if (transcript.length() == 0) {
        if (is_final) s_turn->pending = false;
        return;
    }
    s_turn->has_speech = true;
    s_turn->last_speech_ms = millis();
    if (is_final) {
        if (s_turn->finals.length()) s_turn->finals += ' ';
        s_turn->finals += transcript;
        s_turn->interim = "";
        s_turn->pending = false;
        for (JsonObject word : best["words"].as<JsonArray>()) {
            const float conf = word["confidence"] | 1.0f;
            if (conf >= TF_LOW_CONFIDENCE) continue;
            String token = word["word"] | "";
            token.toLowerCase();
            // keep only [a-z0-9'] characters, like WORD_RE
            String clean;
            for (size_t i = 0; i < token.length(); ++i) {
                const char c = token[i];
                if (isalnum((unsigned char)c) || c == '\'') clean += c;
            }
            if (clean.length()) s_turn->low_words.push_back(clean);
        }
    } else {
        s_turn->interim = transcript;
        s_turn->pending = true;
    }
}

static void onWsEvent(WStype_t type, uint8_t *payload, size_t length) {
    if (!s_turn) return;
    switch (type) {
        case WStype_CONNECTED: s_turn->connected = true; break;
        case WStype_DISCONNECTED: s_turn->closed = true; break;
        case WStype_TEXT: handleResult((const char *)payload, length); break;
        case WStype_ERROR: s_turn->error = "websocket error"; break;
        default: break;
    }
}

static String listenPath() {
    String path = "/v1/listen?model=" DEEPGRAM_STT_MODEL "&language=" DEEPGRAM_LANGUAGE
                  "&encoding=linear16&channels=1&interim_results=true&punctuate=true&smart_format=true"
                  "&vad_events=true";
    path += "&sample_rate=" + String(MIC_SAMPLE_RATE);
    path += "&endpointing=" + String(TF_ENDPOINTING_MS);
    path += "&utterance_end_ms=" + String(TF_UTTERANCE_END_MS);
    for (int i = 0; i < tf_keyterm_count(); ++i) path += "&keyterm=" + urlEncode(tf_keyterm(i));
    return path;
}

static void pump(uint32_t ms) {
    const uint32_t start = millis();
    while (millis() - start < ms) {
        s_ws.loop();
        delay(2);
    }
}

bool listenTurn(const char *turn_name, bool count_fillers, Heard &out) {
    Turn turn;
    s_turn = &turn;
    out = Heard();

    Serial.printf("Listening (%s). Speak after the microphone opens; the turn ends after %.1f s of silence. "
                  "Maximum %d seconds.\n", turn_name, TF_TURN_END_SILENCE_MS / 1000.0f, STT_MAX_TURN_MS / 1000);

    s_ws.onEvent(onWsEvent);
    s_ws.setExtraHeaders("Authorization: Token " DEEPGRAM_API_KEY);
    s_ws.setReconnectInterval(60000);
    s_ws.beginSSL(HOST, 443, listenPath().c_str(), "", "");

    const uint32_t connect_start = millis();
    while (!turn.connected && turn.error.length() == 0 && millis() - connect_start < 15000) {
        s_ws.loop();
        delay(5);
    }
    if (!turn.connected) {
        Serial.printf("[STT] Could not connect to Deepgram %s\n", turn.error.c_str());
        s_ws.disconnect();
        s_turn = nullptr;
        return false;
    }
    Serial.println("[STT] Connected to Deepgram; microphone is live.");

    audio::enableStt(true);
    filler::start(count_fillers);
    static uint8_t chunk[4410];  // 100 ms of 16-bit audio at 22050 Hz
    const uint32_t start = millis();
    uint32_t last_print = 0;
    bool timed_out = false;

    for (;;) {
        s_ws.loop();
        while (audio::sttAvailable() >= sizeof(chunk)) {
            const size_t n = audio::readStt(chunk, sizeof(chunk));
            if (n) s_ws.sendBIN(chunk, n);
        }
        const uint32_t now = millis();
        if (turn.error.length() || turn.closed) {
            Serial.printf("\n[STT] Deepgram error: %s\n", turn.error.length() ? turn.error.c_str() : "connection closed");
            break;
        }
        if (turn.complete(now)) break;
        if (now - start >= STT_MAX_TURN_MS) {
            timed_out = true;
            break;
        }
        if (turn.pending && now - last_print > 300) {
            String shown = turn.finals + " " + turn.interim;
            if (shown.length() > 150) shown = shown.substring(shown.length() - 150);
            Serial.printf("\r[STT interim] %-150s", shown.c_str());
            last_print = now;
        }
        delay(5);
    }

    audio::enableStt(false);
    filler::stop();

    if (timed_out && !turn.error.length()) {
        // Ask Deepgram to finalise what it has heard so far.
        s_ws.sendTXT("{\"type\":\"Finalize\"}");
        const uint32_t t0 = millis();
        while (millis() - t0 < 2000 && (turn.pending || turn.finals.length() == 0) && !turn.closed) {
            s_ws.loop();
            delay(5);
        }
        Serial.println("\n[STT] 30-second limit reached; ending hearing.");
    } else {
        Serial.println();
    }
    if (!turn.closed) {
        s_ws.sendTXT("{\"type\":\"CloseStream\"}");
        pump(150);
    }
    s_ws.disconnect();
    s_turn = nullptr;

    out.raw = turn.finals.length() ? turn.finals : turn.interim;
    out.raw.trim();
    out.likes = filler::likes();
    out.umms = filler::umms();
    if (out.raw.length() == 0) return false;

    // Correct names / vocabulary, only touching words Deepgram was unsure of.
    std::vector<const char *> low;
    for (auto &w : turn.low_words) low.push_back(w.c_str());
    const size_t cap = out.raw.length() * 2 + 64;
    char *buf = (char *)malloc(cap);
    int changes = 0;
    if (buf) {
        changes = tf_correct(out.raw.c_str(), low.data(), (int)low.size(), buf, cap);
        out.processed = buf;
        free(buf);
    } else {
        out.processed = out.raw;
    }
    out.processed.trim();
    if (changes) Serial.printf("[Preprocessor] %s -> %s\n", out.raw.c_str(), out.processed.c_str());
    else Serial.printf("[Transcript] %s\n", out.processed.c_str());
    return true;
}

// ============================================================ text to speech
// Streams Deepgram's raw 16-bit PCM straight to the I2S amplifier (and optionally to a cache file).
class SpeakerSink : public Stream {
public:
    explicit SpeakerSink(File *cache) : cache_(cache) {}
    size_t write(uint8_t b) override { return write(&b, 1); }
    size_t write(const uint8_t *data, size_t len) override {
        if (cache_ && *cache_) cache_->write(data, len);
        size_t i = 0;
        static int16_t samples[512];
        size_t n = 0;
        if (has_carry_ && len) {
            samples[n++] = (int16_t)(carry_ | (data[0] << 8));
            has_carry_ = false;
            i = 1;
        }
        for (; i + 1 < len; i += 2) {
            samples[n++] = (int16_t)(data[i] | (data[i + 1] << 8));
            if (n == 512) { audio::playPcm16(samples, n); n = 0; }
        }
        if (i < len) { carry_ = data[i]; has_carry_ = true; }
        if (n) audio::playPcm16(samples, n);
        total_ += len;
        return len;
    }
    int available() override { return 0; }
    int read() override { return -1; }
    int peek() override { return -1; }
    void flush() override {}
    size_t total() const { return total_; }

private:
    File *cache_;
    uint8_t carry_ = 0;
    bool has_carry_ = false;
    size_t total_ = 0;
};

static String cachePath(const char *text) {
    uint32_t h = 2166136261u;  // FNV-1a of model + text
    for (const char *p = DEEPGRAM_TTS_MODEL "|"; *p; ++p) h = (h ^ (uint8_t)*p) * 16777619u;
    for (const char *p = text; *p; ++p) h = (h ^ (uint8_t)*p) * 16777619u;
    char name[32];
    snprintf(name, sizeof(name), "/tts/%08lx.pcm", (unsigned long)h);
    return String(name);
}

static bool playFile(const String &path) {
    File f = LittleFS.open(path, "r");
    if (!f || f.size() < 2) return false;
    static int16_t buf[1024];
    size_t n;
    while ((n = f.read((uint8_t *)buf, sizeof(buf))) >= 2) audio::playPcm16(buf, n / 2);
    f.close();
    audio::speakerFlush();
    return true;
}

bool speak(const char *text, bool cache) {
    Serial.printf("[TTS] %s\n", text);
    const String path = cachePath(text);
    if (cache && LittleFS.exists(path) && playFile(path)) {
        Serial.println("[TTS] Played from flash cache.");
        return true;
    }

    WiFiClientSecure client;
    client.setInsecure();
    HTTPClient http;
    String url = String("https://") + HOST + "/v1/speak?model=" DEEPGRAM_TTS_MODEL
                 "&encoding=linear16&container=none&sample_rate=" + String(TTS_SAMPLE_RATE);
    if (!http.begin(client, url)) {
        Serial.println("[TTS] Could not start the HTTPS request.");
        return false;
    }
    http.setTimeout(20000);
    http.addHeader("Authorization", "Token " DEEPGRAM_API_KEY);
    http.addHeader("Content-Type", "application/json");
    JsonDocument body;
    body["text"] = text;
    String json;
    serializeJson(body, json);

    Serial.println("[TTS] Sending text to Deepgram...");
    const int code = http.POST(json);
    if (code != 200) {
        Serial.printf("[TTS] Deepgram returned HTTP %d: %s\n", code, code > 0 ? http.getString().substring(0, 300).c_str() : "");
        http.end();
        return false;
    }

    File file;
    const String tmp = path + ".tmp";
    if (cache) file = LittleFS.open(tmp, "w");
    SpeakerSink sink(cache && file ? &file : nullptr);
    Serial.println("[TTS] Playing speech...");
    const int written = http.writeToStream(&sink);
    http.end();
    audio::speakerFlush();
    if (file) {
        file.close();
        if (written > 0) LittleFS.rename(tmp, path);
        else LittleFS.remove(tmp);
    }
    if (written <= 0) {
        Serial.printf("[TTS] Stream error %d\n", written);
        return false;
    }
    Serial.println("[TTS] Playback finished.");
    return true;
}

}  // namespace deepgram
