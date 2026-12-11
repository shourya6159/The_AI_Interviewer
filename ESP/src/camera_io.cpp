#include "camera_io.h"

#include <esp_camera.h>

#include "config.h"

namespace camera {

bool begin() {
    camera_config_t c = {};
    c.pin_pwdn = CAM_PIN_PWDN;
    c.pin_reset = CAM_PIN_RESET;
    c.pin_xclk = CAM_PIN_XCLK;
    c.pin_sccb_sda = CAM_PIN_SIOD;
    c.pin_sccb_scl = CAM_PIN_SIOC;
    c.pin_d7 = CAM_PIN_D7;
    c.pin_d6 = CAM_PIN_D6;
    c.pin_d5 = CAM_PIN_D5;
    c.pin_d4 = CAM_PIN_D4;
    c.pin_d3 = CAM_PIN_D3;
    c.pin_d2 = CAM_PIN_D2;
    c.pin_d1 = CAM_PIN_D1;
    c.pin_d0 = CAM_PIN_D0;
    c.pin_vsync = CAM_PIN_VSYNC;
    c.pin_href = CAM_PIN_HREF;
    c.pin_pclk = CAM_PIN_PCLK;
    c.xclk_freq_hz = CAM_XCLK_HZ;
    c.ledc_timer = LEDC_TIMER_0;
    c.ledc_channel = LEDC_CHANNEL_0;
    // Colour frames converted with the same weights as cv2.COLOR_BGR2GRAY on the laptop.
    c.pixel_format = PIXFORMAT_RGB565;
    c.frame_size = FRAMESIZE_VGA;  // 640x480, like a laptop webcam
    c.fb_count = 1;
    c.fb_location = CAMERA_FB_IN_PSRAM;
    c.grab_mode = CAMERA_GRAB_LATEST;

    esp_err_t err = esp_camera_init(&c);
    if (err != ESP_OK) {
        Serial.printf("[Camera] init failed: 0x%x\n", err);
        return false;
    }
    sensor_t *s = esp_camera_sensor_get();
    if (s) {
        Serial.printf("[Camera] sensor PID 0x%x%s\n", s->id.PID, s->id.PID == OV3660_PID ? " (OV3660)" : "");
        s->set_vflip(s, CAM_VFLIP);
        s->set_hmirror(s, CAM_HMIRROR);
    }
    // let auto-exposure settle
    for (int i = 0; i < 5; ++i) {
        camera_fb_t *fb = esp_camera_fb_get();
        if (fb) esp_camera_fb_return(fb);
    }
    return true;
}

bool captureGray(uint8_t *dst, int *w, int *h) {
    camera_fb_t *fb = esp_camera_fb_get();
    if (!fb) return false;
    if (fb->format != PIXFORMAT_RGB565 || fb->width > 640 || fb->height > 480) {
        esp_camera_fb_return(fb);
        return false;
    }
    const size_t n = (size_t)fb->width * fb->height;
    const uint8_t *p = fb->buf;
    for (size_t i = 0; i < n; ++i) {
        const uint16_t px = ((uint16_t)p[2 * i] << 8) | p[2 * i + 1];  // big-endian RGB565
        const uint32_t r = ((px >> 11) & 0x1F) * 255 / 31;
        const uint32_t g = ((px >> 5) & 0x3F) * 255 / 63;
        const uint32_t b = (px & 0x1F) * 255 / 31;
        dst[i] = (uint8_t)((r * 4899 + g * 9617 + b * 1868 + 8192) >> 14);  // 0.299 R + 0.587 G + 0.114 B
    }
    *w = fb->width;
    *h = fb->height;
    esp_camera_fb_return(fb);
    return true;
}

}  // namespace camera
