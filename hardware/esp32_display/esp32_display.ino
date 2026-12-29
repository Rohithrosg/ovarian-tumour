/*
  Ovarian tumour demo: result display for an ESP32 DevKit (30 pin).
  Research prototype. Not a medical diagnosis.

  The ESP32 ONLY DISPLAYS the result sent by the app. It does not detect anything.

  Serial, 115200 baud, one line each way:
    app    -> device:  LABEL,p,s\n          LABEL = LOW | HIGH | DEFER
    device -> app:     STATE,label,r,g,b\n  r,g,b = LED values (0-255) really set, sent after the
                                            OLED and LEDs were updated
                       ERR,reason\n         bad line; the device keeps its previous state

  Parts (see hardware/README.md and docs/WIRING.md):
    OLED SSD1306 128x64 I2C 0x3C   SDA 21, SCL 22
    Red LED   GPIO 25 (220 ohm)    Green LED GPIO 26 (220 ohm)
    Buzzer (active) GPIO 14        Push button GPIO 27 to GND (clear)
    4x4 keypad rows 15 4 16 17, columns 5 18 19 23

  Libraries (Arduino Library Manager): Adafruit SSD1306, Adafruit GFX Library, Keypad (Mark Stanley)
  Board: "ESP32 Dev Module".
*/
#include <Wire.h>
#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>
#include <Keypad.h>
#include "protocol.h"

// ---------- pins ----------
const int PIN_OLED_SDA = 21, PIN_OLED_SCL = 22;
const int PIN_LED_R = 25, PIN_LED_G = 26;   // the third channel (blue) does not exist: always 0
const int PIN_BUZZER = 14;
const int PIN_BUTTON = 27;
// Set KEYPAD_REVERSED to 1 if the keypad header was wired from the other end
// (keypad pin 1 to G23 ... pin 8 to G15). Normal wiring: pin 1 to G15 ... pin 8 to G23.
// NOTE: the first prototype board needed 1 here (rows {23,19,18,5}, cols {17,16,4,15}). If key
// 1 shows the wrong letter on your board, set this to 1 and upload again.
#define KEYPAD_REVERSED 0
#if KEYPAD_REVERSED
byte ROW_PINS[4] = {23, 19, 18, 5};
byte COL_PINS[4] = {17, 16, 4, 15};
#else
byte ROW_PINS[4] = {15, 4, 16, 17};
byte COL_PINS[4] = {5, 18, 19, 23};
#endif
char KEYS[4][4] = {{'1', '2', '3', 'A'}, {'4', '5', '6', 'B'}, {'7', '8', '9', 'C'}, {'*', '0', '#', 'D'}};

// ---------- same values as src/device.py ----------
const uint8_t LED_RGB[3][3] = {{0, 255, 0}, {255, 0, 0}, {255, 120, 0}};   // LOW green, HIGH red, DEFER amber
const char* const VERDICT[3] = {"NEGATIVE", "POSITIVE", "RECHECK"};
const char* const STATUS[3] = {"Low risk", "High risk", "Further evaluation"};
const char* const NAME[3] = {"LOW", "HIGH", "DEFER"};
const uint8_t BEEPS[3] = {1, 3, 2};
const uint16_t BEEP_MS[3] = {150, 400, 150};
const uint16_t BEEP_GAP_MS = 150;

Adafruit_SSD1306 oled(128, 64, &Wire, -1);
Keypad keypad = Keypad(makeKeymap(KEYS), ROW_PINS, COL_PINS, 4, 4);
bool oledOk = false;

uint8_t setR = 0, setG = 0, setB = 0;      // what is really on the LED pins now
int curLabel = -1;                          // -1 = waiting
bool keyTestMode = false;

// ---------- LED (PWM) ----------
void ledBegin() {
#if ESP_ARDUINO_VERSION_MAJOR >= 3
  ledcAttach(PIN_LED_R, 5000, 8);
  ledcAttach(PIN_LED_G, 5000, 8);
#else
  ledcSetup(0, 5000, 8); ledcAttachPin(PIN_LED_R, 0);
  ledcSetup(1, 5000, 8); ledcAttachPin(PIN_LED_G, 1);
#endif
}
void ledWriteRaw(int pin, int ch, uint8_t v) {
#if ESP_ARDUINO_VERSION_MAJOR >= 3
  ledcWrite(pin, v);
#else
  ledcWrite(ch, v);
#endif
}
void setLeds(uint8_t r, uint8_t g) {
  ledWriteRaw(PIN_LED_R, 0, r);
  ledWriteRaw(PIN_LED_G, 1, g);
  setR = r; setG = g; setB = 0;
}

// ---------- buzzer (no blocking: serial stays responsive) ----------
uint8_t beepsLeft = 0; uint16_t beepMs = 0; bool beepOn = false; unsigned long beepT = 0;
void startBeeps(uint8_t n, uint16_t ms) { beepsLeft = n; beepMs = ms; beepOn = false; beepT = millis() - 1000; digitalWrite(PIN_BUZZER, LOW); }
void buzzerTick() {
  unsigned long now = millis();
  if (beepOn) {
    if (now - beepT >= beepMs) { digitalWrite(PIN_BUZZER, LOW); beepOn = false; beepT = now; }
  } else if (beepsLeft > 0 && now - beepT >= BEEP_GAP_MS) {
    digitalWrite(PIN_BUZZER, HIGH); beepOn = true; beepT = now; beepsLeft--;
  }
}

// ---------- OLED: exact layout of oled_layout() in src/device.py ----------
void oledText(int x, int y, int size, const char* t) { oled.setTextSize(size); oled.setCursor(x, y); oled.print(t); }
void drawResult(int label, float p, float s) {
  if (!oledOk) return;
  char line[24];
  oled.clearDisplay(); oled.setTextColor(SSD1306_WHITE);
  oledText(0, 0, 1, "OVARIAN RISK DEMO");
  oledText(0, 12, 2, VERDICT[label]);
  snprintf(line, sizeof line, "p=%.3f s=%.3f", p, s);
  oledText(0, 32, 1, line);
  oledText(0, 44, 1, STATUS[label]);
  oledText(0, 56, 1, "Not a diagnosis");
  oled.display();
}
void drawIdle(const char* l2) {
  if (!oledOk) return;
  oled.clearDisplay(); oled.setTextColor(SSD1306_WHITE);
  oledText(0, 0, 1, "OVARIAN RISK DEMO");
  oledText(0, 20, 1, l2);
  oledText(0, 56, 1, "Not a diagnosis");
  oled.display();
}
void showKey(char k) {
  if (!oledOk) return;
  char t[16];
  oled.clearDisplay(); oled.setTextColor(SSD1306_WHITE);
  oledText(0, 0, 1, "KEYPAD TEST");
  snprintf(t, sizeof t, "%c", k);
  oledText(0, 16, 3, t);
  oledText(0, 48, 1, "Button = exit");
  oled.display();
}

// ---------- show a result everywhere ----------
void showResult(int label, float p, float s) {
  keyTestMode = false;
  drawResult(label, p, s);                                   // OLED first
  setLeds(LED_RGB[label][0], LED_RGB[label][1]);             // then LEDs
  startBeeps(BEEPS[label], BEEP_MS[label]);
  curLabel = label;
}
void clearToIdle(const char* msg) {
  keyTestMode = false; curLabel = -1;
  setLeds(0, 0); startBeeps(0, 0); drawIdle(msg);
}

// ---------- serial ----------
char rx[PROTO_MAX_LINE + 2]; size_t rxLen = 0; bool rxOver = false;
void handleLine() {
  ProtoRequest rq;
  const char* err = rxOver ? "bad length" : protoParse(rx, rxLen, &rq);
  if (err) { Serial.print("ERR,"); Serial.print(err); Serial.print('\n'); return; }   // keep previous state
  showResult(rq.label, rq.p, rq.s);
  Serial.printf("STATE,%s,%u,%u,%u\n", NAME[rq.label], setR, setG, setB);
}
void serialTick() {
  while (Serial.available()) {
    char c = (char)Serial.read();
    if (c == '\n') { handleLine(); rxLen = 0; rxOver = false; }
    else if (rxLen < sizeof(rx) - 1) rx[rxLen++] = c;
    else rxOver = true;
  }
}

// ---------- local keys (for testing without the app) ----------
const float DEMO_P[3] = {0.123, 0.912, 0.541}, DEMO_S[3] = {0.034, 0.041, 0.187};
bool lastButton = true; unsigned long buttonT = 0;
void selfTest() {
  setLeds(255, 0); delay(250); setLeds(0, 255); delay(250); setLeds(255, 120); delay(250); setLeds(0, 0);
  digitalWrite(PIN_BUZZER, HIGH); delay(120); digitalWrite(PIN_BUZZER, LOW);
}
void keyTick() {
  char k = keypad.getKey();
  if (k) {
    if (keyTestMode) showKey(k);
    else if (k == '1') showResult(0, DEMO_P[0], DEMO_S[0]);
    else if (k == '2') showResult(1, DEMO_P[1], DEMO_S[1]);
    else if (k == '3') showResult(2, DEMO_P[2], DEMO_S[2]);
    else if (k == '0') clearToIdle("Waiting for app");
    else if (k == '*') { selfTest(); clearToIdle("Waiting for app"); }
    else if (k == 'D') { keyTestMode = true; showKey('?'); }
  }
  bool b = digitalRead(PIN_BUTTON);
  if (!b && lastButton && millis() - buttonT > 50) { clearToIdle("Waiting for app"); buttonT = millis(); }
  lastButton = b;
}

void setup() {
  Serial.begin(115200);
  pinMode(PIN_BUZZER, OUTPUT); digitalWrite(PIN_BUZZER, LOW);
  pinMode(PIN_BUTTON, INPUT_PULLUP);
  ledBegin(); setLeds(0, 0);
  Wire.begin(PIN_OLED_SDA, PIN_OLED_SCL);
  oledOk = oled.begin(SSD1306_SWITCHCAPVCC, 0x3C);
  selfTest();
  clearToIdle(oledOk ? "Waiting for app" : "OLED?");
}
void loop() {
  serialTick();
  buzzerTick();
  keyTick();
}
