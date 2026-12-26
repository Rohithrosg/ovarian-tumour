# Wiring: ESP32 result display

Research prototype. Not a medical diagnosis.
The ESP32 only displays the result from the app. It does not detect anything.

Board: ESP32 DevKit, **38 pins** (Mani's board; USB at the top, left pins CLK..GND, right pins 5V..3V3).
Everything runs at 3.3 V. Open `hardware/wiring_guide/picture_guide.html` (or the PDF next to it) for the
step-by-step pictures, English + Tamil. Always follow the labels printed on the board.
On a full breadboard this board leaves a free hole only beside its left pin row, so the 6 wires that
start on the right side (3V3, GND, G14, G27, G26, G25) need a female end that pushes onto the pin.

## Pin table

| Part | Part pin | ESP32 pin | Wire colour (picture guide) |
|---|---|---|---|
| ESP32 | 3V3 (bottom right) | right red rail (+) | red |
| ESP32 | GND (right side) | right blue rail (−) | black |
| ESP32 | GND (left side) | left blue rail (−) | black |
| Rails | right red rail | left red rail (3.3 V bridge) | red |
| OLED SSD1306 0.96", I2C 0x3C | VCC | front red rail (3.3 V) | red |
| OLED | GND | front blue rail | black |
| OLED | SCL | GPIO 22 | yellow |
| OLED | SDA | GPIO 21 | blue |
| Red LED (HIGH) | long leg + via 220 Ω resistor | GPIO 25 | orange |
| Red LED | short leg − | back blue rail (GND) | black |
| Green LED (LOW) | long leg + via 220 Ω resistor | GPIO 26 | green |
| Green LED | short leg − | back blue rail (GND) | black |
| Active buzzer | + | GPIO 14 | pink |
| Active buzzer | − | back blue rail (GND) | black |
| Push button (clear) | one side | GPIO 27 | purple |
| Push button | other side | front blue rail (GND) | black |
| Keypad pin 1 R1 | | GPIO 15 | brown |
| Keypad pin 2 R2 | | GPIO 4 | white |
| Keypad pin 3 R3 | | GPIO 16 | grey |
| Keypad pin 4 R4 | | GPIO 17 | teal |
| Keypad pin 5 C1 | | GPIO 5 | lime |
| Keypad pin 6 C2 | | GPIO 18 | violet |
| Keypad pin 7 C3 | | GPIO 19 | rose |
| Keypad pin 8 C4 | | GPIO 23 | sky blue |

Power: USB cable from the 5 V 1 A adapter to the ESP32 USB socket. Never connect the adapter to a pin.

## Results on the device

| Label | Screen | LEDs | Buzzer |
|---|---|---|---|
| LOW | NEGATIVE, "Low risk" | green (r=0, g=255) | 1 short beep |
| HIGH | POSITIVE, "High risk" | red (r=255, g=0) | 3 long beeps |
| DEFER | RECHECK, "Further evaluation" | red 255 + green 120 (both on, looks amber) | 2 short beeps |

POSITIVE means high risk and needs specialist follow-up. It is never shown without "Not a diagnosis".

## Keypad (for testing without the app)
`1` LOW demo, `2` HIGH demo, `3` DEFER demo, `0` clear, `*` LED and buzzer self-test, `D` key-test
screen (shows each key you press; the push button leaves it). Pressing the push button clears the display.
Do not hold a key while plugging the USB in (GPIO 5 and 15 are read at start-up).
