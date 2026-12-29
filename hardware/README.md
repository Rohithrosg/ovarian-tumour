# ESP32 result display: build, upload and test (Windows 11)

Research prototype. Not a medical diagnosis. The ESP32 only displays what the app sends.

1. Wire it: open `hardware/wiring_guide/picture_guide.html` (pictures, step by step) and see `docs/WIRING.md`.
2. Install the USB driver, Arduino IDE, board package and 3 libraries (below).
3. Upload `hardware/esp32_display/esp32_display.ino`.
4. Run the checks in `hardware/TEST_CHECKLIST.md`.
5. Start the app on the same PC, choose "Real ESP32 (USB)" in the Device tab, press Connect.

## 1. USB driver and COM port
1. Plug the ESP32 into the PC with a **data** USB cable (some cables only charge).
2. Open Device Manager > "Ports (COM & LPT)". You should see one new port, for example
   `Silicon Labs CP210x ... (COM5)` or `USB-SERIAL CH340 (COM5)`.
3. If there is no port, or a yellow warning sign, install the driver for the chip printed on the
   board (the small square chip near the USB socket): CP2102 -> "CP210x Universal Windows Driver"
   from Silicon Labs; CH340/CH341 -> "CH341SER" driver from WCH. Then unplug and plug again.

## 2. Arduino IDE 2
1. Install Arduino IDE 2.x from arduino.cc.
2. File > Preferences > "Additional boards manager URLs", add:
   `https://espressif.github.io/arduino-esp32/package_esp32_index.json`
3. Tools > Board > Boards Manager, search "esp32", install **esp32 by Espressif Systems** (2.x or 3.x both work).
4. Tools > Manage Libraries, install: **Adafruit SSD1306**, **Adafruit GFX Library** (accept its
   dependencies), and **Keypad** by Mark Stanley.
5. Open `hardware/esp32_display/esp32_display.ino`. Keep `protocol.h` in the same folder.
6. Tools > Board > esp32 > **ESP32 Dev Module**. Tools > Port > your COM port.
7. Click Upload (right arrow). If it shows "Connecting......", hold the **BOOT** button on the
   ESP32 until "Writing" starts, then let go.
8. Success looks like: the red LED, green LED and amber (both) flash, one short beep, and the OLED
   says "Waiting for app".

Close the Arduino Serial Monitor before you start the app: only one program can use the COM port.
(PlatformIO also works: board `esp32dev`, framework `arduino`, the same 3 libraries.)

## 3. Use it from the app
```powershell
.\.venv\Scripts\Activate.ps1
python tools\hw_selftest.py COM5     # quick check, no models needed (change COM5)
streamlit run app\app.py
```
In the app open the Virtual device / Device tab, pick **Real ESP32 (USB)**, choose the COM port,
press **Connect**, then analyse a patient. The panel shows the STATE line the board really sent.
The online demo cannot reach your COM port; run the app on the PC the ESP32 is plugged into.

## Serial protocol (115200 baud)
`LABEL,p,s\n` (LOW | HIGH | DEFER, 0 <= p <= 1, 0 <= s <= 0.5, 3 decimals) ->
`STATE,label,r,g,b\n` after the OLED and LEDs were updated, or `ERR,reason\n` (previous state kept).

## Problems
| Symptom | Try |
|---|---|
| No COM port | other USB cable (data), other port, install CP210x/CH340 driver |
| Upload fails "Connecting..." | hold BOOT while uploading; check the board is "ESP32 Dev Module" |
| "Access is denied" / port busy | close Serial Monitor and any other app using the port |
| App says "did not answer" | sketch not uploaded, wrong port, or Serial Monitor open |
| OLED blank | SDA/SCL swapped; VCC to 3V3 (not 5 V); address 0x3C (some are 0x3D: change it in the sketch) |
| LED never lights | LED turned round (long leg = +); resistor in line; wire on GPIO 25 / 26 |
| Buzzer silent | it must be an ACTIVE buzzer, + on GPIO 14 |
| Wrong keys | use key `D` (key test) and compare with the pin table in `docs/WIRING.md` |
| Compile error "Keypad.h" or "Adafruit_SSD1306.h" | install the libraries in step 2.4 |


## Keypad shows the wrong key
If keys give the wrong result (for example key 1 acts like another key), the keypad header is wired from the other end. In `esp32_display.ino` set `#define KEYPAD_REVERSED 1` and upload again. A key that never reacts is usually a loose jumper wire on its row or column pin (check GPIO 5 for key 0 on the first prototype).
