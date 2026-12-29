# Hardware test checklist

Research prototype. Not a medical diagnosis. Tick each line. Write down anything that fails.

## A. Before power (USB unplugged)
- [ ] No wire touches the VIN pin. Nothing from the 5 V adapter goes to a breadboard hole.
- [ ] Each LED has its own 220 Ω resistor; long leg on the resistor side.
- [ ] OLED VCC is on the 3.3 V rail, not 5 V.
- [ ] Wires match the table in `docs/WIRING.md` (colours in the picture guide).

## B. Power on and upload
- [ ] ESP32 appears in Device Manager as a COM port.
- [ ] Upload finishes without error.
- [ ] After reset: red, green, amber flash, 1 short beep, OLED "Waiting for app".

## C. Local checks with the keypad (no app)
- [ ] `1`: OLED NEGATIVE, green LED, 1 short beep.
- [ ] `2`: OLED POSITIVE, red LED, 3 long beeps.
- [ ] `3`: OLED RECHECK, both LEDs (amber), 2 short beeps.
- [ ] Every screen shows "Not a diagnosis" on the last line.
- [ ] `0` and the push button clear the display and LEDs.
- [ ] `D` key test: all 16 keys show the right character.

## D. With the PC
- [ ] `python tools\hw_selftest.py COMx` prints ALL PASSED and the board matches each line.
- [ ] In the app: Real ESP32 (USB), Connect works, the log shows `STATE,...` from the board.
- [ ] Analyse a patient: board and the app's device panel show the same result.
- [ ] Unplug the USB while connected: the app shows an error, no crash. Plug in and Connect again.
- [ ] Try the Disconnect button, then Connect again.
