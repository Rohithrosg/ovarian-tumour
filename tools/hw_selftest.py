"""Talk to the real ESP32 from the PC and check its answers. No models needed.

  python tools/hw_selftest.py            # lists COM ports, uses the only one found
  python tools/hw_selftest.py COM5       # use COM5

Look at the board while it runs: LEDs, buzzer and OLED should follow each line.
Research prototype. Not a medical diagnosis.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.device import DeviceError, SerialDevice, list_serial_ports  # noqa: E402

EXPECT = {"LOW": (0, 255, 0), "HIGH": (255, 0, 0), "DEFER": (255, 120, 0)}


def main() -> int:
    ports = list_serial_ports()
    print("Serial ports:", ports or "none")
    port = sys.argv[1] if len(sys.argv) > 1 else (ports[0][0] if len(ports) == 1 else None)
    if not port:
        print("Give the port name, for example: python tools/hw_selftest.py COM5")
        return 2
    dev = SerialDevice(port)
    try:
        dev.connect()
    except DeviceError as e:
        print("FAIL connect:", e)
        return 1
    print(f"OK   connected on {port}")
    failures = 0
    for label, p, s in (("LOW", 0.123, 0.034), ("HIGH", 0.912, 0.041), ("DEFER", 0.541, 0.187)):
        try:
            reply = dev.send(label, p, s).strip()
            st = dev.read_state()
            ok = (st.r, st.g, st.b) == EXPECT[label]
        except DeviceError as e:
            reply, ok = f"error {e}", False
        failures += not ok
        print(f"{'OK  ' if ok else 'FAIL'} {label},{p:.3f},{s:.3f} -> {reply}")
        time.sleep(3)                                  # time to look and listen
    before = dev.read_state()
    for bad, why in (("MAYBE,0.5,0.1\n", "bad label"), ("HIGH,1.5,0.1\n", "p out of range")):
        try:
            dev.send_raw(bad)
            ok = False
        except DeviceError as e:
            ok = why in str(e)
        ok = ok and dev.read_state() == before
        failures += not ok
        print(f"{'OK  ' if ok else 'FAIL'} bad line {bad.strip()!r} rejected, state kept")
    dev.disconnect()
    print("ALL PASSED" if not failures else f"{failures} CHECK(S) FAILED")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
