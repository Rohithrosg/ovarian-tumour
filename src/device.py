"""Result display device: one interface, a VirtualDevice now, a SerialDevice later (Phase 10).

Protocol (115200 baud, ASCII, one line each way):
  app -> device : "LABEL,p,s\\n"        LABEL in LOW | HIGH | DEFER, 0 <= p <= 1, 0 <= s <= 0.5
  device -> app : "STATE,label,r,g,b\\n" the LED values the device actually set (0-255 each)
                  "ERR,reason\\n"         line rejected; the device keeps its previous state

The device only displays a result; it does not detect anything.
Research prototype. Not a medical diagnosis.
"""
from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime

LABELS = ("LOW", "HIGH", "DEFER")
LED_RGB = {"LOW": (0, 255, 0), "HIGH": (255, 0, 0), "DEFER": (255, 120, 0)}  # green, red, amber
PIN_R, PIN_G, PIN_B = 25, 26, 27
OLED_W, OLED_H = 128, 64
OLED_STATUS = {"LOW": "Low risk", "HIGH": "High risk", "DEFER": "Further evaluation"}
# Screening-style verdict shown big on the device. POSITIVE = the model flags high risk of
# malignancy and the patient needs specialist follow-up; it is not a cancer diagnosis.
VERDICT = {"LOW": "NEGATIVE", "HIGH": "POSITIVE", "DEFER": "RECHECK"}
SYMBOL = {"LOW": "-", "HIGH": "+", "DEFER": "?"}
BUZZER = {"LOW": (1, 150), "HIGH": (3, 400), "DEFER": (2, 150)}   # (beeps, ms per beep), GPIO 14
PIN_BUZZER = 14
BAR_SEGMENTS = 10
MAX_LINE = 64


class DeviceError(Exception):
    pass


class DeviceNotConnectedError(DeviceError):
    pass


@dataclass(frozen=True)
class DeviceState:
    """What the device reported in its STATE reply, plus the p and s it acknowledged."""
    label: str
    r: int
    g: int
    b: int
    p: float
    s: float

    @property
    def gpio(self) -> dict:
        """PWM duty (0-255) and average volts on GPIO 25/26/27 (common-cathode LED)."""
        return {pin: {"colour": c, "duty": v, "volts": round(3.3 * v / 255, 2),
                      "level": "HIGH" if v == 255 else ("LOW" if v == 0 else "PWM")}
                for pin, c, v in ((PIN_R, "R", self.r), (PIN_G, "G", self.g), (PIN_B, "B", self.b))}

    @property
    def oled(self) -> list:
        return oled_layout(self.label, self.p, self.s)

    @property
    def verdict(self) -> str:
        return VERDICT[self.label]

    @property
    def symbol(self) -> str:
        return SYMBOL[self.label]

    @property
    def bar(self) -> int:
        """Lit segments of the 10-segment LED bar: the malignancy probability p in tenths."""
        return min(BAR_SEGMENTS, max(0, int(round(self.p * BAR_SEGMENTS))))

    @property
    def buzzer(self) -> dict:
        beeps, ms = BUZZER[self.label]
        return {"pin": PIN_BUZZER, "beeps": beeps, "ms": ms,
                "pattern": " ".join(["BEEP" if ms >= 300 else "beep"] * beeps)}


def format_line(label, p, s) -> str:
    """Build the request line. Non-numbers are passed through so the device can reject them."""
    def f(v):
        return f"{v:.3f}" if isinstance(v, (int, float)) and not isinstance(v, bool) else str(v)
    return f"{label},{f(p)},{f(s)}\n"


def oled_layout(label: str, p: float, s: float) -> list:
    """Exact OLED content as (x, y, text_size, text). Size 1 = 6x8 px chars, size 2 = 12x16 px.
    The ESP32 sketch in Phase 10 must draw the same layout."""
    return [
        (0, 0, 1, "OVARIAN RISK DEMO"),
        (0, 12, 2, VERDICT[label]),
        (0, 32, 1, f"p={p:.3f} s={s:.3f}"),
        (0, 44, 1, OLED_STATUS[label]),
        (0, 56, 1, "Not a diagnosis"),
    ]


def parse_request(line: str):
    """Validate a request line the way the firmware does. Return (label, p, s) or raise ValueError."""
    if not line.endswith("\n"):
        raise ValueError("no newline")
    body = line[:-1].rstrip("\r")
    if len(body) == 0 or len(body) > MAX_LINE:
        raise ValueError("bad length")
    parts = body.split(",")
    if len(parts) != 3:
        raise ValueError("need 3 fields")
    label, ps, ss = (x.strip() for x in parts)
    if label not in LABELS:
        raise ValueError("bad label")
    try:
        p, s = float(ps), float(ss)
    except ValueError:
        raise ValueError("bad number") from None
    if not (math.isfinite(p) and math.isfinite(s)):
        raise ValueError("bad number")
    if not 0.0 <= p <= 1.0:
        raise ValueError("p out of range")
    if not 0.0 <= s <= 0.5:
        raise ValueError("s out of range")
    return label, p, s


def parse_reply(line: str):
    """Parse 'STATE,label,r,g,b' -> (label, r, g, b); 'ERR,reason' -> raises DeviceError."""
    body = line.strip()
    parts = body.split(",")
    if parts[0] == "ERR":
        raise DeviceError(f"device rejected the line: {','.join(parts[1:]) or 'no reason'}")
    if parts[0] != "STATE" or len(parts) != 5 or parts[1] not in LABELS:
        raise DeviceError(f"unexpected reply: {body!r}")
    try:
        r, g, b = (int(x) for x in parts[2:])
    except ValueError:
        raise DeviceError(f"unexpected reply: {body!r}") from None
    if not all(0 <= v <= 255 for v in (r, g, b)):
        raise DeviceError(f"unexpected reply: {body!r}")
    return parts[1], r, g, b


@dataclass
class LogEntry:
    time: str
    direction: str      # "TX" app -> device, "RX" device -> app, "--" note
    text: str


class Device(ABC):
    """The only interface the app uses."""

    def __init__(self):
        self.log: list[LogEntry] = []
        self._state: DeviceState | None = None

    def _log(self, direction, text):
        self.log.append(LogEntry(datetime.now().strftime("%H:%M:%S"), direction,
                                 text.rstrip("\n")))

    @property
    @abstractmethod
    def connected(self) -> bool: ...

    @abstractmethod
    def connect(self) -> None: ...

    @abstractmethod
    def disconnect(self) -> None: ...

    @abstractmethod
    def _transfer(self, line: str) -> str:
        """Write one line, return the reply line (or raise DeviceError)."""

    def send_raw(self, line: str) -> str:
        if not self.connected:
            raise DeviceNotConnectedError("device is not connected")
        self._log("TX", line)
        reply = self._transfer(line)
        self._log("RX", reply)
        label, r, g, b = parse_reply(reply)          # raises DeviceError on ERR / bad reply
        # p and s are those of the line the device just accepted.
        _, p, s = parse_request(line)
        self._state = DeviceState(label, r, g, b, p, s)
        return reply

    def send(self, label, p, s) -> str:
        """Send one result; returns the device's reply. Raises DeviceError on ERR/bad reply."""
        return self.send_raw(format_line(label, p, s))

    def read_state(self) -> DeviceState | None:
        """Last state the device reported via STATE, or None if none / disconnected."""
        return self._state if self.connected else None


class VirtualDevice(Device):
    """Software stand-in for the ESP32 firmware. Same line protocol, no hardware."""

    name = "Virtual device"

    def __init__(self):
        super().__init__()
        self._connected = False
        # firmware-side state (what the 'board' is showing)
        self.fw_label = None
        self.fw_rgb = (0, 0, 0)

    @property
    def connected(self):
        return self._connected

    def connect(self):
        if not self._connected:
            self._connected = True
            self._log("--", "connected (virtual, 115200 baud)")

    def disconnect(self):
        if self._connected:
            self._connected = False
            self._state = None
            self.fw_label, self.fw_rgb = None, (0, 0, 0)
            self._log("--", "disconnected")

    def _transfer(self, line: str) -> str:
        try:
            label, p, s = parse_request(line)
        except ValueError as e:
            return f"ERR,{e}\n"
        self.fw_label, self.fw_rgb = label, LED_RGB[label]
        r, g, b = self.fw_rgb
        return f"STATE,{label},{r},{g},{b}\n"
