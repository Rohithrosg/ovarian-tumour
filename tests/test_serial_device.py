"""SerialDevice against a fake serial port that behaves like the firmware (no hardware needed)."""
import pytest

from src.device import (DeviceError, DeviceNotConnectedError, LED_RGB, SerialDevice, parse_request)


class FakeESP32:
    """Minimal pyserial look-alike. Answers like hardware/esp32_display/esp32_display.ino."""

    def __init__(self, boot_text=b"ets Jun  8 2016 rst:0x1 (POWERON_RESET)\n", silent=False):
        self.is_open = True
        self.rx = bytearray(boot_text)
        self.silent = silent
        self.sent = []
        self.rgb = (0, 0)

    def reset_input_buffer(self):
        self.rx.clear()

    def write(self, data):
        line = data.decode()
        self.sent.append(line)
        if self.silent:
            return
        try:
            label, _, _ = parse_request(line)
            r, g, _ = LED_RGB[label]
            self.rx += f"STATE,{label},{r},{g},0\n".encode()
        except ValueError as e:
            self.rx += f"ERR,{e}\n".encode()

    def flush(self):
        pass

    def readline(self):
        i = self.rx.find(b"\n")
        if i < 0:
            self.rx.clear()
            return b""
        line = bytes(self.rx[:i + 1])
        del self.rx[:i + 1]
        return line

    def close(self):
        self.is_open = False


def make(fake=None, **kw):
    fake = fake or FakeESP32()
    d = SerialDevice("COM3", boot_wait=0, timeout=0.2, serial_factory=lambda *a: fake, **kw)
    return d, fake


def test_connect_pings_and_sends():
    d, fake = make()
    d.connect()
    assert d.connected and fake.sent == ["PING\n"]
    d.send("HIGH", 0.912, 0.041)
    st = d.read_state()
    assert (st.label, st.r, st.g, st.b, st.p, st.s) == ("HIGH", 255, 0, 0, 0.912, 0.041)
    assert fake.sent[-1] == "HIGH,0.912,0.041\n"
    d.send("DEFER", 0.5, 0.2)
    assert (d.read_state().r, d.read_state().g) == (255, 120)


def test_bad_line_gives_error_and_keeps_state():
    d, _ = make()
    d.connect()
    d.send("LOW", 0.1, 0.01)
    with pytest.raises(DeviceError, match="bad label"):
        d.send_raw("MAYBE,0.5,0.1\n")
    assert d.read_state().label == "LOW"


def test_no_reply_is_an_error_and_port_closed():
    d, fake = make(FakeESP32(silent=True))
    with pytest.raises(DeviceError, match="did not answer"):
        d.connect()
    assert not d.connected and not fake.is_open


def test_cannot_open_port():
    def boom(*a):
        raise OSError("could not open port 'COM9': access denied")
    d = SerialDevice("COM9", boot_wait=0, serial_factory=boom)
    with pytest.raises(DeviceError, match="cannot open COM9"):
        d.connect()


def test_send_when_disconnected_and_disconnect_clears_state():
    d, _ = make()
    with pytest.raises(DeviceNotConnectedError):
        d.send("LOW", 0.1, 0.1)
    d.connect()
    d.send("LOW", 0.1, 0.1)
    d.disconnect()
    assert d.read_state() is None and not d.connected


def test_unplugged_cable_during_send():
    d, fake = make()
    d.connect()

    def broken(_):
        raise OSError("device disconnected")
    fake.write = broken
    with pytest.raises(DeviceError, match="serial write failed"):
        d.send("HIGH", 0.9, 0.1)
    assert not d.connected
