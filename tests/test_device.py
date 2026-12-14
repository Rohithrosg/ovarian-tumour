import pytest

from src.device import (DeviceError, DeviceNotConnectedError, VirtualDevice, format_line,
                        parse_reply)


@pytest.fixture
def dev():
    d = VirtualDevice()
    d.connect()
    return d


@pytest.mark.parametrize("label,rgb,status,verdict", [
    ("LOW", (0, 255, 0), "Low risk", "NEGATIVE"),
    ("HIGH", (255, 0, 0), "High risk", "POSITIVE"),
    ("DEFER", (255, 120, 0), "Further evaluation", "RECHECK"),
])
def test_labels(dev, label, rgb, status, verdict):
    reply = dev.send(label, 0.123, 0.045)
    assert reply == f"STATE,{label},{rgb[0]},{rgb[1]},{rgb[2]}\n"
    st = dev.read_state()
    assert (st.label, st.r, st.g, st.b) == (label, *rgb)
    assert st.p == 0.123 and st.s == 0.045
    assert [t for *_, t in st.oled] == ["OVARIAN RISK DEMO", verdict, "p=0.123 s=0.045", status,
                                       "Not a diagnosis"]
    assert st.verdict == verdict and st.symbol == {"LOW": "-", "HIGH": "+", "DEFER": "?"}[label]
    assert {pin: v["duty"] for pin, v in st.gpio.items()} == {25: rgb[0], 26: rgb[1], 27: rgb[2]}
    assert [(e.direction, e.text) for e in dev.log[-2:]] == [
        ("TX", f"{label},0.123,0.045"), ("RX", f"STATE,{label},{rgb[0]},{rgb[1]},{rgb[2]}")]


def test_oled_fits_128x64(dev):
    for label in ("LOW", "HIGH", "DEFER"):
        dev.send(label, 1.0, 0.5)
        for x, y, size, text in dev.read_state().oled:
            assert x + len(text) * 6 * size <= 128, text
            assert y + 8 * size <= 64, text


@pytest.mark.parametrize("line,reason", [
    ("MAYBE,0.5,0.1\n", "bad label"),
    ("low,0.5,0.1\n", "bad label"),
    ("HIGH,abc,0.1\n", "bad number"),
    ("HIGH,nan,0.1\n", "bad number"),
    ("HIGH,1.5,0.1\n", "p out of range"),
    ("HIGH,-0.1,0.1\n", "p out of range"),
    ("HIGH,0.9,-0.01\n", "s out of range"),
    ("HIGH,0.9,0.6\n", "s out of range"),
    ("HIGH,0.9\n", "need 3 fields"),
    ("HIGH,0.9,0.1,7\n", "need 3 fields"),
    ("HIGH,0.9,0.1", "no newline"),
    ("\n", "bad length"),
    ("HIGH," + "9" * 80 + ",0.1\n", "bad length"),
])
def test_bad_input_rejected_and_state_kept(dev, line, reason):
    dev.send("LOW", 0.1, 0.01)
    before = dev.read_state()
    with pytest.raises(DeviceError, match=reason):
        dev.send_raw(line)
    assert dev.read_state() == before            # device keeps previous state
    assert dev.log[-1].direction == "RX" and dev.log[-1].text == f"ERR,{reason}"


def test_bad_values_via_send(dev):
    with pytest.raises(DeviceError):
        dev.send("HIGH", float("inf"), 0.1)
    with pytest.raises(DeviceError):
        dev.send("HIGH", None, 0.1)
    assert dev.read_state() is None


def test_disconnected_send():
    d = VirtualDevice()
    with pytest.raises(DeviceNotConnectedError):
        d.send("HIGH", 0.9, 0.1)
    assert d.log == []
    assert d.read_state() is None


def test_disconnect_clears_state(dev):
    dev.send("HIGH", 0.9, 0.1)
    dev.disconnect()
    assert dev.read_state() is None
    with pytest.raises(DeviceNotConnectedError):
        dev.send("HIGH", 0.9, 0.1)


def test_format_and_reply_parsing():
    assert format_line("DEFER", 0.5, 0.25) == "DEFER,0.500,0.250\n"
    assert parse_reply("STATE,HIGH,255,0,0\r\n") == ("HIGH", 255, 0, 0)
    with pytest.raises(DeviceError):
        parse_reply("OK\n")
    with pytest.raises(DeviceError):
        parse_reply("STATE,HIGH,300,0,0\n")


@pytest.mark.parametrize("p,bar", [(0.0, 0), (0.04, 0), (0.05, 0), (0.33, 3), (0.998, 10), (1.0, 10)])
def test_led_bar_follows_p(dev, p, bar):
    dev.send("HIGH" if p >= 0.5 else "LOW", p, 0.01)
    assert dev.read_state().bar == bar


def test_buzzer_patterns(dev):
    out = {}
    for label in ("LOW", "HIGH", "DEFER"):
        dev.send(label, 0.5, 0.1)
        out[label] = dev.read_state().buzzer
    assert (out["LOW"]["beeps"], out["HIGH"]["beeps"], out["DEFER"]["beeps"]) == (1, 3, 2)
    assert out["HIGH"]["pattern"] == "BEEP BEEP BEEP" and out["HIGH"]["pin"] == 14
