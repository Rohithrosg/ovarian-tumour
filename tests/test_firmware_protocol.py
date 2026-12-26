"""The ESP32 line parser (hardware/esp32_display/protocol.h) must accept and reject exactly the
same lines as parse_request() in src/device.py. The C++ file is compiled on this computer."""
import random
import shutil
import subprocess
from pathlib import Path

import pytest

from src.device import parse_request

ROOT = Path(__file__).resolve().parent.parent
pytestmark = pytest.mark.skipif(shutil.which("g++") is None, reason="g++ not installed")


@pytest.fixture(scope="module")
def binary(tmp_path_factory):
    out = tmp_path_factory.mktemp("fw") / "proto"
    subprocess.run(["g++", "-std=c++17", "-Wall", "-Werror", "-I", str(ROOT / "hardware/esp32_display"),
                    "-o", str(out), str(ROOT / "tests/firmware_proto_main.cpp")], check=True)
    return out


def run_cpp(binary, bodies):
    inp = "".join(b + "\n" for b in bodies)
    res = subprocess.run([str(binary)], input=inp, capture_output=True, text=True, check=True)
    return res.stdout.splitlines()


def python_answer(body):
    try:
        label, p, s = parse_request(body + "\n")
    except ValueError as e:
        return f"ERR,{e}"
    return label, p, s


def same(cpp, py):
    if isinstance(py, str):
        return cpp == py
    parts = cpp.split(",")
    return (parts[0] == "OK" and ["LOW", "HIGH", "DEFER"][int(parts[1])] == py[0]
            and abs(float(parts[2]) - py[1]) < 1e-5 and abs(float(parts[3]) - py[2]) < 1e-5)


FIXED = ["LOW,0.123,0.034", "HIGH,0.912,0.041", "DEFER,0.541,0.187", "HIGH,1,0.5", "LOW,0,0",
         "MAYBE,0.5,0.1", "low,0.5,0.1", "HIGH,abc,0.1", "HIGH,nan,0.1", "HIGH,inf,0.1",
         "HIGH,1.5,0.1", "HIGH,-0.1,0.1", "HIGH,0.9,-0.01", "HIGH,0.9,0.6", "HIGH,0.9", "HIGH,0.9,0.1,7",
         "", "HIGH," + "9" * 80 + ",0.1", " HIGH , 0.5 , 0.1 ", "HIGH,0.5,0.1\r", "HIGH,1e-1,0.1",
         "HIGH,,0.1", "HIGH,0.5,", ",,", "HIGH,0x1,0.1", "HIGH,0.5,0.5000001", "PING"]


def test_fixed_cases(binary):
    out = run_cpp(binary, FIXED)
    assert len(out) == len(FIXED)
    for body, cpp in zip(FIXED, out):
        py = python_answer(body)
        assert same(cpp, py), (body, cpp, py)


def test_random_lines_agree(binary):
    rnd = random.Random(42)
    alphabet = "LOWHIGDEFR,.0123456789 -+eE\tabnx"
    bodies = []
    for _ in range(3000):
        base = rnd.choice(["LOW,0.2,0.1", "HIGH,0.9,0.05", "DEFER,0.5,0.3"])
        chars = list(base)
        for _ in range(rnd.randint(0, 3)):
            i = rnd.randrange(len(chars) + 1)
            op = rnd.choice("ids")
            if op == "i":
                chars.insert(i, rnd.choice(alphabet))
            elif op == "d" and chars:
                chars.pop(min(i, len(chars) - 1))
            elif chars:
                chars[min(i, len(chars) - 1)] = rnd.choice(alphabet)
        bodies.append("".join(chars))
    for body, cpp in zip(bodies, run_cpp(binary, bodies)):
        py = python_answer(body)
        assert same(cpp, py), (body, cpp, py)
