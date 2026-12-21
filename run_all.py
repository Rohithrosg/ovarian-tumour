"""Reproduce every table and figure from data/raw. Research prototype. Not a medical diagnosis."""
import subprocess
import sys
import time

STEPS = [
    ("Phase 1: data", ["-m", "src.data"]),
    ("Phase 2-3: CV and hold-out", ["-m", "src.evaluate", "--part", "all"]),
    ("Phase 4: SHAP", ["-m", "src.explain"]),
    ("Phase 5: uncertainty", ["-m", "src.uncertainty"]),
    ("Phase 6: audit and noise", ["-m", "src.audit"]),
    ("Main DNN (project model, extension)", ["-m", "src.main_model"]),
    ("Fig. 1 pipeline", ["-m", "src.figures"]),
]


def main():
    t0 = time.time()
    for title, args in STEPS:
        print(f"\n===== {title} =====", flush=True)
        r = subprocess.run([sys.executable, *args])
        if r.returncode != 0:
            sys.exit(f"FAILED: {title}")
    print(f"\nAll steps finished in {time.time() - t0:.0f} s")
    print("Research prototype. Not a medical diagnosis.")


if __name__ == "__main__":
    main()
