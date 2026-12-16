#!/usr/bin/env python3
import argparse
from pathlib import Path
import subprocess
import sys

from figure_output import MANUSCRIPT_FIGURES

SCRIPTS = Path(__file__).resolve().parent
FIGURES = SCRIPTS.parent / "figures"
STEPS = ("archetypal_analysis.py", "genus_composition.py", "quantile_regression.py")


def main():
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    for script in STEPS:
        print(f"\n== {script}", flush=True)
        subprocess.run([sys.executable, str(SCRIPTS / script)], check=True)

    print(f"\nFigures in {FIGURES}")
    missing = []
    for name, item in MANUSCRIPT_FIGURES.items():
        path = FIGURES / f"{name}.pdf"
        if not path.is_file():
            missing.append(path.name)
        size = f"{path.stat().st_size / 1024:8.0f} kB" if path.is_file() else "   MISSING"
        print(f"  {item:<21}{path.name:<36}{size}")
    if missing:
        raise SystemExit(f"Not written: {', '.join(missing)}")


if __name__ == "__main__":
    main()
