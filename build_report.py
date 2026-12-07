"""Compile the Overleaf manuscript. Edit main.tex; do not generate it."""
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    for _ in range(2):
        subprocess.run(
            ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "main.tex"],
            cwd=ROOT,
            check=True,
        )
    print("Wrote", ROOT / "main.pdf")


if __name__ == "__main__":
    main()
