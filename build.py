"""Build the notebook: convert the jupytext source, execute it, and write the charts.

Usage: uv run python build.py
"""

from pathlib import Path

import jupytext
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "notebooks" / "customer_maturity.py"
TARGET = ROOT / "notebooks" / "customer_maturity.ipynb"


def main():
    nb = jupytext.read(SOURCE)
    client = NotebookClient(nb, timeout=900, kernel_name="python3",
                            resources={"metadata": {"path": str(SOURCE.parent)}})
    client.execute()
    jupytext.write(nb, TARGET)
    print(f"Wrote {TARGET.relative_to(ROOT)} and charts/")


if __name__ == "__main__":
    main()
