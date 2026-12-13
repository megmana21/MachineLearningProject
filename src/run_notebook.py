"""Execute a Jupyter notebook cleanly in-place with local cache dirs."""
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CACHE_ROOT = PROJECT_ROOT / ".uv-cache"
for sub in ("jupyter_config", "jupyter_data", "jupyter_runtime", "ipython", "matplotlib"):
    (CACHE_ROOT / sub).mkdir(parents=True, exist_ok=True)

os.environ["JUPYTER_CONFIG_DIR"] = str(CACHE_ROOT / "jupyter_config")
os.environ["JUPYTER_DATA_DIR"] = str(CACHE_ROOT / "jupyter_data")
os.environ["JUPYTER_RUNTIME_DIR"] = str(CACHE_ROOT / "jupyter_runtime")
os.environ["IPYTHONDIR"] = str(CACHE_ROOT / "ipython")
os.environ["MPLCONFIGDIR"] = str(CACHE_ROOT / "matplotlib")

import nbformat
from nbclient import NotebookClient


def main():
    if len(sys.argv) < 2:
        print("Usage: python src/run_notebook.py <notebook.ipynb>")
        sys.exit(1)
    nb_path = Path(sys.argv[1]).resolve()
    with open(nb_path, "r", encoding="utf-8") as f:
        nb = nbformat.read(f, as_version=4)

    client = NotebookClient(
        nb,
        timeout=600,
        kernel_name="python3",
        resources={"metadata": {"path": str(nb_path.parent)}},
    )
    client.execute()

    with open(nb_path, "w", encoding="utf-8") as f:
        nbformat.write(nb, f)
    print(f"Executed and saved: {nb_path}")


if __name__ == "__main__":
    main()
