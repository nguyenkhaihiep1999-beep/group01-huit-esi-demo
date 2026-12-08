"""Execute and save both notebooks with a workspace-local kernel specification."""

import argparse
import json
import os
from pathlib import Path
import sys

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]


ALL_NOTEBOOKS = [
    "01_preprocessing.ipynb",
    "02_model_comparison.ipynb",
    "03_ordinal_cascade_and_training_curves.ipynb",
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--notebook", choices=ALL_NOTEBOOKS)
    args = parser.parse_args()
    kernel_root = ROOT / ".jupyter"
    specification = kernel_root / "kernels" / "fedmml"
    specification.mkdir(parents=True, exist_ok=True)
    (specification / "kernel.json").write_text(json.dumps({
        "argv": [sys.executable, "-X", "utf8", "-m", "ipykernel_launcher", "-f", "{connection_file}"],
        "display_name": "Python (FedMML project)", "language": "python",
        "env": {"MPLBACKEND": "Agg", "PYTHONIOENCODING": "utf-8"},
    }), encoding="utf-8")
    os.environ["JUPYTER_PATH"] = str(kernel_root) + os.pathsep + os.environ.get("JUPYTER_PATH", "")
    os.environ["MPLBACKEND"] = "Agg"
    names = [args.notebook] if args.notebook else ALL_NOTEBOOKS
    for name in names:
        path = ROOT / "notebooks" / name
        notebook = nbformat.read(path, as_version=4)
        def checkpoint(**kwargs):
            nbformat.write(notebook, path)
            print(f"{name}: completed cell {kwargs.get('cell_index', '?')}", flush=True)
        client = NotebookClient(notebook, timeout=2400, kernel_name="fedmml", allow_errors=False,
                                resources={"metadata": {"path": str(ROOT)}}, on_cell_executed=checkpoint)
        print(f"Executing {name} with {sys.executable}", flush=True)
        try:
            client.execute()
        finally:
            nbformat.write(notebook, path)
        code_cells = [c for c in notebook.cells if c.cell_type == "code"]
        assert all(c.execution_count is not None and c.outputs for c in code_cells)
        assert not any(o.output_type == "error" for c in code_cells for o in c.outputs)
        print(f"PASS: {name}, {len(code_cells)} executed cells with visible outputs", flush=True)


if __name__ == "__main__":
    main()
