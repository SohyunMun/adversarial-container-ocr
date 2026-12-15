"""프로젝트 가상환경의 커널로 모든 분석 Notebook을 처음부터 실행합니다."""

import json
import os
import sys
import tempfile
from pathlib import Path

import nbformat
from nbclient import NotebookClient


def main():
    root = Path(__file__).resolve().parents[1]
    notebook_dir = root / "notebooks"
    notebooks = sorted(path for path in notebook_dir.glob("*.ipynb")
                       if path.name != "ocr_analysis.ipynb")
    if len(notebooks) != 4:
        raise SystemExit(f"Expected four analysis notebooks, found {len(notebooks)}.")
    with tempfile.TemporaryDirectory(prefix="container-ocr-kernel-") as temporary:
        temporary_path = Path(temporary)
        kernel_dir = Path(temporary) / "kernels" / "python3"
        kernel_dir.mkdir(parents=True)
        runtime_dir = temporary_path / "runtime"
        runtime_dir.mkdir()
        (kernel_dir / "kernel.json").write_text(json.dumps({
            "argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
            "display_name": "Python 3 (Container OCR)",
            "language": "python",
        }), encoding="utf-8")
        previous = os.environ.get("JUPYTER_PATH")
        os.environ["JUPYTER_PATH"] = temporary + (os.pathsep + previous if previous else "")
        os.environ["IPYTHONDIR"] = str(temporary_path / "ipython")
        os.environ["JUPYTER_RUNTIME_DIR"] = str(runtime_dir)
        os.environ["MPLCONFIGDIR"] = str(temporary_path / "matplotlib")
        for path in notebooks:
            notebook = nbformat.read(path, as_version=4)
            NotebookClient(notebook, timeout=180, kernel_name="python3",
                           resources={"metadata": {"path": str(root)}}).execute()
            nbformat.write(notebook, path)
            print(f"Executed {path.relative_to(root)}")


if __name__ == "__main__":
    main()
