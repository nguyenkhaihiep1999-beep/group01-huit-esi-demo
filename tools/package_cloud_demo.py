"""Prepare only the verified demo bundle for a separate deployment repository."""

import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "deploy" / "group01-huit-esi-demo"

CLOUD_CONFIG = '''[server]
headless = true

[browser]
gatherUsageStats = false

[theme]
primaryColor = "#167ac6"
backgroundColor = "#f4f9fe"
secondaryBackgroundColor = "#e8f3fc"
textColor = "#234761"
font = "sans serif"
'''

WORKFLOW = '''name: Verify demo on Linux

on:
  push:
  pull_request:
  workflow_dispatch:

permissions:
  contents: read

jobs:
  smoke:
    runs-on: ubuntu-latest
    timeout-minutes: 15
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: '3.11'
          cache: pip
      - run: python -m pip install -r demo/requirements.txt
      - run: python -m pip check
      - run: python verify_bundle.py
      - run: python smoke_demo.py
'''

CLOUD_GUIDE = '''
## Deploy miễn phí trên Streamlit Community Cloud

Tại [Streamlit Community Cloud](https://share.streamlit.io/), chọn repo này,
branch `main`, entrypoint **`demo/app.py`**. Trong Advanced settings, chọn
**Python 3.11**. Không cần secrets hoặc API key. Bấm Deploy.

Dependencies được khóa trong `demo/requirements.txt`; `packages.txt` khai báo
thư viện Linux cho XGBoost. Workflow GitHub kiểm tra mô hình và giao diện trên Linux.
Streamlit Community Cloud có thể cho ứng dụng ngủ sau thời gian không hoạt động;
người mở trang có thể đánh thức ứng dụng.

Repo này chỉ chứa bản chạy demo, các mô hình, năm ca tổng hợp và tài liệu kết quả.
Bản nghiên cứu đầy đủ, CSV, notebook, `.venv` và tệp cấu hình tài khoản được giữ tại máy.

Kiểm tra bản tải về: `python verify_bundle.py`.
Chạy trên Linux: `python -m pip install -r demo/requirements.txt`, rồi
`python -m streamlit run demo/app.py`.
'''


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    latest = json.loads((ROOT / "dist" / "latest_demo.json").read_text(encoding="utf-8"))
    source = (ROOT / latest["directory"]).resolve()
    if not source.is_relative_to(ROOT / "dist"):
        raise ValueError("Bundle path is outside dist")
    manifest = json.loads((source / "package_manifest.json").read_text(encoding="utf-8"))
    models_dir = TARGET / "demo" / "artifacts" / "models"
    if models_dir.is_dir():
        for old_model in models_dir.glob("*.joblib"):
            old_model.unlink()
    for name, expected in manifest["files"].items():
        path = (source / name).resolve()
        if not path.is_relative_to(source) or digest(path) != expected:
            raise ValueError("Invalid source bundle: " + name)
        destination = TARGET / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, destination)
    (TARGET / ".streamlit" / "config.toml").write_text(CLOUD_CONFIG, encoding="utf-8", newline="\n")
    (TARGET / "README.md").write_text((source / "README.md").read_text(encoding="utf-8") + CLOUD_GUIDE,
                                      encoding="utf-8", newline="\n")
    (TARGET / "packages.txt").write_text("libgomp1\n", encoding="utf-8", newline="\n")
    (TARGET / ".gitignore").write_text(".venv/\n__pycache__/\n*.py[cod]\n.env\n.streamlit/secrets.toml\n", encoding="utf-8")
    # Keep exact packaged bytes: registry and bundle verification use SHA-256.
    (TARGET / ".gitattributes").write_text("* -text\n", encoding="utf-8", newline="\n")
    shutil.copyfile(ROOT / "tools" / "cloud_smoke.py", TARGET / "smoke_demo.py")
    workflow_path = TARGET / ".github" / "workflows" / "smoke.yml"
    workflow_path.parent.mkdir(parents=True, exist_ok=True)
    workflow_path.write_text(WORKFLOW, encoding="utf-8", newline="\n")
    names = [*manifest["files"], "packages.txt", ".gitignore", ".gitattributes", "smoke_demo.py", ".github/workflows/smoke.yml"]
    manifest["files"] = {name: digest(TARGET / name) for name in sorted(names)}
    manifest["source_release_id"] = manifest["release_id"]
    manifest["release_id"] = hashlib.sha256(json.dumps(manifest["files"], sort_keys=True).encode()).hexdigest()[:10]
    manifest["name"] = "GROUP01 HUIT cloud demo"
    (TARGET / "package_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"directory": str(TARGET), "release_id": manifest["release_id"], "files": len(names)}, indent=2))


if __name__ == "__main__":
    main()
