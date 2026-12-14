"""Package a session demo from an explicit allowlist. Never copy secrets or databases."""

from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def build():
    output = HERE / "FinDesk-demo.zip"
    with ZipFile(output.with_suffix(".tmp"), "w", ZIP_DEFLATED) as archive:
        for name in ("demo.py", "requirements.txt", "README.md"):
            archive.write(HERE / name, name)
        archive.write(ROOT / ".streamlit/config.toml", ".streamlit/config.toml")
        archive.write(ROOT / "free_demo/findesk.css", "findesk.css")
        archive.write(ROOT / "free_demo/light.css", "light.css")
        archive.write(ROOT / "free_demo/viewport/index.html", "viewport/index.html")
        archive.write(ROOT / "LICENSE", "LICENSE")
        archive.write(ROOT / "free_demo/reader.py", "reader.py")
        archive.write(HERE / "pdf_names.py", "pdf_names.py")
        archive.writestr(".gitignore", ".env*\n.streamlit/secrets.toml\n__pycache__/\n")
    output.with_suffix(".tmp").replace(output)
    print(output)


if __name__ == "__main__":
    build()
