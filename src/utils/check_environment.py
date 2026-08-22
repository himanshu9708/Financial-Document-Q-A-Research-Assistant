"""
check_environment.py

Phase 1 sanity check. Run this after creating and activating the
`enterprise-rag` Conda environment and installing requirements.txt.

It does NOT import any heavy libraries (langchain, chromadb, etc.) on
purpose — those are only required starting Phase 3+. This script just
confirms:

  1. You're running the Python version this project expects.
  2. You're inside a Conda environment (ideally named enterprise-rag).
  3. Your .env file exists and (eventually) has a GROQ_API_KEY.
  4. The expected project folders exist.

Usage:
    python src/utils/check_environment.py
"""

import os
import sys
from pathlib import Path


def check_python_version() -> bool:
    """
    Confirms the running Python is 3.11.x, since the project spec
    requires Python 3.11 inside the `enterprise-rag` Conda env.

    Returns:
        bool: True if Python 3.11.x, False otherwise.
    """
    major, minor = sys.version_info[0], sys.version_info[1]
    ok = (major == 3 and minor == 11)
    status = "OK" if ok else "MISMATCH"
    print(f"[{status}] Python version: {sys.version.split()[0]} (expected 3.11.x)")
    return ok


def check_conda_env() -> bool:
    """
    Confirms a Conda environment named `enterprise-rag` is active by
    reading the CONDA_DEFAULT_ENV environment variable.

    Returns:
        bool: True if the active env is named enterprise-rag.
    """
    env_name = os.environ.get("CONDA_DEFAULT_ENV")
    ok = env_name == "enterprise-rag"
    status = "OK" if ok else "MISMATCH"
    print(f"[{status}] Active Conda env: {env_name!r} (expected 'enterprise-rag')")
    return ok


def check_env_file(project_root: Path) -> bool:
    """
    Confirms a .env file exists (does not print or validate its
    contents — never print API keys).

    Args:
        project_root: Path to the project's root directory.

    Returns:
        bool: True if .env exists.
    """
    env_path = project_root / ".env"
    ok = env_path.exists()
    status = "OK" if ok else "MISSING"
    print(f"[{status}] .env file present at {env_path}")
    if not ok:
        print("         -> Run: cp .env.example .env   then add your GROQ_API_KEY")
    return ok


def check_project_structure(project_root: Path) -> bool:
    """
    Confirms the expected top-level folders exist.

    Args:
        project_root: Path to the project's root directory.

    Returns:
        bool: True if every expected folder is present.
    """
    expected_dirs = [
        "data/raw", "data/processed", "data/evaluation",
        "notebooks", "src", "app", "tests",
    ]
    all_ok = True
    for rel_dir in expected_dirs:
        exists = (project_root / rel_dir).is_dir()
        all_ok = all_ok and exists
        status = "OK" if exists else "MISSING"
        print(f"[{status}] {rel_dir}/")
    return all_ok


def main() -> None:
    project_root = Path(__file__).resolve().parents[2]
    print(f"Checking project at: {project_root}\n")

    results = [
        check_python_version(),
        check_conda_env(),
        check_env_file(project_root),
        check_project_structure(project_root),
    ]

    print()
    if all(results):
        print("All Phase 1 environment checks passed.")
    else:
        print("Some checks failed — see [MISMATCH]/[MISSING] lines above.")
        sys.exit(1)


if __name__ == "__main__":
    main()
