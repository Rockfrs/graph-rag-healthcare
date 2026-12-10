"""Environment check script — verifies Python and key dependencies.

Usage: python scripts/check_env.py
"""
import subprocess
import sys
import shutil


def check_python():
    """Check Python version and location."""
    print(f"Python: {sys.version}")
    print(f"  Executable: {sys.executable}")


def check_package(name):
    """Check if a package is installed and print its version/location."""
    result = subprocess.run(
        [sys.executable, "-c", f"import {name}; print({name}.__version__, {name}.__file__)"],
        capture_output=True, text=True,
    )
    status = "OK" if result.returncode == 0 else "MISSING"
    print(f"  {name}: {status}")
    if result.returncode == 0:
        print(f"    {result.stdout.strip()}")
    else:
        print(f"    {result.stderr.strip()}")


def check_tesseract():
    """Check if Tesseract OCR is available."""
    tesseract_path = shutil.which("tesseract")
    if tesseract_path:
        print(f"  Tesseract: FOUND at {tesseract_path}")
    else:
        print("  Tesseract: NOT FOUND (image OCR will fall back to metadata)")


def main():
    print("=" * 50)
    print("Graph RAG Healthcare - Environment Check")
    print("=" * 50)

    check_python()
    print("\nKey packages:")

    packages = [
        "numpy", "faiss", "sklearn", "networkx",
        "nltk", "streamlit", "fitz", "pdfplumber",
        "PIL", "pytest",
    ]
    for pkg in packages:
        check_package(pkg)

    print("\nOCR:")
    check_tesseract()

    print("\n" + "=" * 50)


if __name__ == "__main__":
    main()
