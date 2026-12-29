"""Make the standalone program for the system on which this runs.

    python -m pip install ".[plot]" pyinstaller
    python tools/standalone/build.py dist

It writes `pdae-asymp-VERSION-SYSTEM-PROCESSOR` (one file, with Python and all libraries inside) and the licences of everything
in it. `.github/workflows/release.yml` does this on six systems; `check.py` tests the result.
"""

from __future__ import annotations

from importlib import metadata
from pathlib import Path
import platform
import re
import subprocess
import sys
import sysconfig
import tempfile

HERE = Path(__file__).resolve().parent
PACKAGES = ("pdae-asymp", "numpy", "scipy", "sympy", "mpmath", "matplotlib", "contourpy", "cycler", "fonttools", "kiwisolver",
            "packaging", "pillow", "pyparsing", "python-dateutil", "six", "pyinstaller")  # fmt: skip
UNUSED = ("tkinter", "_tkinter", "PyQt5", "PyQt6", "PySide2", "PySide6", "gi", "wx", "IPython", "pytest", "setuptools", "pip")
OLDEST_MACOS = 12


def name() -> str:
    system = {"Darwin": "macos", "Windows": "windows", "Linux": "linux"}[platform.system()]
    machine = {"amd64": "x86_64", "aarch64": "arm64"}.get(platform.machine().lower(), platform.machine().lower())
    return f"pdae-asymp-{metadata.version('pdae-asymp')}-{system}-{machine}"


def licences() -> str:
    parts = ["This program contains the following software. Each part keeps its own licence.\n"]
    for package in PACKAGES:
        found = metadata.distribution(package)
        files = [f for f in found.files or [] if re.search(r"(licen[cs]e|copying|notice)", f.name, re.I) and f.suffix != ".py"]
        texts = [f.locate().read_text(encoding="utf-8", errors="replace") for f in files if f.locate().is_file()]
        if not texts:
            raise SystemExit(f"No licence text found for {package}.")
        parts += [f"{'=' * 100}\n{package} {found.version}\n{'=' * 100}\n", *texts]
    for place in (Path(sys.base_prefix) / "LICENSE.txt", Path(sysconfig.get_path("stdlib")) / "LICENSE.txt"):
        if place.is_file():
            parts += [f"{'=' * 100}\nPython {platform.python_version()}\n{'=' * 100}\n", place.read_text(encoding="utf-8")]
            break
    else:
        raise SystemExit("No licence text found for Python.")
    return "\n".join(parts)


def refuse_new_macos() -> None:
    """Wheels for a newer macOS would make the program fail on older ones without a word."""
    for package in PACKAGES:
        for system in re.findall(r"macosx_(\d+)_", metadata.distribution(package).read_text("WHEEL") or ""):
            if int(system) > OLDEST_MACOS:
                raise SystemExit(f"{package} needs macOS {system}, but the program is meant for {OLDEST_MACOS} and later.")


def main() -> None:
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "dist").resolve()
    if platform.system() == "Darwin":
        refuse_new_macos()
    options = ["--onefile", "--console", "--clean", "--noconfirm", "--name", name(), "--distpath", str(out)]
    # Modules that are imported by name only: the parts of pdae_asymp when first used, and SciPy in functions made by SymPy.
    for package in ("pdae_asymp", "scipy"):
        options += ["--collect-submodules", package]
    options += ["--collect-binaries", "pdae_asymp", "--hidden-import", "matplotlib.backends.backend_agg"]
    options += ["--hidden-import", "matplotlib.backends.backend_pdf", "--hidden-import", "matplotlib.backends.backend_svg"]
    for module in UNUSED:
        options += ["--exclude-module", module]
    with tempfile.TemporaryDirectory() as work:  # not in the checkout, whose folder pdae_asymp has no compiled kernel
        command = [sys.executable, "-m", "PyInstaller", *options, "--workpath", work, "--specpath", work, str(HERE / "entry.py")]
        subprocess.run(command, check=True, cwd=work)
    made = out / (name() + (".exe" if platform.system() == "Windows" else ""))
    (out / f"{name()}-licences.txt").write_text(licences(), encoding="utf-8")
    print(f"{made} {made.stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
