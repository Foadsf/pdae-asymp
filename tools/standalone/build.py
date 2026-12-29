"""Make the standalone program for the system on which this runs.

    python -m pip install ".[plot]" pyinstaller
    python tools/standalone/build.py dist

It writes `pdae-asymp-VERSION-SYSTEM-PROCESSOR` (one file, with Python and all libraries inside) and the licences of everything
in it. `.github/workflows/release.yml` does this on six systems; `check.py` tests the result.
"""

from __future__ import annotations

from importlib import metadata
import os
from pathlib import Path
import platform
import re
import sys
import sysconfig
import tempfile

from PyInstaller.__main__ import run
from PyInstaller.utils.hooks import collect_submodules

HERE = Path(__file__).resolve().parent
UNUSED = ("tkinter", "_tkinter", "PyQt5", "PyQt6", "PySide2", "PySide6", "gi", "wx", "IPython", "pytest", "setuptools", "pip",
          "ssl", "_ssl", "_hashlib", "sqlite3", "_sqlite3", "curses", "readline")  # fmt: skip
OLDEST_MACOS = 12


def name() -> str:
    system = {"Darwin": "macos", "Windows": "windows", "Linux": "linux"}[platform.system()]
    machine = {"amd64": "x86_64", "aarch64": "arm64"}.get(platform.machine().lower(), platform.machine().lower())
    return f"pdae-asymp-{metadata.version('pdae-asymp')}-{system}-{machine}"


def packages() -> list[str]:
    """What is inside: the package and everything that it needs here, and PyInstaller, whose start code is in the file."""
    found, open_ones = [], ["pyinstaller", "pdae-asymp"]
    while open_ones:
        package = re.sub(r"[-_.]+", "-", open_ones.pop()).lower()
        if package in found:
            continue
        found.append(package)
        if package == "pyinstaller":  # what it needs itself stays outside
            continue
        for line in metadata.requires(package) or []:
            name, _, condition = line.partition(";")
            if condition and not (package == "pdae-asymp" and re.search(r"extra\s*==\s*.plot", condition)):
                continue
            open_ones.append(re.match(r"[\w.-]+", name)[0])
    return sorted(found)


def licences() -> str:
    parts = ["This program contains the following software. Each part keeps its own licence.\n"]
    for package in packages():
        found = metadata.distribution(package)
        files = [f for f in found.files or [] if re.search(r"(licen[cs]e|copying|notice)", f.name, re.I) and f.suffix != ".py"]
        texts = [f.locate().read_text(encoding="utf-8", errors="replace") for f in files if f.locate().is_file()]
        if not texts:
            raise SystemExit(f"No licence text found for {package}.")
        parts += [f"{'=' * 100}\n{package} {found.version}\n{'=' * 100}\n", *texts]
    for place in (Path(sys.base_prefix) / "LICENSE.txt", Path(sysconfig.get_path("stdlib")) / "LICENSE.txt",
                  Path(sys.base_prefix) / "LICENSE_PYTHON.txt"):  # fmt: skip
        if place.is_file():
            parts += [f"{'=' * 100}\nPython {platform.python_version()}\n{'=' * 100}\n", place.read_text(encoding="utf-8")]
            break
    else:
        raise SystemExit("No licence text found for Python.")
    return "\n".join(parts)


def refuse_new_macos() -> None:
    """Wheels for a newer macOS would make the program fail on older ones without a word."""
    for package in packages():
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
        for module in collect_submodules(package, filter=lambda m: ".tests" not in m):
            options += ["--hidden-import", module]
    options += ["--collect-binaries", "pdae_asymp", "--hidden-import", "matplotlib.backends.backend_agg"]
    options += ["--hidden-import", "matplotlib.backends.backend_pdf", "--hidden-import", "matplotlib.backends.backend_svg"]
    for module in UNUSED:
        options += ["--exclude-module", module]
    with tempfile.TemporaryDirectory() as work:  # not in the checkout, whose folder pdae_asymp has no compiled kernel
        os.chdir(work)
        run([*options, "--workpath", work, "--specpath", work, str(HERE / "entry.py")])
        os.chdir(out)
    made = out / (name() + (".exe" if platform.system() == "Windows" else ""))
    (out / f"{name()}-licences.txt").write_text(licences(), encoding="utf-8")
    print(f"{made} {made.stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
