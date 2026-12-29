# What goes into the standalone program. `build.py` starts PyInstaller with this file and the name of the program.
#
# The program unpacks all its files at every start, so each file that is not needed costs time.

import re
import sys

from PyInstaller.utils.hooks import collect_dynamic_libs, collect_submodules

UNUSED = ["tkinter", "_tkinter", "PyQt5", "PyQt6", "PySide2", "PySide6", "gi", "wx", "IPython", "pytest", "setuptools", "pip",
          "ssl", "_ssl", "_hashlib", "sqlite3", "_sqlite3", "curses", "readline",
          "PIL._avif", "PIL._webp",  # kinds of pictures that are neither read nor written here
          "tzdata"]  # 600 files with the rules of time zones, which come with every program that has dates  # fmt: skip
# Of matplotlib's data: pictures for buttons, examples, and fonts for PostScript, which this program does not write.
UNUSED_DATA = re.compile(r"matplotlib/mpl-data/(images|sample_data|plot_directive|fonts/afm)/|dateutil/zoneinfo/")

# Modules that are imported by name only: the parts of pdae_asymp when first used, and SciPy in functions made by SymPy.
hidden = [m for package in ("pdae_asymp", "scipy") for m in collect_submodules(package, filter=lambda m: ".tests" not in m)]
hidden += [f"matplotlib.backends.backend_{kind}" for kind in ("agg", "pdf", "svg")]

a = Analysis(["entry.py"], binaries=collect_dynamic_libs("pdae_asymp"), hiddenimports=hidden, excludes=UNUSED)
a.datas = [entry for entry in a.datas if not UNUSED_DATA.match(entry[0].replace("\\", "/"))]
print(f"files to unpack at every start: {len(a.binaries) + len(a.datas)}")
exe = EXE(PYZ(a.pure), a.scripts, a.binaries, a.datas, name=sys.argv[1], console=True, upx=False)
