"""Start of the standalone program that `build.py` makes: one file that needs no Python and no other installation."""

import multiprocessing
import os
import platform
import sys


def about() -> None:
    """What is inside, for reports of errors and for the check that the kernel in machine code came along."""
    import matplotlib
    import numpy
    import scipy
    import sympy

    from pdae_asymp import __version__
    from pdae_asymp.modelica.kernel import compiled

    print(f"pdae-asymp {__version__}")
    print(f"system: {platform.system()} {platform.machine()}")
    print(f"kernel: {'compiled' if compiled() else 'python'}")
    parts = {"python": platform.python_version()} | {m.__name__: m.__version__ for m in (numpy, scipy, sympy, matplotlib)}
    print("\n".join(f"{name}: {version}" for name, version in parts.items()))


if __name__ == "__main__":
    multiprocessing.freeze_support()  # for --processes: the other processes are this program again
    # PyInstaller gives matplotlib a new folder in every run, so that it would list all fonts each time.
    os.environ.pop("MPLCONFIGDIR", None)
    if sys.argv[1:] == ["--build-info"]:
        about()
        raise SystemExit
    from pdae_asymp.cli import main

    raise SystemExit(main())
