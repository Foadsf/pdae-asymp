"""Test a standalone program. Needs Python for this script only; the program itself is run as a user would run it.

    python tools/standalone/check.py dist/pdae-asymp-0.2.0-linux-x86_64
    python tools/standalone/check.py PROGRAM --beside          # also compare every example with the installed package
    python tools/standalone/check.py PROGRAM --prefix "docker run --rm -v /here:/here -w /here debian:11"
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import shlex
import struct
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = ROOT / "examples"
failures: list[str] = []


def run(command: list[str], *arguments: str, code: int = 0) -> str:
    began = time.monotonic()
    done = subprocess.run([*command, *arguments], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=600)
    print(f"  {time.monotonic() - began:5.1f} s  {' '.join(arguments)[:110]}", flush=True)
    if done.returncode != code:
        text = done.stdout[-1500:] + done.stderr[-1500:]
        failures.append(f"{' '.join(arguments)}: exit status {done.returncode} instead of {code}\n{text}")
    return done.stdout


def expect(what: str, truth: bool, text: str = "") -> None:
    print(f"         {'ok' if truth else 'WRONG'}: {what}", flush=True)
    if not truth:
        failures.append(f"{what}\n{text[-1500:]}")


def numbers(text: str) -> list[float]:
    return [float(x) for x in re.findall(r"(?<![\w.])[-+]?\d+\.\d+(?:[eE][-+]?\d+)?", text)]


def protections(program: Path) -> set[str]:
    """What the start program for Linux tells the system in its header: `pie`, an address that differs from run to run, and
    `relro` and `now`, tables of addresses that nobody can change once it runs."""
    with program.open("rb") as f:
        head = f.read(64)
        if head[:5] != b"\x7fELF\x02":  # not Linux
            return set()
        kind, start, size, count = struct.unpack_from("<H14xQ14xHH", head, 16)
        found = {"pie"} if kind == 3 else set()
        for i in range(count):
            f.seek(start + i * size)
            part, _, offset, _, _, length = struct.unpack("<IIQQQQ", f.read(40))
            if part == 0x6474E552:
                found.add("relro")
            if part == 2:
                f.seek(offset)
                entries = struct.iter_unpack("<qQ", f.read(length // 16 * 16))
                if any(tag == 24 or tag == 30 and v & 8 or tag == 0x6FFFFFFB and v & 1 for tag, v in entries):
                    found.add("now")
    return found


def beside(command: list[str], work: Path) -> None:
    """Every example gives the same report as with the package that is installed for this Python."""
    installed = [sys.executable, "-m", "pdae_asymp"]
    for file in sorted([*EXAMPLES.glob("*.pmo"), *EXAMPLES.glob("*.mo")]):
        reports = []
        for start in (installed, command):  # not in the checkout, where Python would find the package without its kernel
            words = [*start, str(file), "--format", "json"]
            done = subprocess.run(words, capture_output=True, text=True, encoding="utf-8", timeout=600, cwd=work)
            reports.append((done.returncode, done.stdout, done.stderr))
        (code, a, _), (other, b, error) = reports
        one, two = numbers(a), numbers(b)
        same = code == other and len(one) == len(two)
        # Last digits may differ from run to run; numbers that are only rounding are not compared.
        size = max(map(abs, one), default=0.0)
        same = same and all(abs(x - y) <= 1e-6 * max(abs(x), abs(y)) + 1e-9 * max(size, 1) for x, y in zip(one, two))
        text = f"{a[:700]}\n--- standalone ({other})\n{b[:700]}{error[-700:]}"
        expect(f"{file.name} as installed (exit status {code})", same, text)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("program", type=Path)
    p.add_argument("--prefix", default="", help="words before the program, such as those that start a container")
    p.add_argument("--beside", action="store_true", help="compare the examples with the installed package")
    p.add_argument("--work", type=Path, default=ROOT / "build" / "check", help="folder for files that the program writes")
    args = p.parse_args()
    command = [*shlex.split(args.prefix), str(args.program.resolve())]
    args.work.mkdir(parents=True, exist_ok=True)

    if "-linux-" in args.program.name:
        found = protections(args.program)
        expect("the start program is protected", found == {"pie", "relro", "now"}, str(found))
    info = run(command, "--build-info")
    print(info)
    expect("the kernel is compiled", "kernel: compiled" in info, info)
    expect("the version is that of the file", re.search(r"-(\d+\.\d+\.\d+)-", args.program.name)[1] in run(command, "--version"))

    exact = "u=(1-exp(-x/eps))/(1-exp(-1/eps))"
    text = run(command, str(EXAMPLES / "boundary_layer.pmo"), "--eval", "x=0.05", "--compare", exact)
    expect("a boundary layer: u(0.05) = 0.632121", "0.63212" in text, text)

    picture = args.work / "disk.png"
    picture.unlink(missing_ok=True)
    run(command, str(EXAMPLES / "laplace_disk.pmo"), "--plot", str(picture))
    expect("a picture of a part from a STEP file", picture.is_file() and picture.read_bytes()[:4] == b"\x89PNG")

    model = args.work / "swing.mo"
    model.write_text("model Swing parameter Real w = 2; Real x(start=1, fixed=true); Real v(start=0, fixed=true);\n"
                     "equation der(x) = v; der(v) = -w^2*x; end Swing;\n")  # fmt: skip
    text = run(command, str(model), "--engine", "time", "--stop", "1", "--eval", "time=1")
    expect("the engine for time only: cos(2) = -0.416147", "-0.41614" in text, text)
    text = run(command, str(model), "--engine", "time", "--stop", "1", "--vary", "w=1,2,3", "--processes", "2", "--show", "x")
    expect("three cases in two processes", all(v in text for v in ("0.5403", "-0.4161", "-0.98999")), text)

    text = run(command, str(EXAMPLES / "drum.pmo"), "--format", "json")
    try:
        expect("a report in JSON", bool(json.loads(text)))
    except ValueError:
        expect("a report in JSON", False, text)
    broken = args.work / "broken.pmo"
    broken.write_text("model Broken field Real u(x); equation end;")
    run(command, str(broken), code=1)

    if args.beside:
        beside(command, args.work)
    print(f"\n{len(failures)} failures" if failures else "\nall right")
    print("\n\n".join(failures))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
