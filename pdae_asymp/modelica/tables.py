"""Tables of the Modelica Standard Library as piecewise polynomials.

The library calls C functions for them. Here a table becomes a list of cubic polynomials between its points. A model that
runs through a table therefore meets polynomials only, and the moments at which it enters another interval are events.
"""

from __future__ import annotations

from bisect import bisect_right
import math
from pathlib import Path
import re
from typing import Any

import numpy as np

from . import graph as g
from .evaluate import ExternalValue
from .external import provides
from .graph import ModelError, Node

LINEAR, AKIMA, CONSTANT, FRITSCH_BUTLAND, STEFFEN, MAKIMA = range(1, 7)
HOLD, LAST_TWO, PERIODIC, NONE = range(1, 5)


def slopes(x: np.ndarray, y: np.ndarray, kind: int) -> np.ndarray:
    """Slopes at the points of a smooth curve: Akima (1970), Fritsch and Butland (1984), Steffen (1990), or Ionita (2019)."""
    h, d = np.diff(x), np.diff(y) / np.diff(x)
    if kind in (AKIMA, MAKIMA):
        e = np.concatenate([[3 * d[0] - 2 * d[1], 2 * d[0] - d[1]], d, [2 * d[-1] - d[-2], 3 * d[-1] - 2 * d[-2]]])
        weight = np.abs(np.diff(e))
        if kind == MAKIMA:
            weight = weight + 0.5 * np.abs(e[1:] + e[:-1])
        left, right = weight[2:], weight[:-2]  # what the slope on the left, and the one on the right, count
        total = left + right
        average = 0.5 * (e[1:-2] + e[2:-1]) if kind == AKIMA else np.zeros(len(x))
        with np.errstate(all="ignore"):
            return np.where(total > 0, (left * e[1:-2] + right * e[2:-1]) / total, average)
    out = np.zeros(len(x))
    out[0], out[-1] = d[0], d[-1]
    for i in range(1, len(x) - 1):
        a, b, p, q = d[i - 1], d[i], h[i - 1], h[i]
        if a * b <= 0:
            continue
        if kind == FRITSCH_BUTLAND:
            out[i] = 3 * (p + q) / ((p + 2 * q) / a + (q + 2 * p) / b)
        else:
            mean = (a * q + b * p) / (p + q)
            out[i] = mean if 0.5 * abs(mean) <= min(abs(a), abs(b)) else math.copysign(2 * min(abs(a), abs(b)), a)
    return out


def cubic(x: np.ndarray, y: np.ndarray, kind: int) -> np.ndarray:
    """Coefficients of 1, u, u^2 and u^3 for each interval, with u counted from its left end."""
    h = np.diff(x)
    out = np.zeros((len(h), 4))
    out[:, 0] = y[:-1]
    if kind == CONSTANT:
        return out
    with np.errstate(all="ignore"):
        d = np.diff(y) / h
    if kind == LINEAR or len(x) < 3:
        out[:, 1] = d
        return out
    s = slopes(x, y, kind)
    out[:, 1] = s[:-1]
    out[:, 2] = (3 * d - 2 * s[:-1] - s[1:]) / h
    out[:, 3] = (s[:-1] + s[1:] - 2 * d) / h**2
    return out


class Curve:
    """A function of one variable: a polynomial in each interval."""

    __slots__ = ("breaks", "coeffs", "extrapolation", "start", "shift", "name", "period", "smooth")

    def __init__(
        self, x: np.ndarray, y: np.ndarray, kind: int, extrapolation: int, start: float = -math.inf, shift: float = 0.0
    ) -> None:
        self.extrapolation, self.start, self.shift, self.name = extrapolation, start, shift, "table"
        self.smooth = kind
        if len(x) > 1 and np.any(np.diff(x) < 0):
            raise ModelError("The first column of a table must not decrease.")
        jumps = np.flatnonzero(np.diff(x) == 0) + 1
        parts = np.split(np.arange(len(x)), jumps)  # between two equal points the curve jumps
        breaks, coeffs = [], []
        if len(parts) > 1 and len(parts[0]) == 1:  # the first point has a value of its own, which holds before it
            breaks.append(x[:1])
            coeffs.append(np.array([[y[0], 0.0, 0.0, 0.0]]))
        for p in parts:
            if len(p) > 1:
                breaks.append(x[p[:-1]])
                coeffs.append(cubic(x[p], y[p], kind))
        if not breaks:
            self.breaks, self.coeffs, self.period = np.array([x[0]]), np.array([[y[-1], 0.0, 0.0, 0.0]]), 0.0
            return
        self.breaks = np.append(np.concatenate(breaks), x[-1])
        self.coeffs = np.vstack(coeffs)
        if kind == CONSTANT or len(parts[-1]) == 1:  # the last point has a value of its own
            self.coeffs = np.vstack([self.coeffs, [y[-1], 0.0, 0.0, 0.0]])
            self.breaks = np.append(self.breaks, self.breaks[-1])
        self.period = float(x[-1] - x[0])

    def piece(self, u: float) -> tuple[int, float]:
        """Number of the interval and what is subtracted from the argument there; -1 lies on the left, `n` on the right."""
        if u < self.start:
            return -2, 0.0
        u -= self.shift
        first, last = self.breaks[0], self.breaks[-1]
        if self.extrapolation == PERIODIC and self.period:
            turns = math.floor((u - first) / self.period)
            u -= turns * self.period
            k = min(bisect_right(self.breaks, u) - 1, len(self.coeffs) - 1)
            return k + turns * len(self.coeffs), float(self.breaks[k] + turns * self.period + self.shift)
        if u < first:
            return -1, float(first + self.shift)
        if u >= last:
            return len(self.coeffs), float(last + self.shift)
        k = bisect_right(self.breaks, u) - 1
        return k, float(self.breaks[k] + self.shift)

    def polynomial(self, k: int) -> np.ndarray:
        """Coefficients in the interval `k`, for the argument minus its origin."""
        n = len(self.coeffs)
        if k == -2:
            return np.zeros(4)
        if self.extrapolation == PERIODIC and self.period:
            return self.coeffs[k % n]
        if 0 <= k < n:
            return self.coeffs[k]
        if self.extrapolation == NONE:
            return np.array([math.nan, 0.0, 0.0, 0.0])
        if k < 0:
            c = self.coeffs[0]
            slope = c[1]
            value = c[0]
        else:
            c = self.coeffs[-1]
            h = float(self.breaks[-1] - self.breaks[n - 1]) if len(self.breaks) > n else 0.0
            value = float(np.polynomial.polynomial.polyval(h, c))
            slope = c[1] + 2 * c[2] * h + 3 * c[3] * h * h
        if self.extrapolation == HOLD or self.smooth == CONSTANT:
            slope = 0.0
        return np.array([value, slope, 0.0, 0.0])

    def borders(self, k: int) -> tuple[float, float]:
        """Between which arguments the interval `k` lies."""
        n = len(self.coeffs)
        if k == -2:
            return -math.inf, self.start
        if self.extrapolation == PERIODIC and self.period:
            turn, i = divmod(k, n)
            base = turn * self.period + self.shift
            return max(float(self.breaks[i]) + base, self.start), float(
                self.breaks[i + 1] if i + 1 < len(self.breaks) else self.breaks[-1]
            ) + base
        lo = -math.inf if k < 0 else float(self.breaks[min(k, len(self.breaks) - 1)]) + self.shift
        hi = math.inf if k >= n else float(self.breaks[k + 1] if k >= 0 else self.breaks[0]) + self.shift
        return max(lo, self.start), hi

    def __call__(self, u: float) -> float:
        k, origin = self.piece(u)
        return float(np.polynomial.polynomial.polyval(u - origin, self.polynomial(k)))

    def slope(self, u: float) -> float:
        k, origin = self.piece(u)
        c = self.polynomial(k)
        v = u - origin
        return float(c[1] + v * (2 * c[2] + 3 * c[3] * v))


class Table1D(ExternalValue):
    """CombiTable1D and CombiTimeTable: one curve for each column."""

    def __init__(self, data: np.ndarray, columns: np.ndarray, kind: int, extrapolation: int, start=-math.inf, shift=0.0) -> None:
        if data.ndim != 2 or not data.size:
            raise ModelError("A table needs at least one row.")
        self.data = data = data.astype(float)
        if columns.size and (columns.min() < 1 or columns.max() > data.shape[1]):
            raise ModelError(f"The table has {data.shape[1]} column(s), but column {int(columns.max())} is used.")
        self.curves = [Curve(data[:, 0], data[:, c - 1], kind, extrapolation, start, shift) for c in columns.tolist()]
        self.low, self.high = float(data[0, 0]), float(data[-1, 0])
        self.start, self.shift, self.extrapolation, self.kind = start, shift, extrapolation, kind
        self.events = 1
        # the values of columns that are constant, unless something else is said before the start or outside of the table
        free = start == -math.inf and extrapolation != 4
        self.level = [float(y[0]) if free and np.all(y == y[0]) else None for y in (data[:, c - 1] for c in columns.tolist())]

    def value(self, column: int, u: Any) -> Any:
        c = self.curves[column - 1]
        if self.level[column - 1] is not None:  # no intervals, and so no events at their borders
            return self.level[column - 1]
        return g.node("table", (g.to_real(u),), "R", c) if isinstance(u, Node) else c(float(u))

    def next_event(self, t: float) -> float:
        """The next moment at which the time runs into another interval (or the table starts)."""
        if t < self.start:
            return self.start
        c = self.curves[0] if self.curves else None
        if c is None:
            return 1e60
        _, high = c.borders(c.piece(t)[0])
        while high <= t + 1e-14 * max(1.0, abs(t)) and math.isfinite(high):
            _, high = c.borders(c.piece(high + 1e-12 * max(1.0, abs(high)))[0])
        return high if math.isfinite(high) else 1e60


class Table2D(ExternalValue):
    """CombiTable2D: linear between the points of a grid, or smooth in both directions."""

    name = "table"

    def __init__(self, data: np.ndarray, kind: int, extrapolation: int) -> None:
        if data.ndim != 2 or min(data.shape) < 2:
            raise ModelError("A table in two dimensions needs at least 2 rows and 2 columns.")
        data = data.astype(float)
        self.x, self.y, self.z = data[1:, 0], data[0, 1:], data[1:, 1:]
        if np.any(np.diff(self.x) <= 0) or np.any(np.diff(self.y) <= 0):
            raise ModelError("The first row and the first column of a table must increase.")
        self.extrapolation, self.kind = extrapolation, kind
        self.cells: dict[tuple[int, int], np.ndarray] = {}
        self._slopes: Any = None

    def _axis(self, grid: np.ndarray, u: float) -> int:
        if len(grid) == 1:
            return 0
        return min(max(bisect_right(grid, u) - 1, 0), len(grid) - 2)

    def piece(self, u: float, v: float) -> tuple[int, int]:
        """The cell; one before the first and one after the last count as well."""

        def place(grid: np.ndarray, w: float) -> int:
            return -1 if w < grid[0] else len(grid) - 1 if w >= grid[-1] else bisect_right(grid, w) - 1

        return place(self.x, u), place(self.y, v)

    def polynomial(self, i: int, j: int) -> tuple[float, float, np.ndarray]:
        """Origin and coefficients c[p, q] of u^p v^q in a cell."""
        if (i, j) not in self.cells:
            self.cells[i, j] = self._cell(i, j)
        a, b = self._inner(self.x, i), self._inner(self.y, j)
        return float(self.x[a]), float(self.y[b]), self.cells[i, j]

    @staticmethod
    def _inner(grid: np.ndarray, i: int) -> int:
        return min(max(i, 0), max(len(grid) - 2, 0))

    def _cell(self, i: int, j: int) -> np.ndarray:
        a, b = self._inner(self.x, i), self._inner(self.y, j)
        if self.extrapolation == NONE and (i != a or j != b) and not (i == len(self.x) - 1 or j == len(self.y) - 1):
            return np.full((1, 1), math.nan)
        if self.kind == AKIMA and len(self.x) > 2 and len(self.y) > 2:
            c = self._smooth_cell(a, b)
        else:
            z, h = self.z, 1.0
            hx = float(self.x[a + 1] - self.x[a]) if len(self.x) > 1 else 1.0
            h = float(self.y[b + 1] - self.y[b]) if len(self.y) > 1 else 1.0
            z00, z10 = z[a, b], z[min(a + 1, len(z) - 1), b]
            z01, z11 = z[a, min(b + 1, z.shape[1] - 1)], z[min(a + 1, len(z) - 1), min(b + 1, z.shape[1] - 1)]
            if self.kind == CONSTANT:
                return np.array([[z[max(min(i, len(z) - 1), 0), max(min(j, z.shape[1] - 1), 0)]]])
            c = np.array([[z00, (z01 - z00) / h], [(z10 - z00) / hx, (z11 - z10 - z01 + z00) / (hx * h)]])
        out = i != a, j != b
        if out[0]:
            c = _outside(c, float(self.x[-1] - self.x[a]) if i > a else 0.0, self.extrapolation == HOLD)
        if out[1]:
            c = _outside(c.T, float(self.y[-1] - self.y[b]) if j > b else 0.0, self.extrapolation == HOLD).T
        return c

    def _smooth_cell(self, i: int, j: int) -> np.ndarray:
        if self._slopes is None:
            x, y, z = self.x, self.y, self.z
            zx = np.column_stack([slopes(x, z[:, k], AKIMA) for k in range(len(y))])
            zy = np.vstack([slopes(y, z[k], AKIMA) for k in range(len(x))])
            zxy = np.vstack([slopes(y, zx[k], AKIMA) for k in range(len(x))])
            self._slopes = zx, zy, zxy
        zx, zy, zxy = self._slopes
        hx, hy = float(self.x[i + 1] - self.x[i]), float(self.y[j + 1] - self.y[j])
        cell = np.ix_([i, i + 1], [j, j + 1])
        f = np.block([[self.z[cell], zy[cell] * hy], [zx[cell] * hx, zxy[cell] * hx * hy]])
        m = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [-3, 3, -2, -1], [2, -2, 1, 1]], dtype=float)
        c = m @ f @ m.T
        return c / np.outer(hx ** np.arange(4), hy ** np.arange(4))

    def value(self, u: Any, v: Any) -> Any:
        if isinstance(u, Node) or isinstance(v, Node):
            return g.node("table2", (g.to_real(u), g.to_real(v)), "R", self)
        return self(float(u), float(v))

    def __call__(self, u: float, v: float) -> float:
        x, y, c = self.polynomial(*self.piece(u, v))
        return float(np.polynomial.polynomial.polyval2d(u - x, v - y, c))

    def borders(self, i: int, j: int) -> tuple[tuple[float, float], tuple[float, float]]:
        def ends(grid: np.ndarray, k: int) -> tuple[float, float]:
            return (-math.inf if k < 0 else float(grid[k])), (math.inf if k >= len(grid) - 1 else float(grid[k + 1]))

        return ends(self.x, i), ends(self.y, j)


def _outside(c: np.ndarray, h: float, hold: bool) -> np.ndarray:
    """Continue a polynomial in its first variable beyond `h` with its value and slope there."""
    powers = h ** np.arange(len(c))
    value = powers @ c
    slope = (np.arange(1, len(c)) * h ** np.arange(len(c) - 1)) @ c[1:] if len(c) > 1 and not hold else np.zeros(c.shape[1])
    return np.vstack([value - h * slope, slope])


# ------------------------------------------------------------------------------------------------- files


def read_table(file: str, name: str, delimiter: str = ",", header: int = 0) -> np.ndarray:
    """A matrix from a text, CSV or MATLAB file."""
    path = Path(file)
    if not path.is_file():
        raise ModelError(f"The file {file!r} with the table {name!r} does not exist.")
    kind = path.suffix.lower()
    if kind == ".mat":
        return read_mat(file, name)
    if kind == ".csv":
        rows = path.read_text(encoding="utf-8", errors="replace").splitlines()[header:]
        return np.array([[float(x) for x in r.split(delimiter)] for r in rows if r.strip()], dtype=float)
    text = path.read_text(encoding="utf-8", errors="replace")
    if not text.startswith("#1"):
        raise ModelError(f"{file!r} is not a table: it must start with '#1'.")
    m = re.search(rf"^\s*(?:double|float)\s+{re.escape(name)}\s*\(\s*(\d+)\s*,\s*(\d+)\s*\)", text, re.MULTILINE)
    if not m:
        raise ModelError(f"The file {file!r} has no table {name!r}.")
    rows, cols = int(m.group(1)), int(m.group(2))
    numbers: list[float] = []
    for line in text[text.find("\n", m.end()) + 1 :].splitlines():
        numbers += [float(x) for x in re.split(r"[\s,;]+", line.partition("#")[0]) if x]
        if len(numbers) >= rows * cols:
            break
    if len(numbers) < rows * cols:
        raise ModelError(f"The table {name!r} in {file!r} has fewer than {rows}x{cols} numbers.")
    return np.array(numbers[: rows * cols], dtype=float).reshape(rows, cols)


def read_mat(file: str, name: str) -> np.ndarray:
    from scipy.io import loadmat

    try:
        found: Any = loadmat(file, struct_as_record=False, squeeze_me=False)
    except (NotImplementedError, ValueError) as exc:
        raise ModelError(f"The file {file!r} cannot be read: {exc}.") from None
    for part in name.split("."):
        if isinstance(found, dict):
            found = found.get(part)
        else:
            found = getattr(np.asarray(found).flat[0], part, None)
        if found is None:
            raise ModelError(f"The file {file!r} has no matrix {name!r}.")
    return np.atleast_2d(np.asarray(found, dtype=float))


def _index(v: Any) -> int:
    return v.index if isinstance(v, g.Literal) else int(v)


def _data(file: str, name: str, table: np.ndarray, delimiter: str, header: int) -> np.ndarray:
    if file.strip() not in ("", "NoName"):
        return read_table(file, name, delimiter, header)
    if name.strip() not in ("", "NoName") and not table.size:
        raise ModelError(f"The table {name!r} is in a C function 'usertab', which is not available.")
    return table


@provides("ModelicaStandardTables_CombiTimeTable_init2", "ModelicaStandardTables_CombiTimeTable_init3")
def _time_table(
    name, file, table, start, columns, smooth, extrapolation, shift=0.0, events=1, verbose=True, delimiter=",", header=0
):
    data = _data(file, name, table, delimiter, header)
    out = Table1D(data, np.asarray(columns), _index(smooth), _index(extrapolation), float(start), float(shift))
    out.events = _index(events)
    return out


@provides("ModelicaStandardTables_CombiTable1D_init2", "ModelicaStandardTables_CombiTable1D_init3")
def _table1(name, file, table, columns, smooth, extrapolation=2, verbose=True, delimiter=",", header=0):
    return Table1D(_data(file, name, table, delimiter, header), np.asarray(columns), _index(smooth), _index(extrapolation))


@provides("ModelicaStandardTables_CombiTable2D_init2", "ModelicaStandardTables_CombiTable2D_init3")
def _table2(name, file, table, smooth, extrapolation=2, verbose=True, delimiter=",", header=0):
    return Table2D(_data(file, name, table, delimiter, header), _index(smooth), _index(extrapolation))


def symbolic(f: Any) -> Any:
    """Mark a function that also accepts expressions. It gets the evaluator, the function and the values."""
    f.symbolic = True
    return f


@provides("ModelicaStandardTables_CombiTimeTable_getValue")
@symbolic
def _time_value(ev, t, a):
    return a[0].value(a[1], a[2])


@provides("ModelicaStandardTables_CombiTable1D_getValue")
@symbolic
def _value1(ev, t, a):
    return a[0].value(a[1], a[2])


@provides("ModelicaStandardTables_CombiTable2D_getValue")
@symbolic
def _value2(ev, t, a):
    return a[0].value(a[1], a[2])


@provides("ModelicaStandardTables_CombiTable1D_getDerValue")
@symbolic
def _slope1(ev, t, a):
    return g.mul(_slope_of(a[0].curves[a[1] - 1], a[2]), a[3])


@provides("ModelicaStandardTables_CombiTimeTable_getDerValue")
@symbolic
def _time_slope(ev, t, a):
    return g.mul(_slope_of(a[0].curves[a[1] - 1], a[2]), a[5])


def _slope_of(c: Curve, u: Any) -> Any:
    return g.node("tableslope", (u,), "R", c) if isinstance(u, Node) else c.slope(float(u))


@provides("ModelicaStandardTables_CombiTimeTable_nextTimeEvent")
@symbolic
def _next_event(ev, t, a):
    if isinstance(a[1], Node):
        return g.node("nextevent", (a[1],), "R", _Next(a[0]))
    return a[0].next_event(float(a[1]))


class _Next:
    name = "nextTimeEvent"
    __slots__ = ("table",)

    def __init__(self, table: Table1D) -> None:
        self.table = table

    def __eq__(self, other: Any) -> bool:
        return isinstance(other, _Next) and other.table is self.table

    def __hash__(self) -> int:
        return id(self.table)


@provides("ModelicaStandardTables_CombiTimeTable_minimumTime", "ModelicaStandardTables_CombiTable1D_minimumAbscissa")
def _minimum(table):
    return table.low


@provides("ModelicaStandardTables_CombiTimeTable_maximumTime", "ModelicaStandardTables_CombiTable1D_maximumAbscissa")
def _maximum(table):
    return table.high


@provides("ModelicaStandardTables_CombiTable2D_minimumAbscissa")
def _minimum2(table):
    return np.array([table.x[0], table.y[0]])


@provides("ModelicaStandardTables_CombiTable2D_maximumAbscissa")
def _maximum2(table):
    return np.array([table.x[-1], table.y[-1]])


@provides("ModelicaIO_readMatrixSizes")
def _matrix_sizes(file, name):
    return np.array(read_table(file, name).shape, dtype=np.int64)


@provides("ModelicaIO_readRealMatrix")
def _read_matrix(file, name, rows, cols, verbose=True):
    return read_table(file, name)
