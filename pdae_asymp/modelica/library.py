"""Where classes come from: given texts, files, and packages in the directories of the library path (chapter 13)."""

from __future__ import annotations

from collections.abc import Iterable
import os
from pathlib import Path
import re
from typing import Any

from ..errors import ParseError
from . import syntax as s
from .grammar import parse_text
from .graph import ModelError

DEFAULT_PATHS = {
    "nt": ("%APPDATA%/.openmodelica/libraries",),
}.get(os.name, ("~/.openmodelica/libraries", "/usr/lib/omlibrary"))


def library_paths(more: Iterable[str | Path] = ()) -> list[Path]:
    """Directories in which libraries are looked for: those given, those in MODELICAPATH, and where OpenModelica keeps them."""
    listed = [p for p in os.environ.get("MODELICAPATH", "").split(os.pathsep) if p]
    found = [Path(os.path.expandvars(str(p))).expanduser() for p in (*more, *listed, *DEFAULT_PATHS)]
    return [p for p in dict.fromkeys(found) if p.is_dir()]


def version_key(text: str) -> tuple:
    """Order of versions: 4.0.0 comes after 4.0.0-rc.1 and before 4.1.0."""
    main, _, before = text.partition("+")[0].partition("-")
    numbers = tuple(int(x) for x in re.findall(r"\d+", main))
    return numbers, not before, before


class Library:
    """All top-level classes that are loaded, and the ones that can be loaded when a name asks for them."""

    def __init__(self, paths: Iterable[str | Path] = (), versions: dict[str, str] | None = None) -> None:
        self.paths = library_paths(paths)
        self.wanted = dict(versions or {})
        self.classes: dict[str, s.Class] = {}
        self.files: dict[str, Path] = {}  # by the full name of the class
        self.versions: dict[str, str] = {}
        self.needed: list[tuple[str, str, str]] = []  # who uses which library in which version
        self._missing: set[str] = set()

    # ---------------------------------------------------------------------------------------------- loading

    def add_text(self, text: str, name: str = "") -> list[s.Class]:
        """Load the classes of a text into the place that its `within` names."""
        within, classes = parse_text(text, name)
        for c in classes:
            if within:
                self._insert(within, c)
            else:
                if c.name in self.classes:
                    raise ModelError(f"Class {c.name!r} is defined twice.")
                self.classes[c.name] = c
            self._note_uses(c)
        return classes

    def _insert(self, within: tuple[str, ...], c: s.Class) -> None:
        home = self.get(".".join(within))
        if home is None:
            raise ModelError(f"{c.name!r} belongs to {'.'.join(within)!r}, which is not known.")
        if any(isinstance(e, s.Element) and e.name == c.name for e in home.elements):
            raise ModelError(f"Class {c.name!r} is defined twice in {'.'.join(within)!r}.")
        home.elements.append(c)

    def add_file(self, path: str | Path) -> list[s.Class]:
        """Load a file. A file that belongs to a package brings the package around it."""
        path = Path(path).resolve()
        if path.is_dir():
            path = path / "package.mo"
        root = path
        while (
            (root.parent / "package.mo").is_file() and root.name != "package.mo" or (root.parent.parent / "package.mo").is_file()
        ):
            root = root.parent if root.name != "package.mo" else root.parent.parent / "package.mo"
            if root.name != "package.mo":
                root = root / "package.mo"
        if root == path and path.name != "package.mo":
            text = path.read_text(encoding="utf-8-sig")
            classes = self.add_text(text, path.name)
            for c in classes:
                self.files[c.name] = path
            return classes
        within, classes = parse_text(path.read_text(encoding="utf-8-sig"), path.name)
        top = self._structured(root.parent)
        if top.name not in self.classes:
            self.classes[top.name] = top
            self.files[top.name] = root
            self._note_uses(top)
        found = self.get(".".join((*(within or ()), classes[0].name)))
        if found is None:
            raise ModelError(f"{path} does not belong to the package {top.name!r} around it.")
        return [found]

    def _structured(self, folder: Path) -> s.Class:
        """A package stored as a directory; its members are read when they are needed."""
        file = folder / "package.mo"
        try:
            _, classes = parse_text(file.read_text(encoding="utf-8-sig"), f"{folder.name}/package.mo")
        except UnicodeDecodeError:
            _, classes = parse_text(file.read_text(encoding="latin-1"), f"{folder.name}/package.mo")
        if len(classes) != 1:
            raise ModelError(f"{file} must define exactly one class.")
        c = classes[0]
        c.children = {}
        for entry in os.scandir(folder):
            if entry.is_dir():
                if os.path.isfile(os.path.join(entry.path, "package.mo")):
                    c.children[entry.name] = Path(entry.path)
            elif entry.name.endswith(".mo") and entry.name != "package.mo":
                c.children[entry.name[:-3]] = Path(entry.path)
        return c

    def member(self, c: s.Class, name: str) -> s.Class | None:
        """A class that is stored in a file of its own inside the package `c`."""
        where = c.children.pop(name, None) if c.children else None
        if where is None:
            return None
        if where.is_dir():
            found = self._structured(where)
        else:
            _, classes = parse_text(where.read_text(encoding="utf-8-sig"), where.name)
            if len(classes) != 1:
                raise ModelError(f"{where} must define exactly one class.")
            found = classes[0]
        if found.name != name:
            raise ModelError(f"{where} defines {found.name!r} instead of {name!r}.")
        c.elements.append(found)
        return found

    def load_members(self, c: s.Class) -> None:
        for name in list(c.children or ()):
            self.member(c, name)

    # ---------------------------------------------------------------------------------------------- finding

    def find(self, name: str) -> s.Class | None:
        """A top-level class, loaded from the library path if necessary."""
        found = self.classes.get(name)
        if found is None and name not in self._missing:
            found = self._search(name)
            if found is None:
                self._missing.add(name)
            else:
                self.classes[name] = found
                self._note_uses(found)
        return found

    def get(self, path: str) -> s.Class | None:
        """A class by its full name, without inherited ones."""
        first, *rest = split_name(path)
        c = self.find(first)
        for name in rest:
            if c is None:
                return None
            c = next((e for e in c.elements if isinstance(e, s.Class) and e.name == name), None) or self.member(c, name)
        return c

    def _search(self, name: str) -> s.Class | None:
        """`Name`, `Name 4.1.0` or `Name.mo`: the version that is asked for, else the newest release."""
        choices = []
        pattern = re.compile(rf"{re.escape(name)}(?: (\d\S*?))?(\.mo)?$")
        for folder in self.paths:
            for entry in os.scandir(folder):
                m = pattern.fullmatch(entry.name)
                if not m or entry.is_dir() == bool(m.group(2)):
                    continue
                if entry.is_dir() and not os.path.isfile(os.path.join(entry.path, "package.mo")):
                    continue
                version = re.sub(r"\.om$", "", m.group(1) or "").partition("+")[0]
                choices.append((version, Path(entry.path)))
            if choices and not self.wanted.get(name):
                break
        wanted = self.wanted.get(name)
        if not choices:
            return None
        exact = [c for c in choices if c[0] == wanted]
        version, path = exact[0] if exact else max(choices, key=lambda c: version_key(c[0]))
        self.versions[name] = version
        self.files[name] = path
        if path.is_dir():
            return self._structured(path)
        _, classes = parse_text(path.read_text(encoding="utf-8-sig"), path.name)
        return next((c for c in classes if c.name == name), None)

    def _note_uses(self, c: s.Class) -> None:
        """`annotation(uses(Modelica(version="4.1.0")))` says which version the class was written for."""
        uses = c.annotation.get("uses") if c.annotation else None
        for a in getattr(uses, "args", ()):
            if isinstance(a, s.Set) and a.mod is not None:
                version = next(
                    (b.mod.value for b in a.mod.args if isinstance(b, s.Set) and b.name == ("version",) and b.mod), None
                )
                if isinstance(version, s.Str):
                    self.wanted.setdefault(a.name[0], version.value)
                    self.needed.append((c.name, a.name[0], version.value))

    def other_versions(self) -> list[str]:
        """Messages about libraries that were loaded in another version than the one that is asked for."""
        out = []
        for user, name, version in self.needed:
            c = self.classes.get(name)
            found = c.annotation.get("version") if c is not None and c.annotation else None
            if c is None or not isinstance(found, s.Str) or found.value == version or version in _same_as(c):
                continue
            out.append(f"{user!r} was written for {name} {version}, but {found.value} is used; nothing is converted.")
        return out

    def folder_of(self, name: str) -> Path | None:
        """The directory of a library, for `modelica://Name/...`."""
        c = self.find(name)
        path = self.files.get(name)
        if c is None or path is None:
            return None
        return path if path.is_dir() else path.parent

    def resource(self, uri: str) -> str:
        """The file behind `modelica://Library/path` or `file:///path`."""
        if m := re.match(r"(?i)modelica://([^/#?]+)/?(.*)", uri):
            top = split_name(m.group(1))[0]
            folder = self.folder_of(top)
            if folder is None:
                raise ModelError(f"The library of {uri!r} is not known.")
            for part in split_name(m.group(1))[1:]:
                folder = folder / part if (folder / part).is_dir() else folder
            return (folder / m.group(2)).as_posix()
        return re.sub(r"(?i)^file:/+(?=[a-z]:|)", "" if re.match(r"(?i)file:/+[a-z]:", uri) else "/", uri)


def _same_as(c: s.Class) -> set[str]:
    """Older versions whose users need no conversion: `conversion(noneFromVersion="4.0.0", from(version="3.2.3"))`."""
    out: set[str] = set()

    def texts(tree: Any) -> None:
        if isinstance(tree, s.Str):
            out.add(tree.value)
        for x in getattr(tree, "items", None) or ():
            texts(x)

    found = c.annotation.get("conversion") if c.annotation else None
    for a in getattr(found, "args", ()):
        if not isinstance(a, s.Set) or a.mod is None:
            continue
        if a.name == ("noneFromVersion",):
            texts(a.mod.value)
        elif a.name == ("from",):  # a version without a script needs nothing either
            inner = {b.name[0]: b.mod.value for b in a.mod.args if isinstance(b, s.Set) and b.mod}
            if not {"script", "change"} & set(inner):
                texts(inner.get("version"))
    return out


def split_name(path: str) -> list[str]:
    """`A.'b.c'.D` as its parts."""
    parts = re.findall(r"'(?:[^'\\]|\\.)*'|[^.']+", path)
    if ".".join(parts) != path.lstrip("."):
        raise ParseError(f"{path!r} is not the name of a class.")
    return parts


def class_names(c: s.Class, path: str = "") -> Iterable[tuple[str, s.Class]]:
    """All classes below `c` that are loaded, with their full names."""
    full = f"{path}.{c.name}" if path else c.name
    yield full, c
    for e in c.elements:
        if isinstance(e, s.Class):
            yield from class_names(e, full)


def experiment(c: s.Class) -> dict[str, Any]:
    """The numbers in `annotation(experiment(...))`."""
    found = c.annotation.get("experiment") if c.annotation else None
    out: dict[str, Any] = {}
    for a in getattr(found, "args", ()):
        value = a.mod.value if isinstance(a, s.Set) and a.mod else None
        sign = 1
        if isinstance(value, s.Unary) and value.op == "-":
            sign, value = -1, value.arg
        if isinstance(value, s.Num):
            out[a.name[0]] = sign * value.value
    return out
