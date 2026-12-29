"""Translate `pdae_asymp/modelica/_kernel.c` into `_kernel_py.py`, the kernel for computers without a compiler.

    python tools/kernel_to_python.py          write the module
    python tools/kernel_to_python.py --check  only compare, exit code 1 if it is out of date

There is one description of the algorithms, the C file; this program knows as much of C as that file uses and stops with
a message at anything else. It needs pycparser, the module that it writes needs NumPy only.

How things are represented: a pointer is a pair (buffer, offset), NULL is None; numbers lie in memoryviews, which are
shared with NumPy; a pointer to one structure is the object itself, an array of structures is a list.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
import re
import sys
from typing import Any

try:
    from pycparser import c_ast as c, c_parser
except ImportError:  # --check only compares a number
    if "--check" not in sys.argv:
        raise

ROOT = Path(__file__).resolve().parent.parent / "pdae_asymp" / "modelica"
SOURCE, TARGET = ROOT / "_kernel.c", ROOT / "_kernel_py.py"
LENGTH = {"double": 8, "int": 4}
MATH = {
    "fabs": ("abs", "double"), "sqrt": ("_sqrt", "double"), "exp": ("_exp", "double"), "log": ("_log", "double"),
    "pow": ("_pow", "double"), "sin": ("_sin", "double"), "cos": ("_cos", "double"), "tan": ("_tan", "double"),
    "sinh": ("_sinh", "double"), "cosh": ("_cosh", "double"), "tanh": ("math.tanh", "double"), "atan": ("math.atan", "double"),
    "asin": ("_asin", "double"), "acos": ("_acos", "double"), "asinh": ("math.asinh", "double"), "acosh": ("_acosh", "double"),
    "atanh": ("_atanh", "double"), "erf": ("math.erf", "double"), "erfc": ("math.erfc", "double"), "log10": ("_log10", "double"),
    "atan2": ("math.atan2", "double"), "hypot": ("math.hypot", "double"), "floor": ("_floor", "double"),
    "ceil": ("_ceil", "double"), "fmax": ("_fmax", "double"), "fmin": ("_fmin", "double"),
    "isnan": ("math.isnan", "int"), "isfinite": ("math.isfinite", "int"), "abs": ("abs", "int"),
}  # fmt: skip
BY_HAND = ("eval0", "evalk", "series",  # lists of operations, which _fallback.py turns into Python code once
           "pm_starved", "zeros", "raw", "larger", "longer")  # Python raises MemoryError itself  # fmt: skip
MEMORY = ("raw", "zeros", "larger", "realloc")
RESERVED = {
    "from", "in", "is", "del", "lambda", "pass", "not", "and", "or", "if", "None", "def", "global", "with", "as", "yield",
    "abs", "int", "float", "bool", "range", "math", "len", "list", "np",
}  # fmt: skip


class Unknown(Exception):
    pass


def prepared(text: str) -> str:
    """The text without comments and directives, for a compiler that defines nothing."""
    text = re.sub(r"/\*.*?\*/", lambda m: re.sub(r"[^\n]", " ", m.group()), text, flags=re.S)
    out, macros, skip = [], {}, []
    for line in text.replace("\\\n", " ").splitlines():
        d = re.match(r"\s*#\s*(\w+)\s*(.*)", line)
        if d:
            word, rest = d.groups()
            if word in ("ifdef", "if"):
                skip.append(True)
            elif word == "ifndef":
                skip.append(False)
            elif word == "else":
                skip[-1] = not skip[-1]
            elif word == "endif":
                skip.pop()
            elif not any(skip) and word == "define":
                m = re.match(r"(\w+)(?:\((\w+)\))?\s*(.*)", rest)
                macros[m[1]] = (m[2], m[3].strip())
            elif not any(skip) and word == "undef":
                macros.pop(rest.strip(), None)
            out.append("")
            continue
        if any(skip):
            out.append("")
            continue
        out.append(expanded(line, macros))
    return "\n".join(out)


def expanded(line: str, macros: dict[str, tuple[str | None, str]]) -> str:
    changed = True
    while changed:
        changed = False
        for name, (parameter, body) in macros.items():
            if name in ("API", "THREAD"):
                body = ""
            if parameter is None:
                new = re.sub(rf"\b{name}\b", body, line)
                if new != line:
                    line, changed = new, True
                continue
            m = re.search(rf"\b{name}\(", line)
            if m:
                depth, k = 1, m.end()
                while depth:
                    depth += {"(": 1, ")": -1}.get(line[k], 0)
                    k += 1
                line = line[: m.start()] + re.sub(rf"\b{parameter}\b", line[m.end() : k - 1], body) + line[k:]
                changed = True
    return line


class Type:
    """A name and how many times it is a pointer; `array` for a local array."""

    def __init__(self, name: str, depth: int = 0, array: Any = None) -> None:
        self.name, self.depth, self.array = name, depth, array

    def down(self) -> Type:
        return Type(self.name, self.depth - 1)

    def __repr__(self) -> str:
        return self.name + "*" * self.depth


INT, DOUBLE = Type("int"), Type("double")


class Translator:
    def __init__(self, tree: c.FileAST) -> None:
        self.structs: dict[str, dict[str, Type]] = {}
        self.enums: dict[str, int] = {}
        self.functions: dict[str, Type] = {}
        self.parameters: dict[str, list[Type]] = {}
        self.lists: set[str] = set()  # fields that hold arrays of structures
        self.out: list[str] = []
        self.count = 0
        text = SOURCE.read_text(encoding="utf-8")
        self.lists.update(re.findall(r"m->(\w+) = longer\(m->\1, m->n_\w+, sizeof\([A-Z]", text))
        for node in tree.ext:
            if isinstance(node, c.Typedef) and isinstance(node.type, c.TypeDecl) and isinstance(node.type.type, c.Struct):
                if node.type.type.decls:  # not only announced
                    self.structs[node.name] = {d.name: self.type_of(d.type) for d in node.type.type.decls}
            elif isinstance(node, c.Decl) and isinstance(node.type, c.Struct):
                self.structs[node.type.name] = {d.name: self.type_of(d.type) for d in node.type.decls}
            elif isinstance(node, c.Decl) and isinstance(node.type, c.Enum):
                self.enumerate(node.type)
            elif isinstance(node, (c.FuncDef, c.Decl)):
                d = node.decl if isinstance(node, c.FuncDef) else node
                if isinstance(d.type, c.FuncDecl):
                    self.functions[d.name] = self.type_of(d.type.type)
                    args = d.type.args.params if d.type.args else []
                    self.parameters[d.name] = [self.type_of(a.type) for a in args if isinstance(a, c.Decl)]
        for name, fields in self.structs.items():
            self.out.append(self.structure(name, fields))
        for node in tree.ext:
            if isinstance(node, c.FuncDef) and node.decl.name not in BY_HAND:
                self.out.append(self.function(node))

    # ------------------------------------------------------------------------------------------------------ types

    def type_of(self, t: Any) -> Type:
        depth = 0
        while isinstance(t, (c.PtrDecl, c.ArrayDecl)):
            if isinstance(t, c.ArrayDecl):
                inner = self.type_of(t.type)
                return Type(inner.name, inner.depth + 1, t.dim or True)
            depth += 1
            t = t.type
        if isinstance(t, c.FuncDecl):
            return Type("function")
        if isinstance(t, c.Typename):
            inner = self.type_of(t.type)
            return Type(inner.name, inner.depth + depth)
        names = t.type.names if isinstance(t.type, c.IdentifierType) else []
        name = names[-1] if names else "?"
        if name in ("long", "size_t", "unsigned", "int32_t", "int64_t", "uint64_t"):
            name = "int"
        return Type(name, depth)

    def enumerate(self, e: c.Enum) -> None:
        value = -1
        for x in e.values.enumerators:
            value = int(self.constant(x.value)) if x.value is not None else value + 1
            self.enums[x.name] = value

    def constant(self, e: Any) -> Any:
        return eval(self.expression(e)[0], {})  # noqa: S307 - an expression of numbers from the file itself

    def structure(self, name: str, fields: dict[str, Type]) -> str:
        more = {"cache": "{}"} if name == "Model" else {}  # for _fallback.py
        lines = [f"class {name}:", f"    __slots__ = ({', '.join(map(repr, [*fields, *more]))},)", "", "    def __init__(self):"]
        for f, t in fields.items():
            if t.depth:
                value = "[]" if f in self.lists else "None"
            elif t.name in self.structs:
                value = f"{t.name}()"
            else:
                value = {"int": "0", "double": "0.0"}.get(t.name, "None")
            lines.append(f"        self.{f} = {value}")
        lines += [f"        self.{f} = {value}" for f, value in more.items()]
        return "\n".join(lines) + "\n\n"

    # -------------------------------------------------------------------------------------------------- functions

    def function(self, node: c.FuncDef) -> str:
        self.scopes: list[dict[str, tuple[str, Type]]] = [{}]
        self.boxed: set[str] = set()
        self.where = node.decl.name
        for x in walk(node.body):
            if isinstance(x, c.UnaryOp) and x.op == "&" and isinstance(x.expr, c.ID):
                self.boxed.add(x.expr.name)
        names = []
        head = []
        for a in node.decl.type.args.params if node.decl.type.args else []:
            if isinstance(a, c.Decl):
                t = self.type_of(a.type)
                names.append(self.declare(a.name, t))
                if a.name in self.boxed and not t.depth and t.name not in self.structs:
                    raise Unknown(f"{self.where}: the address of the parameter {a.name}")
        body = self.block(node.body, 1, after=None, new=False)
        return f"def {node.decl.name}({', '.join(names)}):\n" + "\n".join(head + (body or ["    pass"])) + "\n\n"

    def declare(self, name: str, t: Type) -> str:
        new = name + "_" if name in RESERVED or name in self.functions or name in self.structs else name
        if any(name in s and s[name][0] == new for s in self.scopes[:-1]):  # hides another one that is still alive
            self.count += 1
            new = f"{name}_{self.count}"
        self.scopes[-1][name] = new, t
        return new

    def look(self, name: str) -> tuple[str, Type]:
        for s in reversed(self.scopes):
            if name in s:
                return s[name]
        if name in self.enums:
            return str(self.enums[name]), INT
        if name in ("INFINITY", "NAN"):
            return {"INFINITY": "math.inf", "NAN": "math.nan"}[name], DOUBLE
        if name == "NULL":
            return "None", Type("void", 1)
        raise Unknown(f"{self.where}: {name}")

    # ------------------------------------------------------------------------------------------------- statements

    def block(self, node: Any, level: int, after: list[str] | None, new: bool = True) -> list[str]:
        """`after`: what a `continue` has to do before."""
        if new:
            self.scopes.append({})
        out: list[str] = []
        items = node.block_items or [] if isinstance(node, c.Compound) else [node] if node is not None else []
        for x in items:
            out += self.statement(x, level, after)
        if new:
            self.scopes.pop()
        return out

    def body(self, node: Any, level: int, after: list[str] | None) -> list[str]:
        return self.block(node, level, after) or ["    " * level + "pass"]

    def statement(self, x: Any, level: int, after: list[str] | None) -> list[str]:
        pad = "    " * level
        if isinstance(x, c.Compound):
            return self.block(x, level, after)
        if isinstance(x, c.DeclList):
            return [y for d in x.decls for y in self.statement(d, level, after)]
        if isinstance(x, c.Decl):
            return [pad + s for s in self.declaration(x)]
        if isinstance(x, c.EmptyStatement):
            return []
        if isinstance(x, c.Return):
            if x.expr is None:
                return [pad + "return"]
            before, value = self.with_assignment(x.expr)
            return [pad + s for s in before] + [pad + "return " + value]
        if isinstance(x, c.Break):
            return [pad + "break"]
        if isinstance(x, c.Continue):
            return [pad + s for s in after or []] + [pad + "continue"]
        if isinstance(x, c.If):
            if isinstance(x.cond, c.ID) and x.cond.name == "starved":  # never in Python
                return []
            out = [f"{pad}if {self.truth(x.cond)}:", *self.body(x.iftrue, level + 1, after)]
            if x.iffalse is not None:
                other = self.body(x.iffalse, level + 1, after)
                if isinstance(x.iffalse, c.If) and other[0].startswith(pad + "    if "):
                    out += [f"{pad}el{other[0][len(pad) + 4 :]}", *(s[4:] for s in other[1:])]
                else:
                    out += [f"{pad}else:", *other]
            return out
        if isinstance(x, c.For):
            return self.loop(x, level)
        if isinstance(x, c.While):
            return [f"{pad}while {self.truth(x.cond)}:", *self.body(x.stmt, level + 1, None)]
        if isinstance(x, c.Switch):
            return self.switch(x, level, after)
        return [pad + s for s in self.effect(x)]

    def declaration(self, x: c.Decl) -> list[str]:
        if isinstance(x.type, c.Enum):
            self.enumerate(x.type)
            return []
        t = self.type_of(x.type)
        if t.array is not None:
            if isinstance(x.init, c.InitList):
                value = ", ".join(self.expression(e)[0] for e in x.init.exprs)
                return [f"{self.declare(x.name, Type(t.name, t.depth))} = (({value},), 0)"]
            n = self.expression(t.array)[0]
            return [f"{self.declare(x.name, Type(t.name, t.depth))} = {self.memory(Type(t.name, t.depth - 1), n)}"]
        if x.name in self.boxed and t.name not in self.structs and not t.depth:
            value = self.converted(x.init, t) if x.init is not None else None
            name = self.declare(x.name, Type(t.name, 1))
            self.scopes[-1][x.name] = f"{name}[0][0]", t
            return [f"{name} = {self.memory(t, '1')}"] + ([f"{name}[0][0] = {value}"] if value else [])
        if t.name in self.structs and not t.depth:
            return [f"{self.declare(x.name, t)} = {t.name}()"]
        if x.init is None:
            self.declare(x.name, t)
            return []
        if isinstance(x.init, c.Assignment):
            before, value = self.assign(x.init)
            return [*before, f"{self.declare(x.name, t)} = {value}"]
        value = self.converted(x.init, t)
        return [f"{self.declare(x.name, t)} = {value}"]

    def loop(self, x: c.For, level: int) -> list[str]:
        pad = "    " * level
        self.scopes.append({})
        try:
            simple = self.counted(x)
            if simple:
                name, first, bound = simple
                new = self.declare(name, INT)
                start = f"{first}, " if first != "0" else ""
                return [f"{pad}for {new} in range({start}{bound}):", *self.body(x.stmt, level + 1, [])]
            out = self.statement(x.init, level, None) if x.init is not None else []
            condition = self.truth(x.cond) if x.cond is not None else "True"
            step = self.effect(x.next) if x.next is not None else []
            inner = self.body(x.stmt, level + 1, step)
            return [*out, f"{pad}while {condition}:", *inner, *(f"{pad}    {s}" for s in step)]
        finally:
            self.scopes.pop()

    def counted(self, x: c.For) -> tuple[str, str, str] | None:
        """for (int i = a; i < b; i++) where neither i nor b changes on the way"""
        i = x.init.decls if isinstance(x.init, c.DeclList) else []
        n = x.next
        if len(i) != 1 or i[0].init is None or not isinstance(x.cond, c.BinaryOp) or x.cond.op not in ("<", "<="):
            return None
        name = i[0].name
        if not (isinstance(n, c.UnaryOp) and n.op in ("p++", "++") and isinstance(n.expr, c.ID) and n.expr.name == name):
            return None
        if not (isinstance(x.cond.left, c.ID) and x.cond.left.name == name):
            return None
        used = {y.name for y in walk(x.cond.right) if isinstance(y, c.ID)}
        fields = {y.field.name for y in walk(x.cond.right) if isinstance(y, c.StructRef)}
        if any(isinstance(y, c.FuncCall) for y in walk(x.cond.right)):
            return None
        for y in walk(x.stmt):
            target = y.lvalue if isinstance(y, c.Assignment) else y.expr if isinstance(y, c.UnaryOp) and "+" in y.op * 2 else None
            if isinstance(y, c.UnaryOp) and y.op not in ("p++", "++", "p--", "--", "&"):
                target = None
            if isinstance(y, c.UnaryOp) and y.op == "&" and not isinstance(y.expr, c.ID):
                target = None
            if isinstance(target, c.ID) and (target.name == name or target.name in used):
                return None
            if isinstance(target, c.StructRef) and target.field.name in fields:
                return None
        bound = self.expression(x.cond.right)[0]
        return name, self.expression(i[0].init)[0], bound if x.cond.op == "<" else f"{bound} + 1"

    def switch(self, x: c.Switch, level: int, after: list[str] | None) -> list[str]:
        pad = "    " * level
        value = self.expression(x.cond)[0]
        groups: list[tuple[list[Any], list[Any]]] = []
        labels: list[Any] = []
        for case in x.stmt.block_items:
            labels.append(None if isinstance(case, c.Default) else case.expr)
            body = list(case.stmts or [])
            if len(body) == 1 and isinstance(body[0], c.Compound):
                body = list(body[0].block_items or [])
            if not body:
                continue
            if isinstance(body[-1], c.Break):
                body.pop()
            elif not isinstance(body[-1], (c.Return, c.Continue)) and case is not x.stmt.block_items[-1]:
                raise Unknown(f"{self.where}: a case that goes on into the next one ({body[-1].coord})")
            for y in body:
                if any(isinstance(z, c.Break) for z in walk(y, stop=(c.For, c.While, c.Switch))):
                    raise Unknown(f"{self.where}: a break inside of a case")
            groups.append((labels, body))
            labels = []
        out, word = [], "if"
        for labels, body in groups:
            self.scopes.append({})
            inner = [s for y in body for s in self.statement(y, level + 1, after)] or [pad + "    pass"]
            self.scopes.pop()
            if None in labels:
                out += [f"{pad}else:", *inner] if word == "elif" else [s[4:] for s in inner]
                break
            numbers = [self.expression(e)[0] for e in labels]
            test = f"{value} == {numbers[0]}" if len(numbers) == 1 else f"{value} in ({', '.join(numbers)})"
            out += [f"{pad}{word} {test}:", *inner]
            word = "elif"
        return out

    # --------------------------------------------------------------------------------- expressions with an effect

    def effect(self, x: Any) -> list[str]:
        if isinstance(x, c.ExprList):
            return [s for y in x.exprs for s in self.effect(y)]
        if isinstance(x, c.Assignment):
            before, _ = self.assign(x)
            return before
        if isinstance(x, c.UnaryOp) and x.op in ("p++", "++", "p--", "--"):
            return [f"{self.expression(x.expr)[0]} {'+' if '+' in x.op else '-'}= 1"]
        if isinstance(x, c.FuncCall):
            name = x.name.name if isinstance(x.name, c.ID) else ""
            if name == "free":
                return []
            if name in ("memcpy", "memmove"):
                a, b, n = x.args.exprs
                p, t = self.expression(a)
                return [f"_copy({p}, {self.expression(b)[0]}, {self.items(n, t.down())})"]
            if name == "qsort":
                raise Unknown(f"{self.where}: qsort")
            if name == "memset":
                a, value, n = x.args.exprs
                p, t = self.expression(a)
                if t.name in self.structs:
                    return [f"{p}.__init__()"]
                return [f"_clear({p}, {self.items(n, t.down())})"]
            return [self.expression(x)[0]]
        if isinstance(x, c.Cast):
            return self.effect(x.expr)
        raise Unknown(f"{self.where}: a statement of the kind {type(x).__name__}")

    def assign(self, x: c.Assignment) -> tuple[list[str], str]:
        """The statements, and what the value is afterwards."""
        target, t = self.expression(x.lvalue)
        if x.op != "=":
            value, _ = self.expression(x.rvalue)
            if x.op == "/=" and t.name == "double":
                return [f"{target} = _div({target}, {value})"], target
            if x.op == "/=":
                raise Unknown(f"{self.where}: /= of integers")
            return [f"{target} {x.op} {value}"], target
        if isinstance(x.rvalue, c.Assignment):
            before, value = self.assign(x.rvalue)
            return [*before, f"{target} = {value}"], target
        if isinstance(x.lvalue, c.StructRef) and x.lvalue.field.name in self.lists:
            return [f"_grow({target}, {t.name})"], target
        return [f"{target} = {self.converted(x.rvalue, t)}"], target

    def with_assignment(self, x: Any) -> tuple[list[str], str]:
        if isinstance(x, c.Assignment):
            return self.assign(x)
        return [], self.expression(x)[0]

    # ------------------------------------------------------------------------------------------------ expressions

    def converted(self, x: Any, t: Type) -> str:
        """The value of x for a place of the type t."""
        while isinstance(x, c.Cast):
            x = x.expr
        if t.depth and isinstance(x, c.FuncCall) and isinstance(x.name, c.ID) and x.name.name in MEMORY:
            return self.allocated(x, t)
        value, own = self.expression(x)
        if t.name == "int" and not t.depth and own.name == "double" and not own.depth:
            return f"_int({value})"
        return value

    def allocated(self, x: c.FuncCall, t: Type) -> str:
        args = x.args.exprs
        inner = t.down()
        if inner.name in self.structs and not inner.depth:
            n = self.expression(args[0])[0] if x.name.name == "zeros" else "1"
            return f"{inner.name}()" if n == "1" else f"[{inner.name}() for _ in range({n})]"
        if x.name.name == "zeros":
            return self.memory(inner, self.expression(args[0])[0])
        if x.name.name == "raw":
            return self.memory(inner, self.items(args[0], inner))
        return f"_more({self.expression(args[0])[0]}, {self.items(args[1], inner)}, {self.code(inner)!r})"

    @staticmethod
    def code(t: Type) -> str:
        return "p" if t.depth else {"double": "d", "int": "i"}[t.name]

    def memory(self, t: Type, n: str) -> str:
        return f"_room({n}, {self.code(t)!r})"

    def items(self, n: Any, t: Type) -> str:
        """A number of bytes, `count * sizeof(type)`, as a number of items."""
        if isinstance(n, c.BinaryOp) and n.op == "*" and isinstance(n.right, c.UnaryOp) and n.right.op == "sizeof":
            return self.expression(n.left)[0]
        raise Unknown(f"{self.where}: a size that is not count * sizeof(...)")

    def truth(self, x: Any) -> str:
        """An expression as a condition."""
        if isinstance(x, c.BinaryOp) and x.op in ("&&", "||"):
            word = "and" if x.op == "&&" else "or"
            return f"({self.truth(x.left)} {word} {self.truth(x.right)})"
        if isinstance(x, c.UnaryOp) and x.op == "!":
            return f"(not {self.truth(x.expr)})"
        if isinstance(x, c.Assignment):
            target, t = self.expression(x.lvalue)
            if isinstance(x.lvalue, c.ID) and target.isidentifier():
                return f"({target} := {self.converted(x.rvalue, t)})"
            raise Unknown(f"{self.where}: an assignment inside of a condition")
        value, t = self.expression(x)
        return f"{value} is not None" if t.depth and value != "None" else value

    def expression(self, x: Any) -> tuple[str, Type]:
        if isinstance(x, c.Constant):
            if x.type == "string":
                return x.value, Type("char", 1)
            text = x.value.rstrip("uUlL") if "int" in x.type else x.value
            if "0x" in text.lower() and "p" in text.lower():
                return repr(float.fromhex(text)), DOUBLE
            return text, INT if "int" in x.type else DOUBLE
        if isinstance(x, c.ID):
            return ("False", INT) if x.name == "starved" else self.look(x.name)
        if isinstance(x, c.StructRef):
            base, t = self.expression(x.name)
            found = self.structs[t.name][x.field.name]
            return f"{base}.{x.field.name}", found
        if isinstance(x, c.ArrayRef):
            return self.element(x)
        if isinstance(x, c.Cast):
            to = self.type_of(x.to_type)
            value, t = self.expression(x.expr)
            if to.name == "int" and not to.depth and t.name == "double":
                return f"_int({value})", INT
            if to.name == "double" and not to.depth and t.name == "int":
                return f"float({value})", DOUBLE
            return value, t if to.name == "void" else to
        if isinstance(x, c.TernaryOp):
            a, s = self.expression(x.iftrue)
            b, t = self.expression(x.iffalse)
            kind = DOUBLE if "double" in (s.name, t.name) and not s.depth else s if a != "None" else t
            return f"({a} if {self.truth(x.cond)} else {b})", kind
        if isinstance(x, c.UnaryOp):
            return self.unary(x)
        if isinstance(x, c.BinaryOp):
            return self.binary(x)
        if isinstance(x, c.FuncCall):
            return self.call(x)
        raise Unknown(f"{self.where}: an expression of the kind {type(x).__name__}")

    def element(self, x: c.ArrayRef) -> tuple[str, Type]:
        if isinstance(x.name, c.StructRef) and x.name.field.name in self.lists:
            base, t = self.expression(x.name)
            return f"{base}[{self.expression(x.subscript)[0]}]", t.down()
        base, t = self.expression(x.name)
        if t.name in self.structs and t.depth == 1:
            return f"{base}[{self.expression(x.subscript)[0]}]", t.down()
        offsets = [x.subscript]
        base = x.name
        while isinstance(base, c.Cast):
            base = base.expr
        while isinstance(base, c.BinaryOp) and base.op == "+" and self.expression(base.left)[1].depth:
            offsets.insert(0, base.right)
            base = base.left
        p, t = self.expression(base)
        k = " + ".join(self.factor(o) for o in offsets if not (isinstance(o, c.Constant) and o.value == "0"))
        if re.search(r"\w\(", p):  # it is computed once only
            return f"_at({p}, {k or '0'})", t.down()
        return f"{p}[0][{p}[1]{' + ' + k if k else ''}]", t.down()

    def factor(self, x: Any) -> str:
        value = self.expression(x)[0]
        return value if re.fullmatch(r"[\w.]+", value) or isinstance(x, (c.FuncCall, c.ArrayRef)) else f"({value})"

    def unary(self, x: c.UnaryOp) -> tuple[str, Type]:
        e = x.expr
        if x.op == "&":
            if isinstance(e, c.ID):
                name, t = self.look(e.name)
                return (name, Type(t.name, 1)) if t.name in self.structs else (name.removesuffix("[0][0]"), Type(t.name, 1))
            value, t = self.expression(e)
            if t.name in self.structs and not t.depth:
                return value, Type(t.name, 1)
            m = re.fullmatch(r"([\w.]+)\[0\]\[\1\[1\](.*)\]", value)
            if not m:
                raise Unknown(f"{self.where}: the address of {value}")
            return f"({m[1]}[0], {m[1]}[1]{m[2]})", Type(t.name, t.depth + 1)
        if x.op in ("p++", "++", "p--", "--"):
            sign = "+" if "+" in x.op else "-"
            if x.op[0] == "p" and isinstance(e, c.StructRef):
                base, _ = self.expression(e.name)
                return f"_step({base}, {e.field.name!r}, {sign}1)", INT
            name = self.expression(e)[0]
            if not name.isidentifier():
                raise Unknown(f"{self.where}: {x.op} of {name}")
            back = "" if x.op[0] != "p" else " - 1" if sign == "+" else " + 1"
            return f"(({name} := {name} {sign} 1){back})", INT
        if x.op == "!":
            return f"(not {self.truth(e)})", INT
        value, t = self.expression(e)
        if x.op == "*":
            if t.name in self.structs:
                return value, t.down()
            return (f"{value}[0][{value}[1]]" if re.fullmatch(r"[\w.]+", value) else f"_at({value}, 0)"), t.down()
        if x.op in ("-", "+", "~"):
            return f"({x.op}{self.factor(e)})", t
        raise Unknown(f"{self.where}: the operator {x.op}")

    def binary(self, x: c.BinaryOp) -> tuple[str, Type]:
        if x.op in ("&&", "||"):
            return self.truth(x), INT
        a, s = self.expression(x.left)
        b, t = self.expression(x.right)
        if s.depth or t.depth:
            if x.op == "+":
                if not s.depth:
                    a, s, b, t = b, t, a, s
                return self.moved(a, b), s
            if x.op == "-" and s.depth and t.depth:
                if t.name in self.structs:
                    return f"_number({b}, {a})", INT
                return f"({a}[1] - {b}[1])", INT
            if x.op in ("==", "!="):
                return f"({a} {'is' if x.op == '==' else 'is not'} {b})", INT
            raise Unknown(f"{self.where}: {x.op} of pointers")
        kind = DOUBLE if "double" in (s.name, t.name) else INT
        if x.op == "/":
            if kind is INT:
                return f"({a} // {b})", INT
            if isinstance(x.right, c.Constant):
                return f"({a} / {b})", DOUBLE
            return f"_div({a}, {b})", DOUBLE
        if x.op in ("<", ">", "<=", ">=", "==", "!="):
            return f"({a} {x.op} {b})", INT
        return f"({a} {x.op} {b})", kind

    @staticmethod
    def moved(p: str, k: str) -> str:
        m = re.fullmatch(r"\(([\w.]+)\[0\], (.*)\)", p)
        if m:
            return f"({m[1]}[0], {m[2]} + {k})"
        if re.fullmatch(r"[\w.]+", p):
            return f"({p}[0], {p}[1] + {k})"
        return f"_moved({p}, {k})"

    def call(self, x: c.FuncCall) -> tuple[str, Type]:
        args = x.args.exprs if x.args else []
        if not isinstance(x.name, c.ID):
            f, _ = self.expression(x.name)
            return f"{f}({', '.join(self.expression(a)[0] for a in args)})", INT
        name = x.name.name
        if name in MATH and name not in self.functions:
            f, kind = MATH[name]
            return f"{f}({', '.join(self.expression(a)[0] for a in args)})", INT if kind == "int" else DOUBLE
        if name not in self.functions:
            raise Unknown(f"{self.where}: the function {name}")
        given = [self.converted(a, t) for a, t in zip(args, self.parameters[name])]
        return f"{name}({', '.join(given)})", self.functions[name]


def walk(x: Any, stop: tuple = ()) -> Any:
    yield x
    for _, y in x.children():
        if not isinstance(y, stop):
            yield from walk(y, stop)


HEAD = '''"""The kernel for computers without a compiler: written by tools/kernel_to_python.py from _kernel.c, never by hand.

Source: {digest}
"""
# fmt: off
# ruff: noqa

import math

from ._fallback import (  # eval0, evalk and series stand there as well
    _acos, _acosh, _asin, _at, _atanh, _ceil, _clear, _copy, _cos, _cosh, _div, _exp, _floor, _fmax, _fmin, _grow, _int, _log,
    _log10, _more, _moved, _number, _pow, _room, _sin, _sinh, _sqrt, _step, _tan, eval0, evalk,
    series,
)


'''


def digest() -> str:
    return hashlib.sha256(SOURCE.read_text(encoding="utf-8").replace("\r\n", "\n").encode()).hexdigest()


def main() -> int:
    if "--check" in sys.argv:
        return 0 if TARGET.is_file() and f"Source: {digest()}\n" in TARGET.read_text(encoding="utf-8") else 1
    text = "typedef int size_t;\n" + prepared(SOURCE.read_text(encoding="utf-8"))
    tree = c_parser.CParser().parse(text, str(SOURCE.name))
    TARGET.write_text(HEAD.format(digest=digest()) + "\n".join(Translator(tree).out), encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
