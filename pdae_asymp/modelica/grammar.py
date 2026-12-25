"""Parser for the grammar of the Modelica Language Specification 3.7, appendix A.2."""

from __future__ import annotations

from typing import Any

from ..errors import ParseError
from . import syntax as s
from .lexer import Tokens, unquote

_CLASS_WORDS = frozenset(
    "partial class model operator record block expandable connector type package pure impure function encapsulated".split()
)
_RELATIONS = frozenset(("<", "<=", ">", ">=", "==", "<>"))
_ADDITIVE = frozenset(("+", "-", ".+", ".-"))
_MULTIPLICATIVE = frozenset(("*", "/", ".*", "./"))
_END_OF_BODY = frozenset(("end", "else", "elseif", "elsewhen", "EOF"))
_SECTIONS = frozenset(("equation", "algorithm", "public", "protected", "external", "end", "annotation", "initial", "EOF"))


class Annotation:
    """An annotation, read when somebody asks for it: most are drawings and texts."""

    __slots__ = ("tokens", "start", "_mod")

    def __init__(self, tokens: Tokens, start: int) -> None:
        self.tokens, self.start, self._mod = tokens, start, None

    @property
    def mod(self) -> s.Mod:
        if self._mod is None:
            p = Parser(self.tokens)
            p.pos = self.start
            self._mod = s.Mod(p.class_modification(), None, 0)
        return self._mod

    def get(self, *path: str) -> Any:
        """The value of an annotation such as `get("experiment", "StopTime")`, a `Mod` in between, or None."""
        mod: Any = self.mod
        for name in path:
            mod = next((a.mod for a in mod.args if isinstance(a, s.Set) and a.name == (name,)), None) if mod else None
        return mod.value if mod is not None and not mod.args and mod.value is not None else mod


class Parser:
    def __init__(self, tokens: Tokens) -> None:
        self.tokens = tokens
        self.kinds, self.values, self.places = tokens.kinds, tokens.values, tokens.places
        self.pos = 0
        self._subscripts = 0

    # ------------------------------------------------------------------------------------------- basics

    def fail(self, text: str, pos: int | None = None) -> ParseError:
        k = self.pos if pos is None else pos
        return ParseError(f"{text} at {self.tokens.where(self.places[k])}.")

    def unexpected(self, wanted: str) -> ParseError:
        found = "end of text" if self.kinds[self.pos] == "EOF" else repr(self.values[self.pos][:40])
        return self.fail(f"Expected {wanted}, got {found}")

    def accept(self, kind: str) -> bool:
        if self.kinds[self.pos] == kind:
            self.pos += 1
            return True
        return False

    def expect(self, kind: str) -> str:
        if self.kinds[self.pos] != kind:
            raise self.unexpected("a name" if kind == "IDENT" else repr(kind))
        self.pos += 1
        return self.values[self.pos - 1]

    def name(self) -> s.Ref:
        """A name without subscripts, possibly with a leading dot."""
        at = self.places[self.pos]
        root = self.accept(".")
        parts = [(self.expect("IDENT"), None)]
        while self.kinds[self.pos] == "." and self.kinds[self.pos + 1] == "IDENT":
            parts.append((self.values[self.pos + 1], None))
            self.pos += 2
        return s.Ref(tuple(parts), root, at)

    # ------------------------------------------------------------------------------------------- classes

    def stored_definition(self) -> tuple[tuple[str, ...] | None, list[s.Class]]:
        """The name after `within` (None if there is none) and the classes of the file."""
        within = None
        if self.accept("within"):
            within = () if self.kinds[self.pos] == ";" else tuple(n for n, _ in self.name().parts)
            self.expect(";")
        classes = []
        while self.kinds[self.pos] != "EOF":
            final = self.accept("final")
            if self.kinds[self.pos] not in _CLASS_WORDS:
                raise self.unexpected("a class definition")
            classes.append(self.class_definition())
            classes[-1].final = final
            self.expect(";")
        return within, classes

    def class_definition(self, short: bool = False) -> s.Class:
        c = s.Class()
        c.at, c.source = self.places[self.pos], self.tokens
        kinds = self.kinds
        c.encapsulated = self.accept("encapsulated")
        c.partial = self.accept("partial")
        if kinds[self.pos] in ("pure", "impure"):
            c.purity = kinds[self.pos]
            self.pos += 1
        if self.accept("operator"):
            c.operator = True
            if kinds[self.pos] == "IDENT":
                c.kind = "operator"
        if not c.kind:
            c.expandable = self.accept("expandable")
            word = kinds[self.pos]
            allowed = (
                ("record", "function") if c.operator else ("function",) if c.purity else ("connector",) if c.expandable else None
            )
            if word not in (allowed or ("class", "model", "record", "block", "connector", "type", "package", "function")):
                raise self.unexpected(" or ".join(map(repr, allowed)) if allowed else "a class")
            c.kind = word
            self.pos += 1
        if self.accept("extends"):
            if short:
                raise self.fail("A short class definition is needed", self.pos - 1)
            c.form = "extends"
            c.name = self.expect("IDENT")
            if kinds[self.pos] == "(":
                c.mod = s.Mod(self.class_modification(), None, self.places[self.pos])
            c.comment = self.description_string()
            self.composition(c)
            return c
        c.name = self.expect("IDENT")
        if self.accept("="):
            self._short_class(c)
        elif short:
            raise self.unexpected("'='")
        else:
            c.comment = self.description_string()
            self.composition(c)
        return c

    def _short_class(self, c: s.Class) -> None:
        kinds = self.kinds
        if self.accept("enumeration"):
            c.form = "enum"
            self.expect("(")
            if self.accept(":"):
                c.literals = None
            else:
                c.literals = []
                while kinds[self.pos] == "IDENT":
                    name, at = self.expect("IDENT"), self.pos - 1
                    if any(name == n for n, _ in c.literals):
                        raise self.fail(f"The literal {name!r} appears twice", at)
                    c.literals.append((name, self.description_string()))
                    self.annotation()
                    if not self.accept(","):
                        break
            self.expect(")")
        elif self.accept("der"):
            c.form = "der"
            self.expect("(")
            c.kind, c.base, c.literals = c.kind or "function", self.name(), []
            while self.accept(","):
                c.literals.append(self.expect("IDENT"))
            self.expect(")")
        else:
            c.form = "short"
            if kinds[self.pos] in ("input", "output"):
                c.base_prefix = kinds[self.pos]
                self.pos += 1
            c.base = self.name()
            if kinds[self.pos] == "[":
                c.subs = self.subscripts()
            if kinds[self.pos] == "(":
                at = self.places[self.pos]
                c.mod = s.Mod(self.class_modification(), None, at)
        c.comment = self.description_string()
        c.annotation = self.annotation()

    def _is_boundary_section(self) -> bool:
        return (
            self.kinds[self.pos] == "IDENT"
            and self.values[self.pos] == "boundary"
            and self.kinds[self.pos + 1] in ("equation", "algorithm")
        )

    def composition(self, c: s.Class) -> None:
        """Elements, sections and the end of a long class."""
        kinds = self.kinds
        protected = False
        while True:
            word = kinds[self.pos]
            if self._is_boundary_section():
                self.pos += 1
                kind = kinds[self.pos]
                self.pos += 1
                body = self.equations(section=True) if kind == "equation" else self.statements(section=True)
                c.sections.append((f"boundary {kind}", False, body))
            elif word not in _SECTIONS:
                self.elements(c, protected)
            elif word in ("public", "protected"):
                protected = word == "protected"
                self.pos += 1
            elif word in ("equation", "algorithm", "initial"):
                initial = self.accept("initial")
                word = kinds[self.pos]
                if word not in ("equation", "algorithm"):
                    raise self.unexpected("'equation' or 'algorithm'")
                self.pos += 1
                body = self.equations(section=True) if word == "equation" else self.statements(section=True)
                c.sections.append((word, initial, body))
            elif word == "external":
                self._external(c)
            elif word == "annotation":
                note = self.annotation()
                self.expect(";")
                if c.annotation is None:
                    c.annotation = note
                if (
                    kinds[self.pos] != "end"
                    and not self._is_boundary_section()
                    and kinds[self.pos] not in ("equation", "algorithm", "initial")
                ):
                    raise self.unexpected("'end' after the annotation of the class")
            elif word == "end":
                self.pos += 1
                at = self.pos
                if self.expect("IDENT") != c.name:
                    raise self.fail(f"'end {self.values[at]}' does not match the name {c.name!r}", at)
                return
            else:
                raise self.unexpected(f"'end {c.name}'")

    def _external(self, c: s.Class) -> None:
        at = self.places[self.pos]
        self.pos += 1
        language = unquote(self.values[self.pos - 1]) if self.accept("STR") else "C"
        output = function = None
        args: list[Any] = []
        if self.kinds[self.pos] in ("IDENT", "."):
            first = self.component_reference()
            if self.accept("="):
                output, function = first, self.expect("IDENT")
            else:
                if len(first.parts) != 1 or first.parts[0][1] is not None:
                    raise self.unexpected("'='")
                function = first.parts[0][0]
            self.expect("(")
            while self.kinds[self.pos] != ")":
                args.append(self.expression())
                if not self.accept(","):
                    break
            self.expect(")")
        annotation = self.annotation()
        self.expect(";")
        c.external = s.External(language, output, function, args, annotation, at)

    def elements(self, c: s.Class, protected: bool) -> None:
        """One element, which may declare several components."""
        kinds, at = self.kinds, self.places[self.pos]
        word = kinds[self.pos]
        if word == "import":
            self.pos += 1
            c.elements.append(self._import(at))
            self.expect(";")
            return
        if word == "extends":
            self.pos += 1
            base, args, breaks = self.name(), [], []
            if kinds[self.pos] == "(":
                for a in self.class_modification(inheritance=True):
                    (breaks if isinstance(a, s.Break) else args).append(a)
            mod = s.Mod(args, None, at) if args else None
            self.description_string()
            c.elements.append(s.Extends(base, mod, breaks, protected, self.annotation(), at))
            self.expect(";")
            return
        if word == "IDENT" and self.values[self.pos] == "coordinates" and kinds[self.pos + 1] == "(":
            c.elements.append(self._coordinates(at))
            self.expect(";")
            return
        redeclare, final, inner = self.accept("redeclare"), self.accept("final"), self.accept("inner")
        outer, replaceable = self.accept("outer"), self.accept("replaceable")
        found = [self.class_definition()] if kinds[self.pos] in _CLASS_WORDS else self.component_clause()
        if replaceable and kinds[self.pos] == "constrainedby":
            constraint = self._constraint()
            text, note = self.description_string(), self.annotation()
            for e in found:
                e.constraint = constraint
                e.comment, e.annotation = e.comment or text, e.annotation or note
        for e in found:
            e.protected, e.redeclare, e.final, e.inner, e.outer, e.replaceable = (
                protected, redeclare, final, inner, outer, replaceable,
            )  # fmt: skip
        c.elements += found
        self.expect(";")

    def _constraint(self) -> tuple[s.Ref, s.Mod | None]:
        self.expect("constrainedby")
        at, name = self.places[self.pos], self.name()
        return name, s.Mod(self.class_modification(), None, at) if self.kinds[self.pos] == "(" else None

    def _import(self, at: int) -> s.Import:
        kinds = self.kinds
        alias, names = None, None
        if kinds[self.pos] == "IDENT" and kinds[self.pos + 1] == "=":
            alias = self.expect("IDENT")
            self.pos += 1
        name = tuple(n for n, _ in self.name().parts)
        if alias is None:
            if self.accept(".*"):
                names = "*"
            elif kinds[self.pos] == "." and kinds[self.pos + 1] == "{":
                self.pos += 2
                names = [self.expect("IDENT")]
                while self.accept(","):
                    names.append(self.expect("IDENT"))
                self.expect("}")
        self.description_string()
        self.annotation()
        return s.Import(alias, name, names, at)

    def _coordinates(self, at: int) -> s.Coordinates:
        self.pos += 1  # consume contextual 'coordinates'
        self.expect("(")
        names = [self.expect("IDENT")]
        while self.accept(","):
            names.append(self.expect("IDENT"))
        self.expect(")")
        self.expect("=")
        expr = self.expression()
        return s.Coordinates(tuple(names), expr, self.description_string(), self.annotation(), at)

    def _is_pde_prefix(self) -> bool:
        """True if `domain`/`field`/`eigenvalue` introduces a PDE component clause rather than a type name."""
        kinds, values = self.kinds, self.values
        if kinds[self.pos] != "IDENT" or values[self.pos] not in ("domain", "field", "eigenvalue"):
            return False
        k = self.pos + 1
        if kinds[k] in ("flow", "stream"):
            k += 1
        if kinds[k] in ("discrete", "parameter", "constant"):
            k += 1
        if kinds[k] in ("input", "output"):
            k += 1
        if kinds[k] == ".":
            k += 1
        if kinds[k] != "IDENT":
            return False
        k += 1
        while kinds[k] == "." and kinds[k + 1] == "IDENT":
            k += 2
        if kinds[k] == "[":
            depth = 1
            k += 1
            while depth and kinds[k] != "EOF":
                depth += (kinds[k] == "[") - (kinds[k] == "]")
                k += 1
        return kinds[k] == "IDENT"

    # ---------------------------------------------------------------------------------------- components

    def component_clause(self, single: bool = False) -> list[s.Component]:
        kinds = self.kinds
        pde_role = ""
        if self._is_pde_prefix():
            pde_role = self.values[self.pos]
            self.pos += 1
        flow = variability = causality = ""
        if kinds[self.pos] in ("flow", "stream"):
            flow = kinds[self.pos]
            self.pos += 1
        if kinds[self.pos] in ("discrete", "parameter", "constant"):
            variability = kinds[self.pos]
            self.pos += 1
        if kinds[self.pos] in ("input", "output"):
            causality = kinds[self.pos]
            self.pos += 1
        if kinds[self.pos] not in ("IDENT", "."):
            raise self.unexpected("an element")
        type_name = self.name()
        type_subs = self.subscripts() if kinds[self.pos] == "[" else None
        found = []
        while True:
            c = s.Component()
            c.at = self.places[self.pos]
            c.type, c.type_subs, c.flow, c.variability, c.causality = type_name, type_subs, flow, variability, causality
            c.pde_role = pde_role
            if kinds[self.pos] == "end" and kinds[self.pos + 1] in ("=", "(", ";", ","):
                c.name = "end"
                self.pos += 1
            else:
                c.name = self.expect("IDENT")
            if kinds[self.pos] == "[":
                c.subs = self.subscripts()
            if pde_role == "field" and kinds[self.pos] == "(":
                c.domain_args, c.mod = self._field_modification()
            elif kinds[self.pos] in ("(", "="):
                c.mod = self.modification()
            if not single and self.accept("if"):
                c.condition = self.expression()
            c.comment = self.description_string()
            c.annotation = self.annotation()
            found.append(c)
            if single or not self.accept(","):
                return found

    def _field_modification(self) -> tuple[list[Any] | None, s.Mod | None]:
        """`field Real u(x, t, start = x^2) = expr`: positional domain args mixed with named attributes."""
        kinds, at = self.kinds, self.places[self.pos]
        self.expect("(")
        domains: list[Any] = []
        mod_args: list[Any] = []
        if not self.accept(")"):
            while True:
                item_at = self.places[self.pos]
                if kinds[self.pos] in ("each", "final", "redeclare", "replaceable") or (
                    kinds[self.pos] == "IDENT" and kinds[self.pos + 1] in ("=", "(")
                ):
                    each, final = self.accept("each"), self.accept("final")
                    name = [self.expect("IDENT")]
                    while self.accept("."):
                        name.append(self.expect("IDENT"))
                    mod = self.modification() if kinds[self.pos] in ("(", "=") else None
                    self.description_string()
                    mod_args.append(s.Set(tuple(name), each, final, mod, item_at))
                else:
                    domains.append(self.component_reference())
                if not self.accept(","):
                    self.expect(")")
                    break
        value = None
        if self.accept("="):
            value = "break" if self.accept("break") else self.expression()
        mod = s.Mod(mod_args, value, at) if mod_args or value is not None else None
        return (domains or None), mod

    def modification(self) -> s.Mod:
        at = self.places[self.pos]
        args = self.class_modification() if self.kinds[self.pos] == "(" else []
        value = None
        if self.accept("="):
            value = "break" if self.accept("break") else self.expression()
        elif self.kinds[self.pos] == ":=":
            raise self.unexpected("'='")
        return s.Mod(args, value, at)

    def class_modification(self, inheritance: bool = False) -> list[Any]:
        """The arguments in parentheses."""
        kinds = self.kinds
        self.expect("(")
        out: list[Any] = []
        if self.accept(")"):
            return out
        while True:
            at = self.places[self.pos]
            if inheritance and self.accept("break"):
                out.append(s.Break(self._connect() if kinds[self.pos] == "connect" else self.expect("IDENT"), at))
            else:
                redeclare = self.accept("redeclare")
                each, final = self.accept("each"), self.accept("final")
                if redeclare or kinds[self.pos] == "replaceable":
                    replaceable = self.accept("replaceable")
                    if kinds[self.pos] in _CLASS_WORDS:
                        element: s.Element = self.class_definition(short=True)
                    else:
                        (element,) = self.component_clause(single=True)
                    element.replaceable, element.final = replaceable, final
                    if replaceable and kinds[self.pos] == "constrainedby":
                        element.constraint = self._constraint()
                    out.append(s.Replace(element, each, final, redeclare, at))
                else:
                    if kinds[self.pos] == "end" and kinds[self.pos + 1] == "=":
                        self.pos += 1
                        name = ["end"]
                    else:
                        name = [self.expect("IDENT")]
                        while self.accept("."):
                            name.append(self.expect("IDENT"))
                    mod = self.modification() if kinds[self.pos] in ("(", "=") else None
                    self.description_string()
                    out.append(s.Set(tuple(name), each, final, mod, at))
            if not self.accept(","):
                self.expect(")")
                return out

    def description_string(self) -> str:
        if self.kinds[self.pos] != "STR":
            return ""
        text = unquote(self.values[self.pos])
        self.pos += 1
        while self.kinds[self.pos] == "+" and self.kinds[self.pos + 1] == "STR":
            text += unquote(self.values[self.pos + 1])
            self.pos += 2
        return text

    def annotation(self) -> Annotation | None:
        if self.kinds[self.pos] != "annotation":
            return None
        self.pos += 1
        if self.kinds[self.pos] != "(":
            raise self.unexpected("'('")
        start, depth, kinds = self.pos, 0, self.kinds
        while True:
            k = kinds[self.pos]
            if k == "(":
                depth += 1
            elif k == ")":
                depth -= 1
            elif k == "EOF":
                raise self.fail("The annotation is not closed", start)
            self.pos += 1
            if not depth:
                return Annotation(self.tokens, start)

    # --------------------------------------------------------------------------- equations and statements

    def _description(self) -> None:
        self.description_string()
        self.annotation()

    def _at_end_of_body(self, section: bool) -> bool:
        word = self.kinds[self.pos]
        if word in _END_OF_BODY:
            return True
        if section and self._is_boundary_section():
            return True
        if not section or word not in _SECTIONS:
            return False
        return word != "initial" or self.kinds[self.pos + 1] in ("equation", "algorithm")

    def _try_places(self) -> list[tuple[str, Any]] | None:
        """Try to parse `at(...):` / `on(...):` placement prefix(es); roll back cleanly if not followed by `:`."""
        saved = self.pos
        kinds, values = self.kinds, self.values
        if kinds[self.pos] != "IDENT" or values[self.pos] not in ("at", "on") or kinds[self.pos + 1] != "(":
            return None
        places: list[tuple[str, Any]] = []
        try:
            while True:
                if kinds[self.pos] != "IDENT" or values[self.pos] not in ("at", "on") or kinds[self.pos + 1] != "(":
                    self.pos = saved
                    return None
                kind = values[self.pos]
                self.pos += 2  # consume 'at'/'on' and '('
                if kind == "at":
                    bindings = []
                    while True:
                        var = self.expect("IDENT")
                        self.expect("=")
                        bindings.append((var, self.expression()))
                        if not self.accept(","):
                            break
                    self.expect(")")
                    places.append(("at", bindings))
                else:
                    geom = self.expect("IDENT")
                    selector = "boundary"
                    if self.accept("."):
                        if self.accept("#"):
                            selector = "#" + self.expect("NUM")
                        elif self.values[self.pos].isidentifier():
                            selector = self.values[self.pos]
                            self.pos += 1
                        else:
                            raise self.unexpected("a face name")
                    self.expect(")")
                    places.append(("on", (geom, selector)))
                if self.accept(":"):
                    return places
                if not self.accept(","):
                    self.pos = saved
                    return None
        except ParseError:
            self.pos = saved
            return None

    def equations(self, section: bool = False) -> list[s.Tree]:
        out = []
        while not self._at_end_of_body(section):
            out.append(self.equation())
            self._description()
            self.expect(";")
        return out

    def equation(self) -> s.Tree:
        word, at = self.kinds[self.pos], self.places[self.pos]
        if word == "if":
            return self._branches("if", self.equations)
        if word == "for":
            return self._for(self.equations)
        if word == "when":
            return self._branches("when", self.equations)
        if word == "connect":
            return self._connect()
        places = self._try_places()
        left = self.simple_expression()
        if self.accept("="):
            node: s.Tree = s.Equal(left, self.expression(), at)
            if self.kinds[self.pos] == "IDENT" and self.values[self.pos] == "indomain":
                self.pos += 1
                dom = self.expect("IDENT")
                sel = ""
                if self.accept("."):
                    if self.values[self.pos].isidentifier():
                        sel = self.values[self.pos]
                        self.pos += 1
                    else:
                        raise self.unexpected("a boundary name")
                node = s.Indomain(node, dom, sel, at)
            return s.Placed(places, node, at) if places else node
        if self.accept(":="):
            node = s.Assign(left, self.expression(), at)
            return s.Placed(places, node, at) if places else node
        if not places and isinstance(left, s.Call) and not left.loops:
            return s.Do(left, at)
        raise self.unexpected("'='")

    def _connect(self) -> s.Connect:
        at = self.places[self.pos]
        self.expect("connect")
        self.expect("(")
        left = self.component_reference()
        self.expect(",")
        right = self.component_reference()
        self.expect(")")
        return s.Connect(left, right, at)

    def _branches(self, word: str, body) -> s.Tree:
        """`if ... end if` or `when ... end when`"""
        at = self.places[self.pos]
        self.expect(word)
        branches = []
        while True:
            test = self.expression()
            self.expect("then")
            branches.append((test, body()))
            if not self.accept("elseif" if word == "if" else "elsewhen"):
                break
        if word == "if" and self.accept("else"):
            branches.append((None, body()))
        self.expect("end")
        self.expect(word)
        return s.IfBlock(branches, at) if word == "if" else s.When(branches, at)

    def _for(self, body) -> s.For:
        at = self.places[self.pos]
        self.expect("for")
        loops = self.for_indices()
        self.expect("loop")
        found = body()
        self.expect("end")
        self.expect("for")
        return s.For(loops, found, at)

    def for_indices(self) -> list[tuple[str, Any]]:
        loops = []
        while True:
            name = self.expect("IDENT")
            loops.append((name, self.expression() if self.accept("in") else None))
            if not self.accept(","):
                return loops

    def statements(self, section: bool = False) -> list[s.Tree]:
        out = []
        while not self._at_end_of_body(section):
            out.append(self.statement())
            self._description()
            self.expect(";")
        return out

    def statement(self) -> s.Tree:
        word, at = self.kinds[self.pos], self.places[self.pos]
        if word == "if":
            return self._branches("if", self.statements)
        if word == "for":
            return self._for(self.statements)
        if word == "when":
            return self._branches("when", self.statements)
        if word == "while":
            self.pos += 1
            test = self.expression()
            self.expect("loop")
            body = self.statements()
            self.expect("end")
            self.expect("while")
            return s.While(test, body, at)
        if word in ("break", "return"):
            self.pos += 1
            return s.Jump(word, at)
        places = self._try_places()
        left = self.primary()
        if self.accept(":="):
            if not isinstance(left, (s.Ref, s.Tuple, s.Call)):
                raise self.fail("The left side of ':=' must be a variable", self.pos - 1)
            right = self.expression()
            if isinstance(left, s.Tuple) and not isinstance(right, s.Call):
                raise self.fail("Several variables can only be assigned from a function call")
            node: s.Tree = s.Assign(left, right, at)
            return s.Placed(places, node, at) if places else node
        if not places and isinstance(left, s.Call) and not left.loops:
            return s.Do(left, at)
        raise self.unexpected("':='")

    # --------------------------------------------------------------------------------------- expressions

    def expression(self) -> Any:
        if self.kinds[self.pos] != "if":
            return self.simple_expression()
        at = self.places[self.pos]
        self.pos += 1
        branches = []
        while True:
            test = self.expression()
            self.expect("then")
            branches.append((test, self.expression()))
            if not self.accept("elseif"):
                break
        self.expect("else")
        return s.If(branches, self.expression(), at)

    def simple_expression(self) -> Any:
        first = self.logical()
        if self.kinds[self.pos] != ":":
            return first
        at = self.places[self.pos]
        self.pos += 1
        second = self.logical()
        if self.accept(":"):
            return s.Range(first, second, self.logical(), at)
        return s.Range(first, None, second, at)

    def logical(self) -> Any:
        left = self._logical_term()
        while self.kinds[self.pos] == "or":
            at = self.places[self.pos]
            self.pos += 1
            left = s.Binary("or", left, self._logical_term(), at)
        return left

    def _logical_term(self) -> Any:
        left = self._logical_factor()
        while self.kinds[self.pos] == "and":
            at = self.places[self.pos]
            self.pos += 1
            left = s.Binary("and", left, self._logical_factor(), at)
        return left

    def _logical_factor(self) -> Any:
        at = self.places[self.pos]
        if self.accept("not"):
            return s.Unary("not", self._relation(), at)
        return self._relation()

    def _relation(self) -> Any:
        left = self.arithmetic()
        op = self.kinds[self.pos]
        if op in _RELATIONS:
            at = self.places[self.pos]
            self.pos += 1
            left = s.Binary(op, left, self.arithmetic(), at)
        return left

    def arithmetic(self) -> Any:
        kinds, places = self.kinds, self.places
        op = kinds[self.pos]
        if op in _ADDITIVE:
            at = places[self.pos]
            self.pos += 1
            left: Any = s.Unary(op, self.term(), at)
        else:
            left = self.term()
        op = kinds[self.pos]
        while op in _ADDITIVE:
            at = places[self.pos]
            self.pos += 1
            left = s.Binary(op, left, self.term(), at)
            op = kinds[self.pos]
        return left

    def term(self) -> Any:
        left = self.factor()
        op = self.kinds[self.pos]
        while op in _MULTIPLICATIVE:
            at = self.places[self.pos]
            self.pos += 1
            left = s.Binary(op, left, self.factor(), at)
            op = self.kinds[self.pos]
        return left

    def factor(self) -> Any:
        left = self.primary()
        op = self.kinds[self.pos]
        if op == "^" or op == ".^":
            at = self.places[self.pos]
            self.pos += 1
            left = s.Binary(op, left, self.primary(), at)
        return left

    def primary(self) -> Any:
        kind, at = self.kinds[self.pos], self.places[self.pos]
        if kind == "IDENT" or kind == ".":
            node: Any = self.component_reference()
            while self.kinds[self.pos] == "(":
                node = self._call(node, at)
            return node
        if kind == "NUM":
            text = self.values[self.pos]
            self.pos += 1
            unit = None
            if self.kinds[self.pos] == "IDENT" and self.values[self.pos][0] == "'":
                unit = self.values[self.pos][1:-1]
                self.pos += 1
            return s.Num(int(text) if text.isdigit() else float(text), unit, at)
        if kind == "(":
            return self._parentheses(at)
        if kind == "{":
            self.pos += 1
            if self.kinds[self.pos] == "}":
                raise self.fail("An empty array needs a size: use fill(0, 0)")
            items = [self.expression()]
            loops = self.for_indices() if self.accept("for") else None
            while loops is None and self.accept(","):
                items.append(self.expression())
            self.expect("}")
            return s.Array(items, loops, at)
        if kind == "[":
            self.pos += 1
            rows = [self._list()]
            while self.accept(";"):
                rows.append(self._list())
            self.expect("]")
            return s.Matrix(rows, at)
        if kind == "STR":
            self.pos += 1
            return s.Str(unquote(self.values[self.pos - 1]), at)
        if kind == "true" or kind == "false":
            self.pos += 1
            return s.Bool(kind == "true", at)
        if kind == "end":
            if self._subscripts:
                self.pos += 1
                return s.End(at)
            if self.kinds[self.pos + 1] in (")", ",", ";", "+", "-", "*", "/", "^"):
                self.pos += 1
                return s.Ref((("end", None),), False, at)
        if kind in ("der", "initial", "pure"):
            self.pos += 1
            if self.kinds[self.pos] != "(":
                raise self.unexpected("'('")
            node = self._call(s.Ref(((kind, None),), False, at), at)
            while self.kinds[self.pos] == "(":
                node = self._call(node, at)
            return node
        raise self.unexpected("an expression")

    def _list(self) -> list[Any]:
        items = [self.expression()]
        while self.accept(","):
            items.append(self.expression())
        return items

    def _parentheses(self, at: int) -> Any:
        self.pos += 1
        items: list[Any] = []
        commas = 0
        while True:
            items.append(None if self.kinds[self.pos] in (",", ")") else self.expression())
            if not self.accept(","):
                break
            commas += 1
        self.expect(")")
        node: Any = items[0] if not commas and items[0] is not None else s.Tuple([] if not commas else items, at)
        if self.kinds[self.pos] == "[":
            return s.Index(node, self.subscripts(), at)
        if self.kinds[self.pos] == "." and self.kinds[self.pos + 1] == "IDENT":
            self.pos += 2
            return s.Member(node, self.values[self.pos - 1], at)
        return node

    def component_reference(self) -> s.Ref:
        kinds, values = self.kinds, self.values
        at = self.places[self.pos]
        root = self.accept(".")
        parts = []
        while True:
            name = self.expect("IDENT")
            parts.append((name, self.subscripts() if kinds[self.pos] == "[" else None))
            if kinds[self.pos] != "." or kinds[self.pos + 1] != "IDENT":
                return s.Ref(tuple(parts), root, at)
            self.pos += 1
            if values[self.pos] == "":
                raise self.unexpected("a name")

    def subscripts(self) -> list[Any]:
        self.expect("[")
        self._subscripts += 1
        subs = []
        while True:
            if self.kinds[self.pos] == ":" and self.kinds[self.pos + 1] in (",", "]"):
                subs.append(s.Colon(self.places[self.pos]))
                self.pos += 1
            else:
                subs.append(self.expression())
            if not self.accept(","):
                break
        self._subscripts -= 1
        self.expect("]")
        return subs

    def _try_step_params(self) -> list[s.StepBinding] | None:
        """Parse `params = (R = 2, #30.radius = 3, #74.coordinates[2] = 0)` inside `transclude(...)`."""
        kinds = self.kinds
        if kinds[self.pos] != "(":
            return None
        if not (
            kinds[self.pos + 1] == "#"
            or (kinds[self.pos + 1] == "IDENT" and kinds[self.pos + 2] == "=")
        ):
            return None
        saved = self.pos
        self.pos += 1
        out: list[s.StepBinding] = []
        try:
            while True:
                item_at = self.places[self.pos]
                if self.accept("#"):
                    num = self.expect("NUM")
                    if num.endswith("."):
                        num = num[:-1]
                    else:
                        self.expect(".")
                    attr = self.expect("IDENT")
                    if self.accept("["):
                        idx = self.expect("NUM")
                        self.expect("]")
                        key = f"#{num}.{attr}[{idx}]"
                    else:
                        key = f"#{num}.{attr}"
                else:
                    key = self.expect("IDENT")
                self.expect("=")
                out.append(s.StepBinding(key, self.expression(), item_at))
                if not self.accept(","):
                    self.expect(")")
                    return out
        except ParseError:
            self.pos = saved
            return None

    def _call(self, name: Any, at: int) -> s.Call:
        self.expect("(")
        args: list[Any] = []
        named: list[tuple[str, Any]] = []
        loops = None
        kinds = self.kinds
        while kinds[self.pos] != ")":
            if kinds[self.pos] == "IDENT" and kinds[self.pos + 1] == "=":
                key = self.expect("IDENT")
                if any(key == k for k, _ in named):
                    raise self.fail(f"The argument {key!r} appears twice", self.pos - 1)
                self.pos += 1
                step_params = self._try_step_params() if key == "params" else None
                named.append((key, step_params if step_params is not None else self._argument()))
            else:
                if named:
                    raise self.fail("A positional argument cannot follow a named one")
                args.append(self._argument())
                if len(args) == 1 and self.accept("for"):
                    loops = self.for_indices()
                    break
            if not self.accept(","):
                break
            if kinds[self.pos] == ")":
                raise self.unexpected("an argument")
        self.expect(")")
        return s.Call(name, args, named, loops, at)

    def _argument(self) -> Any:
        at = self.places[self.pos]
        if not self.accept("function"):
            return self.expression()
        call = self._call(self.name(), at)
        if call.args or call.loops:
            raise self.fail("A partial function application takes named arguments only")
        return s.Partial(call.name, call.named, at)


def parse_text(text: str, name: str = "") -> tuple[tuple[str, ...] | None, list[s.Class]]:
    """`within` and the classes of a Modelica text."""
    return Parser(Tokens(text, name)).stored_definition()


def parse_expression_text(text: str) -> Any:
    p = Parser(Tokens(text))
    e = p.expression()
    if p.kinds[p.pos] != "EOF":
        raise p.unexpected("the end of the expression")
    return e
