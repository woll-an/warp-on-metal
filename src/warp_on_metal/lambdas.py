"""Metal has no lambdas: rewrites the ones of Warp's (preprocessed) code into functor structs.

- A generic lambda that captures nothing (Warp's map and reduce macros wrap a function name in one, and the code
  generator writes some for stores into a component of an array element) becomes a struct with a template call
  operator, hoisted to namespace scope just before the declaration that holds it.
- A lambda with typed parameters bound to a local (`auto idx = [](int row, int col) {...};`) becomes a local struct,
  which still sees the enclosing template's parameters.
"""

import re

_START = re.compile(r"(?<![\w\])])\[(&|=)?\]\s*\(")


def _match(text: str, i: int, open_: str, close: str) -> int:
    """The index just after the bracket that closes the one at `i`."""
    depth = 0
    while i < len(text):
        c = text[i]
        if c == open_:
            depth += 1
        elif c == close:
            depth -= 1
            if depth == 0:
                return i + 1
        i += 1
    raise ValueError(f"unbalanced {open_} at {i}")


def _boundaries(text: str) -> list[int]:
    """Positions at namespace scope where a declaration may be inserted (after a `;` or a `}` there)."""
    out, stack = [0], []
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        if c == '"':
            i = text.index('"', i + 1) + 1
            continue
        if c == "'":
            i = text.index("'", i + 2 if text[i + 1] == "\\" else i + 1) + 1
            continue
        if c == "{":
            head = text[max(0, i - 200) : i]
            ns = re.search(r'(namespace(\s+\w+)?|extern\s+"C")\s*$', head) is not None
            stack.append(ns)
        elif c == "}":
            stack.pop()
            if all(stack):
                j = i + 1
                while j < n and text[j] in " \t\n":
                    j += 1
                if j >= n or text[j] not in ";,)":
                    out.append(i + 1)
        elif c == ";" and all(stack):
            out.append(i + 1)
        i += 1
    return out


def transform(text: str) -> tuple[str, dict[str, int]]:
    stats = {"hoisted": 0, "local": 0}
    bounds = _boundaries(text)
    edits: list[tuple[int, int, str]] = []  # (start, end, replacement); start == end inserts
    for count, m in enumerate(_START.finditer(text)):
        start = m.start()
        if any(s <= start < e for s, e, _ in edits if e > s):
            raise NotImplementedError(f"nested lambda at {start}: {text[start : start + 120]!r}")
        capture = m.group(1) or ""
        p0 = m.end() - 1
        p1 = _match(text, p0, "(", ")")
        params = text[p0 + 1 : p1 - 1]
        b0 = text.index("{", p1)
        ret = text[p1:b0].strip()
        ret = ret[2:].strip() if ret.startswith("->") else "auto"
        b1 = _match(text, b0, "{", "}")
        body = text[b0:b1]
        name = f"wp_lambda_{count}"
        if "auto" in params:
            k = 0

            def tparam(_: re.Match) -> str:
                nonlocal k
                k += 1
                return f"A{k - 1}"

            typed = re.sub(r"\bauto\b", tparam, params)
            tmpl = "template <" + ", ".join(f"typename A{j}" for j in range(k)) + "> "
            functor = f"struct {name} {{ {tmpl}{ret} operator()({typed}) const {body} }};\n"
            at = max(b for b in bounds if b <= start)
            edits.append((at, at, functor))
            edits.append((start, b1, f"{name}()"))
            stats["hoisted"] += 1
        else:
            # `auto NAME = [..](typed) {...};` -> a local struct and an instance.
            decl = re.search(r"auto\s+(\w+)\s*=\s*$", text[max(0, start - 100) : start])
            if not decl or (capture == "&" and re.search(r"\b(this|data)\b", body)):
                raise NotImplementedError(f"lambda with typed parameters: {text[start - 60 : b1 + 2]!r}")
            dstart = start - len(decl.group(0))
            edits.append((dstart, b1, f"struct {name} {{ {ret} operator()({params}) const {body} }} {decl.group(1)}"))
            stats["local"] += 1
    out, last = [], 0
    for s, e, r in sorted(edits, key=lambda x: (x[0], x[1] - x[0])):
        out.append(text[last:s])
        out.append(r)
        last = e
    out.append(text[last:])
    return "".join(out), stats
