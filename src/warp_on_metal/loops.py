"""Bounds every loop of a module's preprocessed Metal source: a kernel that never ends hangs the GPU, and with it the
machine (macOS times out no compute work, and a kernel keeps running after its process exits).

Each loop's condition calls `wp_loop` (metal_crt.h), which counts its iterations: past the bound, the loop ends and
traps, naming its id, which the host maps back to the loop (`Loop`). Only loop headers are rewritten, so a loop's body
and its statement keep their structure:

- `for (init; cond; inc)`: the counter is declared in `init` (a declaration of an integer, or none), `cond` gets the
  call;
- `while (cond)`: as `for (int counter = 0; (cond) && wp_loop(...);)`;
- `do BODY while (cond);`: as a `for` whose first iteration skips the condition.

A loop whose counter can't be declared in its header (its `init` an expression, a constant, or of another type), or in
a constexpr function (which can't call `wp_loop`; Warp's compile-time helpers), is left as it is, and listed
(`unguarded`). Loops of the prelude (before the first `#pragma wp_section`) are the port's own,
bounded by design, and left as they are.
"""

import bisect
import dataclasses
import re

# A loop's id: its module's tag (backend.py, from the module's hash) above its index in the module's source.
ID_BITS = 20

_KEYWORD = re.compile(r"(?<![\w.])(for|while|do)\b")
_INTEGER_DECLARATION = re.compile(
    r"^\s*(?:unsigned\s+|signed\s+)?(?:wp::)?(int|uint|unsigned|long|ulong|short|ushort|size_t|int8|uint8|int16|"
    r"uint16|int32|uint32|int64|uint64|int32_t|uint32_t|int64_t|uint64_t)\s+\w+\s*(=|$)"
)
# Any declaration (a type, then a name): of another type than the integers', its loop's counter is declared before it.
_DECLARATION = re.compile(r"^\s*(?:const\s+)?[A-Za-z_][\w:]*(?:<.*>)?\s*[*&]*\s+[A-Za-z_]\w*\s*(=|\[|,|\(|\{|$)")


_CONSTEXPR_FUNCTION = re.compile(r"\b(?:constexpr|consteval)\b[^;{}]*?\)\s*(?:const\s*)?(?:noexcept\s*)?\{")


@dataclasses.dataclass(frozen=True)
class Loop:
    """A bounded loop of a module's source."""

    id: int
    """Its id (what `wp_loop` traps with)."""

    section: str
    """The header (or the module) it is in."""

    code: str
    """Its header, as written."""


def _match(text: str, i: int, open_: str, close: str) -> int:
    """The index just after the bracket that closes the one at `i`."""
    depth = 0
    while i < len(text):
        if text[i] == open_:
            depth += 1
        elif text[i] == close:
            depth -= 1
            if depth == 0:
                return i + 1
        i += 1
    raise ValueError(f"unbalanced {open_}")


def _split_top_level(text: str, separator: str) -> list[str]:
    parts, depth, cur = [], 0, ""
    for c in text:
        if c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
        if c == separator and depth == 0:
            parts.append(cur)
            cur = ""
        else:
            cur += c
    parts.append(cur)
    return parts


def _skip_space(text: str, i: int) -> int:
    while i < len(text) and text[i] in " \t\n":
        i += 1
    return i


def _code_spans(text: str) -> list[tuple[int, int]]:
    """The spans of code: not string or character literals, not pragma lines."""
    spans, i, start, n = [], 0, 0, len(text)
    while i < n:
        c = text[i]
        if c in "\"'":
            spans.append((start, i))
            j = i + 1
            while j < n and text[j] != c:
                j += 2 if text[j] == "\\" else 1
            i = start = j + 1
            continue
        if c == "#" and (i == 0 or text[i - 1] == "\n"):
            spans.append((start, i))
            i = text.find("\n", i)
            i = n if i < 0 else i
            start = i
            continue
        i += 1
    spans.append((start, n))
    return spans


def guard(text: str, tag: int = 0) -> tuple[str, list[Loop], list[str]]:
    """The source with every loop after the prelude bounded, its loops (their ids `tag << ID_BITS` on), and the
    loops left unguarded (their headers)."""
    first_section = text.find("#pragma wp_section")
    if first_section < 0:
        first_section = 0
    sections = [(m.start(), m.group(1)) for m in re.finditer(r'#pragma wp_section "([^"]+)"', text)]
    section_starts = [start for start, _ in sections]
    spans = _code_spans(text)
    span_starts = [start for start, _ in spans]
    # A constexpr function's loops (Warp's compile-time helpers) can't call wp_loop: left as they are.
    constexpr_bodies = [
        (m.end() - 1, _match(text, m.end() - 1, "{", "}"))
        for m in _CONSTEXPR_FUNCTION.finditer(text)
        if not re.search(r"\bif\s*$", text[max(0, m.start() - 8) : m.start()])  # not an `if constexpr`
    ]
    body_starts = [start for start, _ in constexpr_bodies]

    def in_constexpr(i: int) -> bool:
        # Functions don't nest (the lambdas are functors by now): the bodies are apart, in order.
        k = bisect.bisect_right(body_starts, i) - 1
        return k >= 0 and i < constexpr_bodies[k][1]

    def in_code(i: int) -> bool:
        k = bisect.bisect_right(span_starts, i) - 1
        return k >= 0 and spans[k][0] <= i < spans[k][1]

    def section_of(i: int) -> str:
        k = bisect.bisect_right(section_starts, i) - 1
        return sections[k][1] if k >= 0 else "prelude"

    edits: list[tuple[int, int, str]] = []
    loops: list[Loop] = []
    unguarded: list[str] = []
    consumed: set[int] = set()  # the `while` of a do-while
    for m in _KEYWORD.finditer(text):
        start = m.start()
        if start < first_section or start in consumed or not in_code(start):
            continue
        keyword = m.group(1)
        if in_constexpr(start):
            p0 = _skip_space(text, m.end())
            end = _match(text, p0, "(", ")") if text[p0] == "(" else m.end()
            unguarded.append(f"constexpr: {' '.join(text[start:end].split())[:100]}")
            continue
        n = (tag << ID_BITS) | len(loops)
        counter = f"_wp_loop_{len(loops)}"
        if keyword == "do":
            b = _skip_space(text, m.end())
            if b >= len(text) or text[b] != "{":
                raise ValueError(f"a do-while without braces: {text[start : start + 80]!r}")
            body_end = _match(text, b, "{", "}")
            w = _skip_space(text, body_end)
            if not text.startswith("while", w):
                raise ValueError(f"a do without its while: {text[start : start + 80]!r}")
            p0 = _skip_space(text, w + len("while"))
            p1 = _match(text, p0, "(", ")")
            semicolon = _skip_space(text, p1)
            cond = text[p0 + 1 : p1 - 1]
            first = f"_wp_first_{len(loops)}"
            edits.append(
                (
                    start,
                    b,
                    f"for (int {counter} = 0, {first} = 1; ({first} || ({cond})) && wp_loop({counter}, {n}u); {first} = 0) ",
                )
            )
            edits.append((body_end, semicolon + 1, ""))
            consumed.add(w)
            loops.append(Loop(n, section_of(start), f"do ... while ({' '.join(cond.split())[:100]})"))
            continue
        p0 = _skip_space(text, m.end())
        if p0 >= len(text) or text[p0] != "(":
            continue
        p1 = _match(text, p0, "(", ")")
        header = text[p0 + 1 : p1 - 1]
        if keyword == "while":
            edits.append((start, p1, f"for (int {counter} = 0; ({header}) && wp_loop({counter}, {n}u);)"))
            loops.append(Loop(n, section_of(start), f"while ({' '.join(header.split())[:100]})"))
            continue
        parts = _split_top_level(header, ";")
        if len(parts) != 3:  # a range-based for: bounded by its range
            continue
        init, cond, inc = parts
        before = after = ""
        if not init.strip():
            init = f"int {counter} = 0"
        elif _INTEGER_DECLARATION.match(init):
            init = f"{init}, {counter} = 0"
        elif not _DECLARATION.match(init):  # an expression, evaluated first
            init = f"int {counter} = (({init.strip()}), 0)"
        else:  # a declaration of another type: the counter goes before, with the loop in a block
            body = _skip_space(text, p1)
            if body >= len(text) or text[body] != "{":
                unguarded.append(f"for ({' '.join(header.split())[:100]})")
                continue
            before, after = f"{{ int {counter} = 0; ", "}"
            edits.append((_match(text, body, "{", "}"), _match(text, body, "{", "}"), after))
        cond = cond.strip() or "true"
        edits.append((start, p1, f"{before}for ({init.strip()}; ({cond}) && wp_loop({counter}, {n}u); {inc.strip()})"))
        loops.append(Loop(n, section_of(start), f"for ({' '.join(header.split())[:100]})"))
    out, last = [], 0
    for s, e, r in sorted(edits):
        out.append(text[last:s])
        out.append(r)
        last = e
    out.append(text[last:])
    return "".join(out), loops, unguarded
