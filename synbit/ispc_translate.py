"""Translate a SynBit program to ISPC, which runs several threads per core at once (synbit/ispc_cpu.py).

ISPC wants real ifs and loops and wants to know which values are equal in all the
threads that run together ("uniform": one ordinary register, plain loads, real
jumps) and which are not ("varying": one vector register). Three steps:

  tree      ifs and loops from the jumps, the shapes of rust/src/structure.rs
  _Values   one variable per independent use of a register, so that a register the
            compiler reused does not mix two values
  _varying  which of those variables can differ between threads running together

Safety: every array access and every jump back is checked. The jump budget is one
counter for the whole group, so it can run out before any single thread would; a
raised fault flag therefore only means "run again on the CPU backend", which
either reports the ordinary fault or returns the right result (ispc_cpu.py).
"""
from .isa import ATOMICS, KINDS, NAMES, WRITES, unpack

# disable-fma: ISPC would otherwise fuse a*b+c, which changes results.
FLAGS = ["-O3", "--opt=disable-fma", "--woff"]
# Per machine (ispc_setup.machine): the target, and the oldest CPU it may meet, so that a
# cached kernel runs wherever it may be used. On x86-64 16 lanes were never faster than 8.
TARGETS = {"x86-64": ("avx2-i32x8", "haswell"), "aarch64": ("neon-i32x4", "cortex-a53")}
WIDTHS = {"ispc8": "avx2-i32x8", "ispc16": "avx2-i32x16"}  # experiments/cpu_native, x86-64


class Unstructured(ValueError):
    """The jumps do not nest; only the interpreter can run the program."""


def _jump(word):
    op, _, a, b = unpack(word)
    return (NAMES[op], a | (b << 8)) if NAMES[op] in ("JMP", "JZ") else None


def tree(p):
    """Nested lists of ("op"|"ret"|"break"|"continue", pc), ("if", pc, then, other, join), ("loop", start, body, end)."""
    ends = {}
    for pc, word in enumerate(p.code):
        jump = _jump(word)
        if jump and jump[1] <= pc:
            ends[jump[1]] = pc + 1

    def region(pc, end, enclosing, depth):
        if depth > 256:
            raise Unstructured("nested too deeply")
        nodes = []
        while pc < end:
            loop_end = ends.get(pc)
            if loop_end and (enclosing is None or enclosing[0] != pc):
                if loop_end > end:
                    raise Unstructured("a loop leaves its construct")
                nodes.append(("loop", pc, region(pc, loop_end, (pc, loop_end), depth + 1), loop_end))
                pc = loop_end
                continue
            name = NAMES[p.code[pc] & 255]
            if name == "RET":
                nodes.append(("ret", pc))
                return nodes
            jump = _jump(p.code[pc])
            if jump is None:
                if name != "NOP":
                    nodes.append(("op", pc))
                pc += 1
                continue
            target = jump[1]
            leaving = None
            if enclosing:
                leaving = "break" if target == enclosing[1] else "continue" if target == enclosing[0] else None
            if leaving:
                nodes.append((leaving, pc))
                if name == "JMP":
                    return nodes
                pc += 1
                continue
            if target <= pc or target > end:
                raise Unstructured("a jump crosses constructs")
            if name == "JMP":
                if target != end:
                    raise Unstructured("a jump over code")
                return nodes
            skip, join = target - 1, None
            if skip > pc:
                over = _jump(p.code[skip])
                if over and over[0] == "JMP" and target < over[1] <= end and not (enclosing and over[1] == enclosing[1]):
                    join = over[1]
            then = region(pc + 1, skip if join else target, enclosing, depth + 1)
            other = region(target, join, enclosing, depth + 1) if join else []
            nodes.append(("if", pc, then, other, target, join or target))
            pc = join or target
        return nodes

    return region(0, len(p.code), None, 0)


def _reads(word):
    op, d, a, b = unpack(word)
    name, kinds = NAMES[op], KINDS[op]
    used = [value for kind, value in zip(kinds[1:], (a, b)) if kind == "r"]
    return used + [d] if name in ("JZ", "RET", *WRITES) else used


def _writes(word):
    op, d, _, _ = unpack(word)
    return None if NAMES[op] in ("NOP", "JMP", "JZ", "RET", *WRITES) else d


class _Values:
    """Variables: definitions of one register that can reach a common use belong together."""

    def __init__(self, p):
        self.p = p
        size = len(p.code)
        follow = []
        for pc, word in enumerate(p.code):
            jump = _jump(word)
            name = NAMES[word & 255]
            follow.append([] if name == "RET" else [jump[1]] if name == "JMP" else
                          [pc + 1, jump[1]] if name == "JZ" else [pc + 1])
        # Definition ids: pc for an instruction, -1-r for the value register r starts with.
        self.reach = [None] * size
        self.reach[0] = {r: frozenset((-1 - r,)) for r in range(p.n_regs)}
        work = [0]
        while work:
            pc = work.pop()
            out = dict(self.reach[pc])
            d = _writes(p.code[pc])
            if d is not None:
                out[d] = frozenset((pc,))
            for to in follow[pc]:
                if self.reach[to] is None:
                    self.reach[to] = out
                    work.append(to)
                elif any(not out[r] <= self.reach[to][r] for r in out):
                    self.reach[to] = {r: self.reach[to][r] | out[r] for r in out}
                    work.append(to)
        self.live = [set() for _ in range(size + 1)]
        changed = True
        while changed:
            changed = False
            for pc in range(size - 1, -1, -1):
                now = set().union(*(self.live[to] for to in follow[pc])) if follow[pc] else set()
                now.discard(_writes(p.code[pc]))
                now.update(_reads(p.code[pc]))
                if now != self.live[pc]:
                    self.live[pc], changed = now, True
        self.parent = {}
        for pc, word in enumerate(p.code):
            if self.reach[pc] is not None:
                for r in _reads(word):
                    # Sorted: which variable stands for the group (and so its name) must not depend
                    # on the order of a set, so that rust/src/ispc_translate.rs gives the same text.
                    first, *rest = sorted(self.reach[pc][r])
                    for other in rest:
                        self.parent[self.find(other)] = self.find(first)

    def find(self, d):
        while self.parent.get(d, d) != d:
            d = self.parent[d]
        return d

    def read(self, pc, r):
        """The variable that holds register `r` before instruction `pc`."""
        return self.find(next(iter(self.reach[pc][r])))

    def written(self, pc):
        return None if _writes(self.p.code[pc]) is None else self.find(pc)

    def alive(self, pc):
        """Variables still needed at `pc`."""
        if pc >= len(self.p.code) or self.reach[pc] is None:
            return set()
        return {self.read(pc, r) for r in self.live[pc]}


def _reachable(nodes, values):
    """Without code no thread can get to (after an endless loop, say): its registers hold nothing."""
    kept = []
    for node in nodes:
        if values.reach[node[1]] is None:
            continue
        if node[0] == "if":
            node = (*node[:2], _reachable(node[2], values), _reachable(node[3], values), *node[4:])
        elif node[0] == "loop":
            node = (*node[:2], _reachable(node[2], values), node[3])
        kept.append(node)
    return kept


def _varying(p, nodes, values):
    """Variables that are not uniform (starts with the thread number, marks until nothing changes)."""
    written = {(w >> 16) & 255 for w in p.code if NAMES[w & 255] in WRITES}
    varying = {values.find(-1)}  # the thread number

    def tested(pc):
        word = p.code[pc]
        return NAMES[word & 255] == "JZ" and values.read(pc, (word >> 8) & 255) in varying

    def exits(body, split):
        """(some threads leave the loop, some threads start the next round) while others go on."""
        leaves = again = False
        for node in body:
            if node[0] in ("break", "continue") and (split or tested(node[1])):
                leaves |= node[0] == "break"
                again |= node[0] == "continue"
            elif node[0] == "if":
                for part in (node[2], node[3]):
                    a, b = exits(part, split or tested(node[1]))
                    leaves, again = leaves | a, again | b
        # Threads that do not take a tested jump back may fall out at the end of the loop.
        return leaves or again, again

    def mark(body, apart):
        """`apart`: variables a thread that is not running here still needs unchanged."""
        for node in body:
            if node[0] == "op":
                d = values.written(node[1])
                if d is None or d in varying:
                    continue
                op, _, a, b = unpack(p.code[node[1]])
                own = any(values.read(node[1], r) in varying for r in _reads(p.code[node[1]]))
                if own or d in apart or (NAMES[op] == "LOAD" and a in written):
                    varying.add(d)
            elif node[0] == "if":
                _, pc, then, other, target, join = node
                split = tested(pc)
                mark(then, apart | values.alive(target) | values.alive(join) if split else apart)
                mark(other, apart | values.alive(join) if split else apart)
            elif node[0] == "loop":
                _, start, inner, end = node
                leaves, again = exits(inner, False)
                mark(inner, apart | (values.alive(end) if leaves else set()) | (values.alive(start) if again else set()))

    before = None
    while before != len(varying):
        before = len(varying)
        mark(nodes, set())
    return varying


def _places(p, nodes, values):
    """{id(node list): variables declared in it}: the innermost block that holds every use."""
    homes, needed_at_start = {}, {}

    def visit(body, path):
        path = path + [id(body)]
        for node in body:
            if node[0] in ("op", "ret", "break", "continue", "if"):
                pc = node[1]
                touched = [values.read(pc, r) for r in _reads(p.code[pc])]
                if node[0] == "op" and values.written(pc) is not None:
                    touched.append(values.written(pc))
                for value in touched:
                    known = homes.get(value, path)
                    common = [a for a, b in zip(known, path) if a == b]
                    homes[value] = common
            if node[0] == "if":
                visit(node[2], path)
                visit(node[3], path)
            elif node[0] == "loop":
                needed_at_start[id(node[2])] = values.alive(node[1])
                visit(node[2], path)

    visit(nodes, [])
    starts = {values.find(-1 - r): r for r in range(p.n_regs)}  # needs its starting value
    places = {}
    for value, path in homes.items():
        if value in starts:
            path = path[:1]
        # Kept from one round of a loop to the next: lives outside that loop.
        cut = next((i for i, block in enumerate(path) if value in needed_at_start.get(block, ())), len(path))
        places.setdefault(path[:cut][-1], []).append(value)
    return places, starts


def _not_floats(p, values):
    """Variables that can hold something else than float results, copies of them and constants.

    x86 leaves its own NaN in a float result, where every backend must show 0x7FFFFFFF. In the
    other variables ("floats") that is put right only where the bits are looked at, not after
    every operation (which took up to three quarters of the time of float loops)."""
    # The thread number and the scalars are any bits; other registers start at 0.
    found = {values.find(-1 - r) for r in range(len(p.scalars) + 1)}
    copies = []
    for pc, word in enumerate(p.code):
        to = None if values.reach[pc] is None else values.written(pc)
        if to is None:
            continue
        op, _, a, _ = unpack(word)
        if NAMES[op] == "MOV":
            copies.append((to, values.read(pc, a)))
        elif NAMES[op] == "CONST":
            if p.consts[a] & 0x7FFFFFFF > 0x7F800000 and p.consts[a] != 0x7FFFFFFF:  # another NaN
                found.add(to)
        elif NAMES[op] not in _ARITH:
            found.add(to)
    before = None
    while before != len(found):
        before = len(found)
        found.update(to for to, source in copies if source in found)
    return found


# NaN results are recognised from their bits: ISPC 1.32 drops a `s != s` test in code where
# some threads of a gang are off (the last, partial gang), leaving x86's own NaN.
PRELUDE = r"""
typedef unsigned int32 u32;
#define HELPERS(Q) \
static inline Q float b2f(Q u32 v) { return floatbits(v); } \
static inline Q u32 f2b(Q float f) { return intbits(f); } \
static inline Q u32 idiv_floor(Q u32 a, Q u32 b) { \
  Q int32 x = (Q int32)a, y = (Q int32)b; \
  Q bool odd = y == 0 || y == -1; \
  Q int32 by = odd ? 1 : y; \
  Q int32 q = x / by; \
  Q int32 m = x - q * by; \
  q = q - ((m != 0 && (m < 0) != (by < 0)) ? 1 : 0); \
  return y == 0 ? 0 : y == -1 ? 0 - a : (Q u32)q; } \
static inline Q u32 imod_floor(Q u32 a, Q u32 b) { \
  Q int32 x = (Q int32)a, y = (Q int32)b; \
  Q bool odd = y == 0 || y == -1; \
  Q int32 by = odd ? 1 : y; \
  Q int32 m = x - (x / by) * by; \
  m = m + ((m != 0 && (m < 0) != (by < 0)) ? by : 0); \
  return odd ? 0 : (Q u32)m; } \
static inline Q u32 udiv_0(Q u32 a, Q u32 b) { Q u32 by = b == 0 ? 1 : b; return b == 0 ? 0 : a / by; } \
static inline Q u32 umod_0(Q u32 a, Q u32 b) { Q u32 by = b == 0 ? 1 : b; return b == 0 ? 0 : a % by; } \
static inline Q u32 f2i(Q float f) { \
  Q bool ok = f >= -2147483648.0f && f < 2147483648.0f; \
  Q float g = ok ? f : 0.0f; return (Q u32)(Q int32)g; } \
static inline Q u32 f2u(Q float f) { \
  Q bool ok = f >= 0.0f && f < 4294967296.0f; \
  Q float g = ok ? f : 0.0f; return (Q u32)g; } \
static inline Q u32 farith(Q float f) { \
  Q u32 r = intbits(f); return (r & 0x7FFFFFFF) > 0x7F800000 ? 0x7FFFFFFF : r; } \
static inline Q u32 fsqrt_c(Q u32 v) { \
  Q u32 r = intbits(sqrt(floatbits(v))); return (r & 0x7FFFFFFF) > 0x7F800000 ? 0x7FC00000 : r; } \
static inline Q u32 bit(Q bool v) { return v ? 1 : 0; } \
static inline Q u32 popc_c(Q u32 v) { return (Q u32)popcnt((Q int32)v); } \
static inline Q int32 byte_c(Q u32 v, uniform int k) { return ((Q int32)(v << (24 - k))) >> 24; } \
static inline Q u32 dp4a_c(Q u32 a, Q u32 b) { \
  return (Q u32)(byte_c(a, 0) * byte_c(b, 0) + byte_c(a, 8) * byte_c(b, 8) \
                 + byte_c(a, 16) * byte_c(b, 16) + byte_c(a, 24) * byte_c(b, 24)); }
HELPERS(uniform)
HELPERS(varying)
"""

_ARITH = ("FADD", "FSUB", "FMUL", "FDIV")
# These give the same result whichever NaN a float they read holds.
_ANY_NAN = frozenset((*_ARITH, "FEQ", "FNE", "FLT", "FLE", "F2I", "F2U", "SQRT"))

_EXPR = {
    "MOV": "{a}", "ADD": "{a} + {b}", "SUB": "{a} - {b}", "MUL": "{a} * {b}",
    "IDIV": "idiv_floor({a}, {b})", "IMOD": "imod_floor({a}, {b})", "UDIV": "udiv_0({a}, {b})",
    "UMOD": "umod_0({a}, {b})",
    **{name: "b2f({a}) %s b2f({b})" % op for name, op in zip(_ARITH, "+-*/")},  # a float: see _not_floats
    **{name: "bit({a} %s {b})" % op for name, op in (("EQ", "=="), ("NE", "!="), ("ULT", "<"), ("ULE", "<="))},
    **{name: "bit((%s){a} %s (%s){b})" % ("{q} int32", op, "{q} int32") for name, op in (("ILT", "<"), ("ILE", "<="))},
    **{name: "bit(b2f({a}) %s b2f({b}))" % op for name, op in
       (("FEQ", "=="), ("FNE", "!="), ("FLT", "<"), ("FLE", "<="))},
    "AND": "{a} & {b}", "OR": "{a} | {b}", "XOR": "{a} ^ {b}",
    "SHL": "{a} << ({b} & 31)", "SHR": "{a} >> ({b} & 31)", "SAR": "({q} u32)(({q} int32){a} >> ({b} & 31))",
    "NOT": "bit({a} == 0)", "FNEG": "{a} ^ 0x80000000",
    "I2F": "f2b(({q} float)({q} int32){a})", "U2F": "f2b(({q} float){a})",
    "F2I": "f2i(b2f({a}))", "F2U": "f2u(b2f({a}))", "SQRT": "fsqrt_c({a})",
    "POPC": "popc_c({a})", "DP4A": "dp4a_c({a}, {b})",
}


# ISPC 1.32 goes wrong where values or conditions equal in all threads (uniform) meet threads
# leaving on their own: a `break` under such a condition ends the loop for the threads that did
# `continue`, a loop every thread has returned from never ends, and uniform variables still
# change after the last thread has left. So if the threads of a gang can ever take different
# ways, everything is written as differing between threads, which is ISPC's ordinary case.
# Only programs whose threads stay together share values, and there it is faster.
class _Everything:
    def __contains__(self, value):
        return True


def _splits(p, nodes, values, varying):
    """Whether some jump can send threads of a gang different ways."""
    for node in nodes:
        if node[0] in ("if", "break", "continue"):
            word = p.code[node[1]]
            if NAMES[word & 255] == "JZ" and values.read(node[1], (word >> 8) & 255) in varying:
                return True
        if node[0] == "if" and (_splits(p, node[2], values, varying) or _splits(p, node[3], values, varying)):
            return True
        if node[0] == "loop" and _splits(p, node[2], values, varying):
            return True
    return False


def translate(p):
    """ISPC source with an exported `span`, called for a range of threads."""
    values = _Values(p)
    nodes = _reachable(tree(p), values)
    varying = _varying(p, nodes, values)
    split = _splits(p, nodes, values, varying)
    if split:
        varying = _Everything()
    every = "if (programIndex >= 0) " if split else ""

    def condition(value):
        return f"(varying u32){name_of(value)}" if split else name_of(value)
    places, starts = _places(p, nodes, values)
    not_floats = _not_floats(p, values)
    lines = [PRELUDE, "static inline void thread(varying u32 tid, const uniform u32 * uniform s, "
             "uniform u32 * uniform * uniform mem, const uniform u32 * uniform len, "
             "uniform u32 * uniform out, uniform int32 * uniform fault) {",
             f"  uniform u32 budget = {p.budget}u;"]
    name_of = lambda v: f"v{v}" if v >= 0 else f"start{-1 - v}"

    def bits(v):
        """Variable `v` where its bits are looked at."""
        return name_of(v) if v in not_floats else f"farith(b2f({name_of(v)}))"

    def kind(*found):
        return "varying" if any(v in varying for v in found) else "uniform"

    def charge(pad):
        # `break`, not only a flag: ends the loop even when no thread is left running in it.
        # Stops at 0: this line also runs after every thread has left, and a budget that wrapped
        # round would let the threads still in the loop go on for billions of rounds.
        return (f"{pad}if ({'(varying u32)' if split else ''}budget == 0) {{ *fault = 1; break; }}\n"
                f"{pad}budget = budget == 0 ? 0 : budget - 1;")

    def operation(pc, pad):
        op, d, a, b = unpack(p.code[pc])
        name, kinds = NAMES[op], KINDS[op]
        to = None if values.written(pc) is None else name_of(values.written(pc))
        if name in _EXPR:
            used = {key: values.read(pc, r) for key, k, r in (("a", kinds[1], a), ("b", kinds[2], b)) if k == "r"}
            # A copy from one float variable to another does not look at the bits.
            keep = name in _ANY_NAN or name == "MOV" and values.written(pc) not in not_floats
            given = {key: name_of(v) if keep else bits(v) for key, v in used.items()}
            # Helpers are overloaded on uniform/varying; a mixed pair must be all varying.
            if len({v in varying for v in used.values()}) == 2 and name in ("IDIV", "IMOD", "UDIV", "UMOD"):
                given = {key: f"(varying u32){text}" for key, text in given.items()}
            text = _EXPR[name].format(q=kind(*used.values()), **given)
            if name in _ARITH:
                text = f"farith({text})" if values.written(pc) in not_floats else f"f2b({text})"
            return [f"{pad}{to} = {text};"]
        if name == "CONST":
            return [f"{pad}{to} = {p.consts[a]}u;"]
        if name == "LEN":
            return [f"{pad}{to} = len[{a}];"]
        if name not in ("LOAD", *WRITES):
            raise ValueError(f"not translated: {name}")
        index = values.read(pc, b)
        # Signed: threads with consecutive indices are loaded as one vector from the first
        # lane's address, even a lane that skipped the load; its t - 1 == 0xFFFFFFFF must be -1.
        i = bits(index)
        cell = f"mem[{a}][(int32){i}]"
        outside = f"any({i} >= len[{a}])" if index in varying and not split else f"{i} >= len[{a}]"
        if name == "LOAD" and index not in varying:
            # No thread may be running here, with an index that means nothing.
            return [f"{pad}if ({outside}) {{ if (lanemask() != 0) *fault = 1; {to} = 0; }} else {to} = {cell};"]
        lines = [f"{pad}if ({outside}) {{ *fault = 1; return; }}"]
        if name == "LOAD":
            return lines + [f"{pad}{to} = {cell};"]
        value = bits(values.read(pc, d))
        if name == "STORE":
            return lines + [f"{pad}{cell} = {value};"]
        # Threads that run together are independent (ispc_cpu.independent), so no two share a word.
        if name == "ATOMIC_ADD":
            return lines + [f"{pad}{cell} = {cell} + {value};"]
        less = "<" if name == "ATOMIC_MIN" else ">"
        cast = "(int32)" if p.arrays[a] == "i32" else ""
        assert name in ATOMICS
        return lines + [f"{pad}if ({cast}{value} {less} {cast}{cell}) {cell} = {value};"]

    def block(body, pad):
        for value in places.get(id(body), ()):
            shape = kind(value)
            if value not in starts:
                lines.append(f"{pad}{shape} u32 {name_of(value)};")
                continue
            r = starts[value]
            begin = "tid" if r == 0 else f"s[{r - 1}]" if r <= len(p.scalars) else "0"
            lines.append(f"{pad}{shape} u32 {name_of(value)} = {begin};")
        for node in body:
            if node[0] == "op":
                lines.extend(operation(node[1], pad))
            elif node[0] == "ret":
                lines.append(f"{pad}out[tid] = {bits(values.read(node[1], (p.code[node[1]] >> 8) & 255))};")
                lines.append(f"{pad}return;")
            elif node[0] in ("break", "continue"):
                pc, inner = node[1], pad
                tested = NAMES[p.code[pc] & 255] == "JZ"
                if tested:
                    lines.append(f"{pad}if ({condition(values.read(pc, (p.code[pc] >> 8) & 255))} == 0) {{")
                    inner = pad + "  "
                if node[0] == "continue":
                    lines.append(charge(inner))
                lines.append(f"{inner}{every}{node[0]};")
                if tested:
                    lines.append(f"{pad}}}")
            elif node[0] == "if":
                _, pc, then, other, _, _ = node
                lines.append(f"{pad}if ({condition(values.read(pc, (p.code[pc] >> 8) & 255))} != 0) {{")
                block(then, pad + "  ")
                if other:
                    lines.append(f"{pad}}} else {{")
                    block(other, pad + "  ")
                lines.append(f"{pad}}}")
            else:
                if split:  # a varying condition: ends when no thread is left
                    lines.append(f"{pad}while (programIndex >= 0) {{")
                else:  # all threads may return inside: then stop going round
                    lines.append(f"{pad}while (true) {{")
                    lines.append(f"{pad}  if (lanemask() == 0) break;")
                block(node[2], pad + "  ")
                if not node[2] or node[2][-1][0] not in ("ret", "break", "continue") or \
                        NAMES[p.code[node[2][-1][1]] & 255] == "JZ":
                    lines.append(f"{pad}  {every}break;")  # falls out of the loop's last conditional jump
                lines.append(f"{pad}}}")

    block(nodes, "  ")
    lines.append("}")
    lines.append("""export uniform int32 span(uniform u32 first, uniform u32 end, const uniform u32 * uniform s,
    uniform u32 * uniform * uniform mem, const uniform u32 * uniform len, uniform u32 * uniform out) {
  uniform int32 fault = 0;
  foreach (t = first ... end) thread((u32)t, s, mem, len, out, &fault);
  return fault;
}""")
    return "\n".join(lines)
