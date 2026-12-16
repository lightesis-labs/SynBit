"""Compile a small typed subset of Python into a SynBit program.

A kernel is one function. Its first parameter is the thread number (`index`),
then scalars (`i32`, `u32`, `f32`) and arrays (`i32s`, `u32s`, `f32s`).
The return value of thread t is written to out[t].

A variable keeps the type it gets first; `x: u32 = v` states it. An integer literal takes the
type of the other operand (i32 when there is none). A shift keeps the type of what is shifted,
whatever integer type the count has.

Shared memory (bitmap v5): `tile: f32s = shared(256)` declares an array of 256 words that
the 256 threads of a group (threads t with the same t // 256) share; it starts at zero.
`tile[i]` reads and `tile[i] = v` writes it (index checked), `len(tile)` is its size and
`barrier()` waits until every thread of the group that has not returned gets there.
"""
import ast
import inspect
import struct
import textwrap

from . import linear_loops
from .desugar import DesugarError, is_shared_declaration, locals_of, prepare
from .isa import ATOMICS, LEGACY_REGS, MAX_REGS, MAX_SHARED, MAX_SHARED_WORDS, Program, pack, verify
from .registers import compact

SCALARS = ("i32", "u32", "f32")
ARRAYS = {"i32s": "i32", "u32s": "u32", "f32s": "f32"}
INT_LIT = "int-literal"  # takes the type of the other operand
ATOMIC_CALLS = {op.lower(): op for op in ATOMICS}


class CompileError(ValueError):
    def __init__(self, msg, lineno=None):
        text = str(msg)
        if lineno is not None and not text.startswith("line "):
            text = f"line {lineno}: {text}"
        super().__init__(text)
        self.lineno = lineno


def mismatch(ta, tb):
    text = f"type mismatch {ta} / {tb} (convert with i32(), u32(), f32()"
    if {ta, tb} == {"i32", "u32"}:
        text += "; a variable first given a plain integer is i32: start it with `x: u32 = 0`"
    return text + ")"


class TooLarge(CompileError):
    """Over a program limit; a smaller translation of the same source may still fit."""


class _Compiler:
    def __init__(self, fn: ast.FunctionDef):
        self.code = []          # [op, d, a, b] lists so jumps can be patched
        self.consts = []
        self.const_regs = {}    # const bits -> register
        self.vars = {}          # name -> (register, type)
        self.arrays = {}        # name -> (slot, element type)
        self.shared = {}        # name -> (shared slot, element type, words)
        self.scalars, self.scalar_names = [], []
        self.loops = []         # (continue patches, break patches)
        self.next_reg = 1
        self.max_reg = 1
        self.line = getattr(fn, "lineno", None)
        args = fn.args.args
        if not args or self._ann(args[0].annotation, self.line) != "index":
            raise CompileError("first parameter must be annotated `index`", self.line)
        self.vars[args[0].arg] = (0, "i32")
        for arg in args[1:]:
            arg_line = getattr(arg, "lineno", self.line)
            t = self._ann(arg.annotation, arg_line)
            if t in SCALARS:
                self.vars[arg.arg] = (self._reg(), t)
                self.scalars.append(t)
                self.scalar_names.append(arg.arg)
            elif t in ARRAYS:
                self.arrays[arg.arg] = (len(self.arrays), ARRAYS[t])
            else:
                raise CompileError(f"parameter {arg.arg}: unknown type {t}", arg_line)
        self.returns = self._ann(fn.returns, self.line)
        if self.returns not in SCALARS + ("none",):
            raise CompileError("return type must be i32, u32, f32 or None", self.line)

    @staticmethod
    def _ann(node, lineno=None):
        if node is None or (isinstance(node, ast.Constant) and node.value is None):
            return "none"
        if isinstance(node, ast.Name):
            return node.id
        if isinstance(node, ast.Constant):
            return node.value
        raise CompileError("unsupported annotation", getattr(node, "lineno", lineno))

    # ---- registers, constants, emission --------------------------------
    def _reg(self):
        # unlimited here; finish() fits the program into MAX_REGS
        r = self.next_reg
        self.next_reg += 1
        self.max_reg = max(self.max_reg, self.next_reg)
        return r

    def emit(self, op, d=0, a=0, b=0):
        self.code.append([op, d, a, b])
        return len(self.code) - 1

    def patch(self, at, target):
        self.code[at][2], self.code[at][3] = target & 255, target >> 8

    def const(self, bits):
        """Register holding this constant (all constants are loaded before the body)."""
        if bits not in self.const_regs:
            self.const_regs[bits] = len(self.consts)
            self.consts.append(bits)
        return ("const", self.const_regs[bits])

    def literal(self, value, t):
        if t == "f32":
            try:
                return self.const(struct.unpack("<I", struct.pack("<f", float(value)))[0])
            except OverflowError as error:
                raise CompileError("literal exceeds f32 range") from error
        return self.const(int(value) & 0xFFFFFFFF)

    # ---- expressions: returns (operand, type) ---------------------------
    def expr(self, node, want=None):
        prev = self.line
        self.line = getattr(node, "lineno", prev)
        try:
            return self._expr(node, want)
        except CompileError as e:
            if e.lineno is None:
                raise CompileError(str(e), self.line) from e
            raise
        finally:
            self.line = prev

    def _expr(self, node, want=None):
        if isinstance(node, ast.Constant):
            v = node.value
            if isinstance(v, float):
                return self.literal(v, "f32"), "f32"
            if isinstance(v, (bool, int)):
                t = want if want in SCALARS else INT_LIT
                return self.literal(v, t if t != INT_LIT else "i32"), t
            raise CompileError("unsupported constant")
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub) \
                and isinstance(node.operand, ast.Constant) and isinstance(node.operand.value, (int, float)):
            return self.expr(ast.Constant(-node.operand.value), want)
        if isinstance(node, ast.Name):
            if node.id not in self.vars:
                raise CompileError(f"unknown variable {node.id}")
            return self.vars[node.id]
        if isinstance(node, ast.BinOp):
            return self.binop(node.op, node.left, node.right, want)
        if isinstance(node, ast.UnaryOp):
            if isinstance(node.op, ast.Not):
                v, _ = self.expr(node.operand)
                return self.unary("NOT", v), "i32"
            v, t = self.expr(node.operand, want)
            if isinstance(node.op, ast.USub):
                if t == "f32":
                    return self.unary("FNEG", v), t
                r = self._reg()
                self.emit("SUB", r, self.literal(0, "i32"), v)
                return r, t
            raise CompileError("unsupported unary operator")
        if isinstance(node, ast.IfExp):
            return self.conditional(node, want)
        if isinstance(node, ast.Compare):
            return self.compare(node), "i32"
        if isinstance(node, ast.BoolOp):
            out, ends = self._reg(), []
            for i, value in enumerate(node.values):
                v, _ = self.expr(value)
                truth = self._reg()
                self.emit("NOT", truth, v)
                self.emit("NOT", out, truth)
                if i + 1 < len(node.values):     # short circuit
                    if isinstance(node.op, ast.And):
                        ends.append(self.emit("JZ", out))
                    else:
                        inv = self._reg()
                        self.emit("NOT", inv, out)
                        ends.append(self.emit("JZ", inv))
            for at in ends:
                self.patch(at, len(self.code))
            return out, "i32"
        if isinstance(node, ast.Subscript):
            kind, slot, t = self.any_array(node.value)
            idx, ti = self.expr(node.slice, "i32")
            if kind == "shared" and ti == "f32":
                raise CompileError("shared array index must be an integer")
            r = self._reg()
            self.emit("SLOAD" if kind == "shared" else "LOAD", r, slot, idx)
            return r, t
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and len(node.args) == 1:
            name = node.func.id
            if name == "len":
                kind, slot, _ = self.any_array(node.args[0])
                if kind == "shared":
                    return self.literal(self.shared[node.args[0].id][2], "i32"), "i32"
                r = self._reg()
                self.emit("LEN", r, slot)
                return r, "i32"
            if name == "popcount":  # number of set bits (opcode 49, bitmap v7)
                return self.unary("POPC", self.bits(node.args[0], name)), "i32"
            if name == "sqrt":  # correctly rounded square root (opcode 45, bitmap v4)
                v, t = self.expr(node.args[0], "f32")
                if t != "f32":
                    v = self.unary("U2F" if t == "u32" else "I2F", v)
                return self.unary("SQRT", v), "f32"
            if name in SCALARS:
                v, t = self.expr(node.args[0])
                t = "i32" if t == INT_LIT else t
                if t == name:
                    return v, t
                if name == "f32":
                    return self.unary("I2F" if t == "i32" else "U2F", v), name
                if t == "f32":
                    return self.unary("F2I" if name == "i32" else "F2U", v), name
                return v, name  # i32 <-> u32 keeps the bits
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "dot4" \
                and len(node.args) == 2 and not node.keywords:  # opcode 50, bitmap v7
            a, b = (self.bits(arg, "dot4") for arg in node.args)
            r = self._reg()
            self.emit("DP4A", r, a, b)
            return r, "i32"
        raise CompileError(f"unsupported expression: {ast.dump(node)[:80]}")

    def bits(self, node, function):
        """The register of an i32 or u32 argument that `function` reads as a bit pattern."""
        v, t = self.expr(node, "i32")
        if t == "f32":
            raise CompileError(f"{function}() takes integers")
        return v

    def unary(self, op, v):
        r = self._reg()
        self.emit(op, r, v)
        return r

    def array(self, node):
        if isinstance(node, ast.Name) and node.id in self.arrays:
            return self.arrays[node.id]
        raise CompileError("expected an array parameter")

    def any_array(self, node):
        """("global", slot, type) for an array parameter, ("shared", slot, type) for a shared array."""
        if isinstance(node, ast.Name) and node.id in self.shared:
            slot, t, _ = self.shared[node.id]
            return "shared", slot, t
        return ("global", *self.array(node))

    def declare_shared(self, s):
        name, t = s.target.id, self._ann(s.annotation)
        call = s.value
        if t not in ARRAYS:
            raise CompileError("a shared array is annotated i32s, u32s or f32s, as in `tile: f32s = shared(256)`")
        if len(call.args) != 1 or call.keywords or not isinstance(call.args[0], ast.Constant) \
                or type(call.args[0].value) is not int:
            raise CompileError("shared() takes one integer literal: the number of elements")
        if name in self.vars or name in self.arrays or name in self.shared:
            raise CompileError(f"{name} is already defined")
        words = call.args[0].value
        total = sum(w for _, _, w in self.shared.values()) + words
        if words < 1 or total > MAX_SHARED_WORDS or len(self.shared) >= MAX_SHARED:
            raise CompileError(f"shared memory holds at most {MAX_SHARED} arrays and "
                               f"{MAX_SHARED_WORDS} elements in total")
        self.shared[name] = (len(self.shared), ARRAYS[t], words)

    def operands(self, left, right, want=None):
        a, ta = self.expr(left, want)
        b, tb = self.expr(right, ta if ta != INT_LIT else want)
        if ta == INT_LIT and tb != INT_LIT:
            a, ta = self.expr(left, tb)
        if ta == INT_LIT:
            ta = tb = "i32"
        if ta != tb:
            raise CompileError(mismatch(ta, tb))
        return a, b, ta

    def shift_operands(self, left, right, want):
        """The result has the type of the value shifted; the count may be any integer."""
        a, ta = self.expr(left, want)
        b, tb = self.expr(right)
        tb = "i32" if tb == INT_LIT else tb
        if ta == INT_LIT:       # `1 << k`: the literal takes the count's type
            a, ta = self.expr(left, tb)
        if ta != tb and "f32" in (ta, tb):
            raise CompileError(mismatch(ta, tb))
        return a, b, ta

    def conditional(self, node, want):
        """`a if c else b`: only the chosen side runs; both sides have one type."""
        cond, _ = self.expr(node.test)
        out = self._reg()
        skip = self.emit("JZ", cond)
        a, ta = self.expr(node.body, want)
        first = self.emit("MOV", out, a)
        end = self.emit("JMP")
        self.patch(skip, len(self.code))
        b, tb = self.expr(node.orelse, want if ta == INT_LIT else ta)
        if ta == INT_LIT and tb != INT_LIT:     # the literal takes the other side's type
            self.code[first][2], ta = self.expr(node.body, tb)
        elif ta == INT_LIT:
            ta = tb = "i32"
        if ta != tb:
            raise CompileError(mismatch(ta, tb))
        self.emit("MOV", out, b)
        self.patch(end, len(self.code))
        return out, ta

    def binop(self, op, left, right, want):
        kind = type(op)
        operands = self.shift_operands if kind in (ast.LShift, ast.RShift) else self.operands
        a, b, t = operands(left, right, want)
        if t == "f32":
            table = {ast.Add: "FADD", ast.Sub: "FSUB", ast.Mult: "FMUL", ast.Div: "FDIV"}
        else:
            signed = t == "i32"
            table = {ast.Add: "ADD", ast.Sub: "SUB", ast.Mult: "MUL",
                     ast.FloorDiv: "IDIV" if signed else "UDIV",
                     ast.Mod: "IMOD" if signed else "UMOD",
                     ast.BitAnd: "AND", ast.BitOr: "OR", ast.BitXor: "XOR",
                     ast.LShift: "SHL", ast.RShift: "SAR" if signed else "SHR"}
        if kind not in table:
            raise CompileError(f"operator {kind.__name__} not supported for {t}")
        r = self._reg()
        self.emit(table[kind], r, a, b)
        return r, t

    def compare(self, node):
        if len(node.ops) != 1:
            raise CompileError("chained comparisons are not supported")
        a, b, t = self.operands(node.left, node.comparators[0])
        kind = type(node.ops[0])
        if kind in (ast.Gt, ast.GtE):
            a, b = b, a
            kind = ast.Lt if kind is ast.Gt else ast.LtE
        prefix = {"i32": "I", "u32": "U", "f32": "F"}[t]
        op = {ast.Eq: "FEQ" if t == "f32" else "EQ", ast.NotEq: "FNE" if t == "f32" else "NE",
              ast.Lt: prefix + "LT", ast.LtE: prefix + "LE"}[kind]
        r = self._reg()
        self.emit(op, r, a, b)
        return r

    # ---- statements -------------------------------------------------------
    def assign(self, name, value_node, declared=None):
        if name in self.shared:
            raise CompileError(f"{name} is a shared array: assign its elements, as in `{name}[i] = v`")
        known = self.vars.get(name)
        if declared is not None:
            if declared not in SCALARS:
                raise CompileError(f"{name} can only be annotated i32, u32 or f32")
            if known and known[1] != declared:
                raise CompileError(f"{name} changes type from {known[1]} to {declared}")
        v, t = self.expr(value_node, known[1] if known else declared)
        t = "i32" if t == INT_LIT else t
        if declared not in (None, t):
            raise CompileError(f"{name} is annotated {declared} but the value is {t} (convert with {declared}())")
        if known and known[1] != t:
            raise CompileError(f"{name} changes type from {known[1]} to {t}")
        if not known and name not in self.locals:
            raise CompileError(f"{name} is reserved for a shared array")
        reg = known[0] if known else self.locals[name]
        self.vars[name] = (reg, t)
        self.emit("MOV", reg, v)

    def block(self, body):
        for stmt in body:
            mark = self.next_reg       # temporaries live for one statement
            self.stmt(stmt)
            self.next_reg = mark

    def store(self, op, array, index, value):
        kind, slot, t = self.any_array(array)
        if kind == "shared":
            if op != "STORE":
                raise CompileError("atomics on shared arrays are not supported")
            op = "SSTORE"
        idx, ti = self.expr(index, "i32")
        if kind == "shared" and ti == "f32":
            raise CompileError("shared array index must be an integer")
        if op in ATOMICS and (t == "f32" or ti == "f32"):
            raise CompileError("atomic requires an integer array and index")
        v, tv = self.expr(value, t)
        if tv not in (t, INT_LIT):
            raise CompileError(f"storing {tv} into {t} array")
        self.emit(op, v, slot, idx)

    def stmt(self, s):
        prev = self.line
        self.line = getattr(s, "lineno", prev)
        try:
            self._stmt(s)
        except CompileError as e:
            if e.lineno is None:
                raise CompileError(str(e), self.line) from e
            raise
        finally:
            self.line = prev

    def _stmt(self, s):
        if isinstance(s, ast.Assign) and len(s.targets) == 1:
            target = s.targets[0]
            if isinstance(target, ast.Name):
                self.assign(target.id, s.value)
            elif isinstance(target, ast.Subscript):
                self.store("STORE", target.value, target.slice, s.value)
            else:
                raise CompileError("unsupported assignment target")
        elif is_shared_declaration(s):
            self.declare_shared(s)
        elif isinstance(s, ast.AnnAssign):
            if not isinstance(s.target, ast.Name) or s.value is None:
                raise CompileError("an annotated assignment needs a name and a value, as in `x: u32 = 0`")
            self.assign(s.target.id, s.value, self._ann(s.annotation))
        elif isinstance(s, ast.Expr) and isinstance(s.value, ast.Call):
            call = s.value
            if isinstance(call.func, ast.Name) and call.func.id == "barrier":
                if call.args or call.keywords:
                    raise CompileError("barrier() takes no arguments")
                self.emit("BARRIER")
                return
            if not isinstance(call.func, ast.Name) or call.func.id not in ATOMIC_CALLS:
                raise CompileError("unsupported statement call")
            if len(call.args) != 3 or call.keywords:
                raise CompileError(f"{call.func.id} takes exactly three positional arguments")
            self.store(ATOMIC_CALLS[call.func.id], *call.args)
        elif isinstance(s, ast.AugAssign):
            load = ast.Name(s.target.id) if isinstance(s.target, ast.Name) else s.target
            self.stmt(ast.Assign([s.target], ast.BinOp(load, s.op, s.value), lineno=s.lineno))
        elif isinstance(s, ast.If):
            cond, _ = self.expr(s.test)
            skip = self.emit("JZ", cond)
            self.block(s.body)
            if s.orelse:
                end = self.emit("JMP")
                self.patch(skip, len(self.code))
                self.block(s.orelse)
                self.patch(end, len(self.code))
            else:
                self.patch(skip, len(self.code))
        elif isinstance(s, ast.While) and not s.orelse:
            types = {name: t for name, (_, t) in self.vars.items()}
            plan = linear_loops.analyze(s, types) if self.jump else None
            slow, past = linear_loops.emit(self, s, plan, self.budget) if plan else (None, None)
            if slow is not None:
                self.patch(slow, len(self.code))
            top = len(self.code)
            cond, _ = self.expr(s.test)
            exit_at = self.emit("JZ", cond)
            self.loops.append(([], []))
            self.block(s.body)
            continues, breaks = self.loops.pop()
            back = self.emit("JMP")
            self.patch(back, top)
            self.patch(exit_at, len(self.code))
            for at in continues:
                self.patch(at, top)
            for at in breaks:
                self.patch(at, len(self.code))
            if past is not None:
                self.patch(past, len(self.code))
        elif isinstance(s, (ast.Break, ast.Continue)) and self.loops:
            self.loops[-1][isinstance(s, ast.Break)].append(self.emit("JMP"))
        elif isinstance(s, ast.Return):
            if s.value is None:
                self.emit("RET")
            else:
                v, t = self.expr(s.value, self.returns)
                if t not in (self.returns, INT_LIT):
                    raise CompileError(f"returning {t}, declared {self.returns}")
                self.emit("RET", v)
        elif isinstance(s, ast.Pass) or (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant)):
            pass
        else:
            raise CompileError(f"unsupported statement: {type(s).__name__}")

    def build(self, fn, budget, jump_linear_loops):
        self.budget = budget
        self.jump = jump_linear_loops and linear_loops.single_loop(fn)
        # reserve one register per local so temporaries never overwrite them
        self.locals = {}
        for name in locals_of(fn):
            if name not in self.vars:
                self.locals[name] = self._reg()
        self.block(fn.body)
        self.emit("RET", 0)
        return self.finish(budget)

    def constants_at_use(self, fresh):
        """self.code with a CONST into a new register (numbered from `fresh`)
        before each instruction, for each distinct constant it reads; jumps
        land on the first load of their target. Same as rust/src/compiler.rs."""
        start, code = [], []
        for op, d, a, b in self.code:
            start.append(len(code))
            if op in ("JMP", "JZ"):
                operands = (d,)
            else:
                operands = (d, a, b)
            loaded = {}
            for x in operands:
                if isinstance(x, tuple) and x[1] not in loaded:
                    loaded[x[1]] = fresh
                    code.append(("CONST", fresh, x[1], 0))
                    fresh += 1
            def reg(x):
                return loaded[x[1]] if isinstance(x, tuple) else x
            if op in ("JMP", "JZ"):
                code.append((op, reg(d), a, b))
            else:
                code.append((op, reg(d), reg(a), reg(b)))
        start.append(len(code))
        for pc, (op, d, a, b) in enumerate(code):
            if op in ("JMP", "JZ"):
                target = start[a | (b << 8)]
                code[pc] = (op, d, target & 255, target >> 8)
        return code

    def finish(self, budget):
        # constants get the registers above everything else; load them up front
        base = self.max_reg
        n = len(self.consts)
        if n > 256:
            raise TooLarge("kernel has too many constants")  # CONST holds an 8-bit index

        def reg(x):
            return base + x[1] if isinstance(x, tuple) else x

        code = [("CONST", base + i, i, 0) for i in range(n)]
        for op, d, a, b in self.code:
            if op in ("JMP", "JZ"):
                target = (a | (b << 8)) + n
                a, b = target & 255, target >> 8
            code.append((op, reg(d), reg(a), reg(b)))
        n_regs = base + n
        if n_regs > LEGACY_REGS:
            code, n_regs = compact(code, 1 + len(self.scalars))
        if n_regs > LEGACY_REGS:
            # Still more than the older formats hold: load each constant just before the
            # instruction that uses it, into a short-lived register, instead of holding
            # them all. Keep that version only if it needs fewer registers.
            again, count = compact(self.constants_at_use(base), 1 + len(self.scalars))
            if count < n_regs:
                code, n_regs = again, count
        if n_regs > MAX_REGS:
            raise TooLarge("kernel needs too many registers")
        words = [pack(*instruction) for instruction in code]
        return verify(Program(words, self.consts, n_regs, self.scalars,
                              [t for _, t in self.arrays.values()], self.returns, budget,
                              self.scalar_names, list(self.arrays),
                              [w for _, _, w in self.shared.values()]))


def compile_source(source, budget=1 << 24):
    tree = ast.parse(textwrap.dedent(source))
    try:
        fn = prepare(tree)
    except DesugarError as e:
        raise CompileError(str(e), e.lineno) from e
    try:
        return _Compiler(fn).build(fn, budget, jump_linear_loops=True)
    except TooLarge:  # the jump needs extra registers and constants
        return _Compiler(fn).build(fn, budget, jump_linear_loops=False)


def compile_kernel(fn, budget=1 << 24):
    return compile_source(inspect.getsource(fn), budget)
