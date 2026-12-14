"""Source-level rewrites shared by the Rust and the Python compiler.

Both compilers see the same simplified tree, so they keep producing identical programs.
  for v in range(stop) / range(start, stop) / range(start, stop, step)   (step: nonzero integer literal)
      becomes a `while` over hidden counters. The counter advances before the body runs, so
      `continue` is safe and assigning to `v` inside the body does not change the iteration
      (both as in Python). `stop` is evaluated once.
  min(a, b) / max(a, b)
      become a short `if` on a temporary. Ties and NaN follow Python: the first argument wins
      unless the second is strictly smaller (min) or larger (max).
  ~x
      becomes `x ^ -1`.
  a, b = x, y
      becomes separate assignments; a value that reads something an earlier target writes goes
      through a temporary first, so `a, b = b, a` swaps as in Python.
Helper functions and the math library (synbit/mathlib.py) are expanded in place (synbit/inline.py).
Calls are hoisted to statements before the one that uses them; in a `while` test they are
re-evaluated each round, and inside the right-hand side of `and` / `or` or a branch of
`a if c else b` they are refused when they could fault (an array access), since hoisting would
evaluate them unconditionally.
Lists are refused here: a thread has registers only.
"""
import ast
import copy

from . import inline, mathlib
from .inline import InlineError


class DesugarError(ValueError):
    def __init__(self, msg, lineno=None):
        text = str(msg)
        if lineno is not None and not text.startswith("line "):
            text = f"line {lineno}: {text}"
        super().__init__(text)
        self.lineno = lineno


def kernel_of(tree: ast.Module) -> ast.FunctionDef:
    """The kernel function of a parsed module, as written (helpers are not expanded)."""
    try:
        return inline.kernel_of(tree)[0]
    except InlineError as e:
        raise DesugarError(str(e), e.lineno) from e


def prepare(tree: ast.Module) -> ast.FunctionDef:
    """The kernel of a parsed module with helpers, loops and min/max rewritten away."""
    try:
        fn, helpers = inline.kernel_of(tree)
        return desugar(fn, helpers)
    except InlineError as e:
        raise DesugarError(str(e), e.lineno) from e


def desugar(fn: ast.FunctionDef, helpers=None) -> ast.FunctionDef:
    rewriter = _Rewriter(helpers or {})
    fn.body = rewriter.block(fn.body)
    return ast.fix_missing_locations(fn)


def is_shared_declaration(s):
    """`tile: f32s = shared(256)`: a shared array of the kernel's thread group."""
    return (isinstance(s, ast.AnnAssign) and isinstance(s.target, ast.Name)
            and isinstance(s.value, ast.Call) and isinstance(s.value.func, ast.Name)
            and s.value.func.id == "shared")


def locals_of(fn):
    """Names assigned in the kernel that need a register (shared arrays do not)."""
    shared = {s.target.id for s in ast.walk(fn) if is_shared_declaration(s)}
    names = (n.id for n in ast.walk(fn) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store))
    return [name for name in dict.fromkeys(names) if name not in shared]


def _name(identifier, ctx=None):
    return ast.Name(identifier, ctx or ast.Load())


def _store(identifier):
    return ast.Name(identifier, ast.Store())


class _Rewriter(ast.NodeTransformer):
    def __init__(self, helpers):
        self.helpers = helpers   # functions written next to the kernel; the math library fills in the rest
        self.active = []         # helpers being expanded now, to refuse recursion
        self.pre = []        # statements that must run before the one being rewritten
        self.counter = 0
        self.guarded = None  # names the construct while inside code that may not run

    def fresh(self, kind):
        self.counter += 1
        return f"__sb_{kind}{self.counter}"

    # ---- expressions ----------------------------------------------------
    def value(self, node):
        return self.visit(node) if node is not None else None

    def only_if_reached(self, node, inside):
        outer, self.guarded = self.guarded, inside
        node = self.visit(node)
        self.guarded = outer
        return node

    def visit_BoolOp(self, node):
        node.values[0] = self.visit(node.values[0])
        node.values[1:] = [self.only_if_reached(v, "and/or") for v in node.values[1:]]
        return node

    def visit_IfExp(self, node):
        node.test = self.visit(node.test)
        node.body = self.only_if_reached(node.body, "a conditional expression")
        node.orelse = self.only_if_reached(node.orelse, "a conditional expression")
        return node

    def visit_UnaryOp(self, node):
        node = self.generic_visit(node)
        if not isinstance(node.op, ast.Invert):
            return node
        return ast.copy_location(ast.BinOp(node.operand, ast.BitXor(), ast.Constant(-1)), node)

    def visit_List(self, node):
        raise DesugarError("a thread has no lists or arrays of its own: use separate variables, pack small values "
                           "into the bits of an integer, or recompute them", node.lineno)

    visit_ListComp = visit_List

    def helper(self, call):
        """The helper this call names, or None for any other call."""
        if not isinstance(call.func, ast.Name):
            return None
        return self.helpers.get(call.func.id) or mathlib.FUNCTIONS.get(call.func.id)

    def expand(self, call, fn):
        """Put the helper's statements in `pre`; returns the name holding its result (None if it has none)."""
        kinds, returns_value = inline.check_signature(fn)
        if call.keywords or len(call.args) != len(kinds):
            raise DesugarError(f"{fn.name} takes {len(kinds)} positional arguments", call.lineno)
        if fn.name in self.active:
            raise DesugarError(f"{fn.name} calls itself; recursion is not supported", call.lineno)
        if returns_value and inline.writes_arrays(fn):
            raise DesugarError(f"{fn.name} returns a value, so it may not write arrays", call.lineno)
        args = [self.visit(a) for a in call.args]
        if self.guarded and (not returns_value or inline.may_fault(fn, {**mathlib.FUNCTIONS, **self.helpers})
                             or any(isinstance(n, ast.Subscript) for a in args for n in ast.walk(a))):
            raise DesugarError(f"{fn.name} inside {self.guarded} could fault: call it first and use the result, "
                               "or use an if statement", call.lineno)
        array_args, binds = {}, []
        prefix = self.fresh(fn.name)
        for param, kind, arg in zip(fn.args.args, kinds, args):
            if kind in inline.ARRAYS:
                if not isinstance(arg, ast.Name):
                    raise DesugarError(f"{fn.name}: argument {param.arg} must be an array name", getattr(arg, "lineno", call.lineno))
                array_args[param.arg] = arg.id
            else:
                binds.append((param.arg, arg))
        private, body, result = inline.instantiate(fn, prefix, kinds, returns_value, array_args)
        saved = self.pre, self.guarded
        self.pre, self.guarded = [], None
        self.active.append(fn.name)
        try:
            expanded = self.block(body)
        finally:
            self.active.pop()
            self.pre, self.guarded = saved
        self.pre.extend(ast.Assign([_store(private[name])], arg, lineno=call.lineno) for name, arg in binds)
        self.pre.extend(expanded)
        return result

    def visit_Call(self, node):
        fn = self.helper(node)
        if fn is not None:
            result = self.expand(node, fn)
            if result is None:
                raise DesugarError(f"{fn.name} returns nothing; call it as a statement", node.lineno)
            return _name(result)
        if not (isinstance(node.func, ast.Name) and node.func.id in ("min", "max")):
            return self.generic_visit(node)
        if len(node.args) != 2 or node.keywords:
            raise DesugarError(f"{node.func.id} takes exactly two positional arguments", node.lineno)
        first, second = (self.visit(a) for a in node.args)
        if self.guarded and any(isinstance(n, ast.Subscript) for a in (first, second) for n in ast.walk(a)):
            raise DesugarError(f"{node.func.id} with an array access inside {self.guarded}: assign it to a variable "
                               "first, or use an if statement", node.lineno)
        result = self.fresh("m")
        self.pre.append(ast.Assign([_store(result)], first, lineno=node.lineno))
        if isinstance(second, (ast.Name, ast.Constant)):
            other = second
        else:
            temp = self.fresh("m")
            self.pre.append(ast.Assign([_store(temp)], second, lineno=node.lineno))
            other = _name(temp)
        better = ast.Compare(_copy(other), [ast.Lt() if node.func.id == "min" else ast.Gt()], [_name(result)])
        self.pre.append(ast.If(better, [ast.Assign([_store(result)], _copy(other), lineno=node.lineno)], [], lineno=node.lineno))
        return _name(result)

    # ---- statements -----------------------------------------------------
    def block(self, statements):
        out = []
        for statement in statements:
            out.extend(self.statement(statement))
        return out

    def statement(self, s):
        self.pre = []
        if isinstance(s, ast.For):
            rewritten = self.for_loop(s)
        elif isinstance(s, ast.While):
            rewritten = self.while_loop(s)
        elif isinstance(s, ast.If):
            s.test = self.value(s.test)
            prelude, self.pre = self.pre, []
            s.body, s.orelse = self.block(s.body), self.block(s.orelse)
            rewritten = prelude + [s]
        elif isinstance(s, ast.Expr) and isinstance(s.value, ast.Call) and self.helper(s.value):
            self.expand(s.value, self.helper(s.value))   # called for its effect: no statement of its own is left
            rewritten = self.pre
        elif isinstance(s, ast.Assign) and any(isinstance(t, ast.Tuple) for t in s.targets):
            rewritten = self.assign_several(s)
        else:
            if isinstance(s, ast.Assign):
                s.targets = [self.target(t) for t in s.targets]
            elif isinstance(s, ast.AugAssign):
                s.target = self.target(s.target)
            if getattr(s, "value", None) is not None:
                s.value = self.visit(s.value)
            rewritten = self.pre + [s]
        self.pre = []
        return rewritten

    def target(self, node):
        # only the index of `a[i] = ...` can hold a call; a plain name is left alone
        if isinstance(node, ast.Subscript):
            node.slice = self.value(node.slice)
        return node

    def assign_several(self, s):
        """`a, b = x, y` as separate assignments. All values are worked out before anything is written
        (as in Python): a value gets a temporary only when it reads something an earlier target writes."""
        targets = s.targets[0].elts if len(s.targets) == 1 else None
        values = s.value.elts if isinstance(s.value, ast.Tuple) else None
        if (targets is None or values is None or len(targets) != len(values)
                or not all(isinstance(t, (ast.Name, ast.Subscript)) for t in targets)
                or any(isinstance(v, ast.Starred) for v in values)):
            raise DesugarError("`a, b = x, y` needs plain names or array elements on the left and as many values "
                               "on the right (one tuple, no *rest, no chaining)", s.lineno)
        values = [self.visit(v) for v in values]
        targets = [self.target(t) for t in targets]
        temporaries, writes = [], []
        written_names, written_arrays = set(), set()
        for target, value in zip(targets, values):
            if _reads(value, ast.Name) & written_names or _reads(value, ast.Subscript) & written_arrays:
                temp = self.fresh("t")
                temporaries.append(ast.Assign([_store(temp)], value, lineno=s.lineno))
                value = _name(temp)
            writes.append(ast.Assign([target], value, lineno=s.lineno))
            if isinstance(target, ast.Name):
                written_names.add(target.id)
            else:
                written_arrays.add(target.value.id)
        return self.pre + temporaries + writes

    def while_loop(self, s):
        s.test = self.value(s.test)
        prelude, self.pre = self.pre, []
        body = self.block(s.body)
        if not prelude:
            s.body = body
            return [s]
        # the test needs statements: re-run them every round, then leave when it fails
        leave = ast.If(ast.UnaryOp(ast.Not(), s.test), [ast.Break()], [])
        return [ast.While(ast.Constant(1), prelude + [leave] + body, s.orelse, lineno=s.lineno)]

    def for_loop(self, s):
        call = s.iter
        if s.orelse or not isinstance(s.target, ast.Name):
            raise DesugarError("for needs a plain loop variable and no else", s.lineno)
        if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.func.id == "range"
                and 1 <= len(call.args) <= 3 and not call.keywords):
            raise DesugarError("for supports range(stop), range(start, stop) and range(start, stop, step) only", s.lineno)
        args = [self.value(a) for a in call.args]
        start, stop = (args[0], args[1]) if len(args) > 1 else (ast.Constant(0), args[0])
        step = _step(args[2], s.lineno) if len(args) == 3 else 1
        counter, end = self.fresh("i"), self.fresh("e")
        prelude = self.pre + [ast.Assign([_store(counter)], start, lineno=s.lineno),
                              ast.Assign([_store(end)], stop, lineno=s.lineno)]
        self.pre = []
        advance = [ast.Assign([_store(s.target.id)], _name(counter), lineno=s.lineno),
                   ast.AugAssign(_store(counter), ast.Add(), ast.Constant(step), lineno=s.lineno)]
        test = ast.Compare(_name(counter), [ast.Lt() if step > 0 else ast.Gt()], [_name(end)])
        return prelude + [ast.While(test, advance + self.block(s.body), [], lineno=s.lineno)]


def _reads(node, kind):
    """Names a tree reads (kind Name) or arrays it reads an element of (kind Subscript)."""
    if kind is ast.Name:
        return {n.id for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
    return {n.value.id for n in ast.walk(node) if isinstance(n, ast.Subscript) and isinstance(n.value, ast.Name)}


def _step(node, lineno=None):
    sign = 1
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        sign, node = -1, node.operand
    if not (isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool)
            and node.value != 0):
        raise DesugarError("range step must be a nonzero integer literal", getattr(node, "lineno", lineno))
    return sign * node.value


def _copy(node):
    return copy.deepcopy(node)
