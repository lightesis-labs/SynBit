"""Helper functions for SynBit kernels, expanded in place before compiling.

A module may hold one kernel (its first parameter is annotated `index`) and any number of
helpers: plain functions with scalar (i32 u32 f32) or array (i32s u32s f32s) parameters that
return a scalar or nothing. A call becomes the helper's statements, so the instruction set,
the bitmap and the Rust compiler are untouched and every backend runs the same words.
A helper may pass the thread number on as `index` (a plain i32 inside the helper); when
several functions start with such a parameter, the kernel is the one no other function calls.

Rules, all checked here:
  - a helper sees only its own parameters and locals (no kernel variables, no globals);
  - an array argument must be a plain array name; a scalar argument is evaluated once;
  - parameter types follow the arguments, as the compiler already infers every other type;
  - no recursion; a helper that returns a value must return on every path and may not write
    arrays (the call is hoisted before the statement that uses it, so order would change);
  - a helper that returns nothing is called as a statement.
"""
import ast
import copy

SCALARS = ("i32", "u32", "f32")
ARRAYS = ("i32s", "u32s", "f32s")


class InlineError(ValueError):
    def __init__(self, msg, lineno=None):
        text = str(msg)
        if lineno is not None and not text.startswith("line "):
            text = f"line {lineno}: {text}"
        super().__init__(text)
        self.lineno = lineno


def kernel_candidates(functions):
    """Functions that can be the kernel: the first parameter is `index` and, if several are, nothing else calls it."""
    indexed = [f for f in functions if _is_kernel(f)]
    if len(indexed) < 2:
        return indexed
    called = {n.func.id for f in functions for n in ast.walk(f)
              if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id != f.name}
    return [f for f in indexed if f.name not in called] or indexed


def kernel_of(tree):
    """The kernel of a parsed module, and the other functions by name."""
    functions = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    kernels = kernel_candidates(functions)
    if len(kernels) != 1:
        line = kernels[1].lineno if len(kernels) > 1 else (functions[0].lineno if functions else None)
        raise InlineError("expected exactly one kernel: a function whose first parameter is annotated `index`", line)
    helpers = {}
    for f in functions:
        if f is kernels[0]:
            continue
        if f.name in helpers or f.name == kernels[0].name:
            raise InlineError("two functions have the same name", f.lineno)
        helpers[f.name] = f
    return kernels[0], helpers


def _is_kernel(fn):
    args = fn.args.args
    return bool(args) and isinstance(args[0].annotation, ast.Name) and args[0].annotation.id == "index"


def check_signature(fn):
    """Parameter kinds (scalar or array) and whether the helper returns a value."""
    a = fn.args
    if a.vararg or a.kwarg or a.kwonlyargs or a.defaults or a.posonlyargs:
        raise InlineError(f"{fn.name}: only plain positional parameters are supported", fn.lineno)
    kinds = []
    for arg in a.args:
        kind = arg.annotation.id if isinstance(arg.annotation, ast.Name) else None
        kind = "i32" if kind == "index" else kind
        if kind not in SCALARS + ARRAYS:
            raise InlineError(f"{fn.name}: parameter {arg.arg} must be annotated {'/'.join(SCALARS + ARRAYS)}",
                              getattr(arg, "lineno", fn.lineno))
        kinds.append(kind)
    ret = fn.returns
    if ret is None or (isinstance(ret, ast.Constant) and ret.value is None):
        return kinds, False
    if isinstance(ret, ast.Name) and ret.id in SCALARS:
        return kinds, True
    raise InlineError(f"{fn.name}: return type must be i32, u32, f32 or None", getattr(ret, "lineno", fn.lineno))


def may_fault(fn, helpers, seen=()):
    """True if running the helper could fault or run long: array reads, loops, or a helper that does."""
    for node in ast.walk(fn):
        if isinstance(node, (ast.Subscript, ast.While, ast.For)):
            return True
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            other = helpers.get(node.func.id)
            if other is not None and other.name not in seen and may_fault(other, helpers, seen + (fn.name,)):
                return True
    return False


def writes_arrays(fn):
    for node in ast.walk(fn):
        if isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Store):
            return True
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id.startswith("atomic_"):
            return True
    return False


def instantiate(fn, prefix, kinds, returns_value, array_args):
    """The helper's statements with every name made private to this call.

    Returns (scalar parameter names -> private names, body statements, result name or None).
    `array_args` maps array parameters to the caller's array names.
    """
    stored = {n.id for n in ast.walk(fn) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
    scalars = [a.arg for a, k in zip(fn.args.args, kinds) if k in SCALARS]
    private = {name: f"{prefix}_{name}" for name in stored | set(scalars)}
    renames = {**private, **{name: _Fixed(target) for name, target in array_args.items()}}
    body = [_Rename(fn.name, renames).visit(copy.deepcopy(s)) for s in fn.body]
    if returns_value and not _always_returns(body):
        raise InlineError(f"{fn.name}: every path must end in a return", fn.lineno)
    result = f"{prefix}_result" if returns_value else None
    return {name: private[name] for name in scalars}, _lower_returns(body, prefix, result), result


class _Fixed:
    """A name that is replaced by the caller's array name."""
    def __init__(self, target):
        self.target = target


class _Rename(ast.NodeTransformer):
    def __init__(self, owner, renames):
        self.owner, self.renames = owner, renames

    def visit_Name(self, node):
        target = self.renames.get(node.id)
        if target is None:
            raise InlineError(f"{self.owner}: unknown name {node.id} (a helper sees only its parameters and locals)",
                              getattr(node, "lineno", None))
        return ast.copy_location(ast.Name(target.target if isinstance(target, _Fixed) else target, node.ctx), node)

    def visit_Call(self, node):
        node.args = [self.visit(a) for a in node.args]    # the callee's name is not a variable
        return node

    def visit_AnnAssign(self, node):                      # neither is the type in `x: u32 = v`
        node.target = self.visit(node.target)
        if node.value is not None:
            node.value = self.visit(node.value)
        return node


def _always_returns(body):
    last = body[-1] if body else None
    if isinstance(last, ast.Return):
        return last.value is not None
    return isinstance(last, ast.If) and _always_returns(last.body) and _always_returns(last.orelse)


def _returns(node):
    return any(isinstance(n, ast.Return) for n in ast.walk(node))


def _lower_returns(body, prefix, result):
    """Turn `return v` into an assignment and an exit. One final return needs no loop around it."""
    if sum(isinstance(n, ast.Return) for s in body for n in ast.walk(s)) == 1 and isinstance(body[-1], ast.Return):
        _check_exits(body, 0)
        last = body[-1]
        tail = [ast.Assign([ast.Name(result, ast.Store())], last.value, lineno=last.lineno)] if result else []
        return body[:-1] + tail
    flag = f"{prefix}_done"
    exits = _Exit(result, flag)
    lowered = exits.block(body, 0)
    top_line = getattr(body[0], "lineno", 1) if body else 1
    setup = [ast.Assign([ast.Name(flag, ast.Store())], ast.Constant(0), lineno=top_line)] if exits.used_flag else []
    return setup + [ast.While(ast.Constant(1), lowered + [ast.Break(lineno=top_line)], [], lineno=top_line)]


def _check_exits(statements, depth):
    for s in statements:
        if isinstance(s, (ast.Break, ast.Continue)) and not depth:
            raise InlineError("break and continue are only allowed inside a loop of the helper",
                              getattr(s, "lineno", None))
        for field in ("body", "orelse"):
            inner = getattr(s, field, None)
            if isinstance(inner, list):
                _check_exits(inner, depth + isinstance(s, (ast.While, ast.For)))


class _Exit:
    """Rewrites returns into exits of the one-pass `while` that wraps the helper body."""
    def __init__(self, result, flag):
        self.result, self.flag = result, flag
        self.used_flag = False

    def block(self, statements, depth):
        out = []
        for s in statements:
            out.extend(self.statement(s, depth))
        return out

    def statement(self, s, depth):
        if isinstance(s, ast.Return):
            out = []
            if s.value is not None:
                out.append(ast.Assign([ast.Name(self.result, ast.Store())], s.value, lineno=s.lineno))
            if depth:
                self.used_flag = True
                out.append(ast.Assign([ast.Name(self.flag, ast.Store())], ast.Constant(1), lineno=s.lineno))
            return out + [ast.Break(lineno=s.lineno)]
        if isinstance(s, (ast.Break, ast.Continue)) and not depth:
            raise InlineError("break and continue are only allowed inside a loop of the helper",
                              getattr(s, "lineno", None))
        if isinstance(s, ast.If):
            s.body, s.orelse = self.block(s.body, depth), self.block(s.orelse, depth)
            return [s]
        if isinstance(s, (ast.While, ast.For)):
            had_return = _returns(s)
            s.body = self.block(s.body, depth + 1)
            if not had_return:
                return [s]
            leave = ast.If(ast.Name(self.flag, ast.Load()), [ast.Break()], [], lineno=s.lineno)
            return [s, leave]
        return [s]
