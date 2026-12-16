"""Jump over a linear integer loop by squaring a matrix (same rules as rust/src/compiler/linear_loops.rs).

A loop `while i < bound:` (also <=, >, >=) with a straight-line integer body, in which the values
carried from one round to the next are combined only linearly, is an affine map of those values.
Its matrix is read off by running the body itself on zero and unit states, raised to the power
trips - 1 by squaring, and applied to the start state; the body then runs once more, so every
variable ends exactly as after the plain loop. Arithmetic is modulo 2^32, so the bits are equal.

The jump is taken at run time only when it pays off and the plain loop would not have faulted
(trips <= loop budget), with a counter that does not overflow. Otherwise the plain loop runs.
Only a kernel with a single loop qualifies: the jump spends less budget than the loop, which
another loop could otherwise notice.
"""
import ast

MAX_STATE = 4  # a matrix step costs about n^3 multiplies
MIN_TRIPS = 32  # also the most back edges the jump itself takes
TRIPS_PER_CELL = 16  # the jump starts to pay off after about 16 * n^2 trips
INT_TYPES = ("i32", "u32")
EXPR_OPS = (ast.Add, ast.Sub, ast.Mult, ast.FloorDiv, ast.Mod, ast.BitAnd, ast.BitOr, ast.BitXor,
            ast.LShift, ast.RShift)
STRICT = {ast.Lt: True, ast.LtE: False, ast.Gt: True, ast.GtE: False}


class Plan:
    def __init__(self, counter, bound, step, strict, state):
        self.counter, self.bound, self.step, self.strict, self.state = counter, bound, step, strict, state


def single_loop(fn):
    return sum(isinstance(n, ast.While) for n in ast.walk(fn)) == 1


def _int_literal(node):
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        value = _int_literal(node.operand)
        return None if value is None else -value
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return node.value
    return None


def _statement(s):
    """(target, value) of a plain assignment to a name, or None."""
    if isinstance(s, ast.Assign) and len(s.targets) == 1 and isinstance(s.targets[0], ast.Name):
        return s.targets[0].id, s.value
    if isinstance(s, ast.AugAssign) and isinstance(s.target, ast.Name):
        return s.target.id, ast.BinOp(ast.Name(s.target.id), s.op, s.value)
    if isinstance(s, ast.AnnAssign) and isinstance(s.target, ast.Name) and s.value is not None \
            and isinstance(s.annotation, ast.Name) and s.annotation.id in INT_TYPES:
        return s.target.id, s.value
    return None


def _reads(node, out):
    """Names an integer expression reads, left to right; False if it is not one we understand."""
    if isinstance(node, ast.Constant):
        return type(node.value) is int
    if isinstance(node, ast.Name):
        out.append(node.id)
        return True
    if isinstance(node, ast.BinOp) and isinstance(node.op, EXPR_OPS):
        return _reads(node.left, out) and _reads(node.right, out)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return _reads(node.operand, out)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in INT_TYPES \
            and len(node.args) == 1 and not node.keywords:
        return _reads(node.args[0], out)
    return False


def _depends(node, dep):
    """The carried start values an expression depends on, or None if not linearly."""
    if isinstance(node, ast.Constant):
        return frozenset()
    if isinstance(node, ast.Name):
        return dep.get(node.id, frozenset())
    if isinstance(node, ast.UnaryOp):
        return _depends(node.operand, dep)
    if isinstance(node, ast.Call):
        return _depends(node.args[0], dep)
    a, b = _depends(node.left, dep), _depends(node.right, dep)
    if a is None or b is None:
        return None
    if isinstance(node.op, (ast.Add, ast.Sub)):
        return a | b
    if isinstance(node.op, ast.Mult):
        return None if a and b else a | b
    if isinstance(node.op, ast.LShift):  # x << s is x * 2^s
        return None if b else a
    return None if a or b else a  # anything else only between loop invariants


def _counter_step(assignments, counter):
    values = [value for target, value in assignments if target == counter]
    if len(values) != 1:
        return None
    value = values[0]
    if not (isinstance(value, ast.BinOp) and isinstance(value.op, (ast.Add, ast.Sub))
            and isinstance(value.left, ast.Name) and value.left.id == counter):
        return None
    step = _int_literal(value.right)
    if step is None:
        return None
    return -step if isinstance(value.op, ast.Sub) else step


def analyze(loop, types):
    """A Plan for this `while`, or None. `types` maps the variables defined before it to their type."""
    test = loop.test
    if not (isinstance(test, ast.Compare) and len(test.ops) == 1 and type(test.ops[0]) in STRICT
            and isinstance(test.left, ast.Name)):
        return None
    counter, bound = test.left.id, test.comparators[0]
    assignments = []
    for s in loop.body:
        if isinstance(s, ast.Pass):
            continue
        found = _statement(s)
        if found is None:
            return None
        assignments.append(found)
    written = {target for target, _ in assignments}
    step = _counter_step(assignments, counter)
    ascending = isinstance(test.ops[0], (ast.Lt, ast.LtE))
    if step is None or not 0 < (step if ascending else -step) < 2 ** 31:
        return None
    if not (_int_literal(bound) is not None or isinstance(bound, ast.Name) and bound.id not in written):
        return None
    carried, done = [], set()  # carried: read before written in a round
    for target, value in assignments:
        names = []
        if not _reads(value, names):
            return None
        for name in names:
            if name not in done and name in written:
                if name not in carried:
                    carried.append(name)
            if name not in written and types.get(name) not in INT_TYPES:
                return None
        done.add(target)
    if any(types.get(name) not in INT_TYPES for name in carried) \
            or any(types.get(name, "i32") not in INT_TYPES for name in written):
        return None
    dep = {name: frozenset([name]) for name in carried}
    for target, value in assignments:
        dep[target] = _depends(value, dep)
        if dep[target] is None:
            return None
    others = [name for name in carried if name != counter]
    state = carried if any(counter in dep[name] for name in others) else others
    if len(state) > MAX_STATE:
        return None
    return Plan(counter, bound, step, STRICT[type(test.ops[0])], state)


def emit(c, loop, plan, budget):
    """Guard and jump, before the plain loop. Returns the branch into that loop and the jump past it."""
    n = len(plan.state)

    def new(op, a=0, b=0):
        r = c._reg()
        c.emit(op, r, a, b)
        return r

    def reg(name):
        return c.vars[name][0]

    # every condition is 0 or 1 and cannot fault: one branch keeps the control flow an if / else
    ok, _ = c.expr(loop.test)

    def also(condition):
        nonlocal ok
        ok = new("AND", ok, condition)

    t = c.vars[plan.counter][1]
    bound, _ = c.expr(plan.bound, t)
    i = reg(plan.counter)
    size, ascending = abs(plan.step), plan.step > 0
    signed = t == "i32"
    at_most = "ILE" if signed else "ULE"
    # the counter's last value must not overflow
    room = size - 1 if plan.strict else size
    if ascending:
        limit = (2 ** 31 - 1 if signed else 2 ** 32 - 1) - room
        also(new(at_most, bound, c.literal(limit, t)))
        distance = new("SUB", bound, i)
    else:
        limit = (-2 ** 31 if signed else 0) + room
        also(new(at_most, c.literal(limit, t), bound))
        distance = new("SUB", i, bound)
    stride, one = c.literal(size, "u32"), c.literal(1, "u32")
    whole = new("UDIV", distance, stride)
    if plan.strict:
        trips = new("ADD", whole, new("NE", new("UMOD", distance, stride), c.literal(0, "u32")))
    else:
        trips = new("ADD", whole, one)
    also(new("ULT", c.literal(max(MIN_TRIPS, TRIPS_PER_CELL * n * n), "u32"), trips))
    also(new("ULE", trips, c.literal(budget, "u32")))
    slow = c.emit("JZ", ok)

    rounds = new("SUB", trips, one)  # the last round runs as written
    zero, unit = c.literal(0, "i32"), c.literal(1, "i32")
    start = [new("MOV", reg(name)) for name in plan.state]
    first = None if plan.counter in plan.state else new("MOV", i)
    probes = []
    for probe in range(n + 1):
        for j, name in enumerate(plan.state):
            c.emit("MOV", reg(name), unit if probe == j + 1 else zero)
        c.block(loop.body)
        probes.append([new("MOV", reg(name)) for name in plan.state])
    constant = probes[0]
    matrix = [[new("SUB", probes[col + 1][row], constant[row]) for col in range(n)] for row in range(n)]
    vector = [new("MOV", r) for r in start]

    def apply(rows, v, shift):
        """rows * v + shift"""
        out = []
        for row in range(n):
            total = new("MOV", shift[row])
            for k in range(n):
                c.emit("ADD", total, total, new("MUL", rows[row][k], v[k]))
            out.append(total)
        return out

    if n:
        e = new("MOV", rounds)
        top = len(c.code)
        leave = c.emit("JZ", new("NE", e, c.literal(0, "u32")))
        even = c.emit("JZ", new("AND", e, one))
        for r, value in zip(vector, apply(matrix, vector, constant)):
            c.emit("MOV", r, value)
        c.patch(even, len(c.code))
        columns = [apply(matrix, [matrix[k][col] for k in range(n)], [c.literal(0, "u32")] * n)
                   for col in range(n)]
        shifted = apply(matrix, constant, constant)
        for row in range(n):
            for col in range(n):
                c.emit("MOV", matrix[row][col], columns[col][row])
            c.emit("MOV", constant[row], shifted[row])
        c.emit("SHR", e, e, one)
        c.patch(c.emit("JMP"), top)
        c.patch(leave, len(c.code))
    for name, value in zip(plan.state, vector):
        c.emit("MOV", reg(name), value)
    if first is not None:
        c.emit("ADD", i, first, new("MUL", rounds, c.literal(plan.step, "u32")))
    c.block(loop.body)
    return slow, c.emit("JMP")
