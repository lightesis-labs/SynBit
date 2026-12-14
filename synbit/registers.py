"""Let values that are never needed at the same time share a register.

The compilers call this only when a kernel does not fit MAX_REGS with one register
per name, so kernels that already fit compile to the same words as before.
rust/src/registers.rs is the same algorithm; both must give identical results.
"""
from .isa import CODE, KINDS, WRITES


def _accesses(name, d, a, b):
    """(registers read, registers written) by one instruction, as bit masks."""
    kinds = KINDS[CODE[name]]
    read = written = 0
    if kinds[0] == "r":
        if name in WRITES or name in ("JZ", "RET", "SSTORE"):
            read |= 1 << d
        else:
            written |= 1 << d
    for kind, operand in zip(kinds[1:3], (a, b)):
        if kind == "r":
            read |= 1 << operand
    return read, written


def _successors(pc, name, a, b):
    if name == "RET":
        return ()
    if name == "JMP":
        return (a | (b << 8),)
    if name == "JZ":
        return (pc + 1, a | (b << 8))
    return (pc + 1,)


def _members(mask):
    while mask:
        lowest = mask & -mask
        yield lowest.bit_length() - 1
        mask ^= lowest


def compact(code, n_params):
    """code: [(name, d, a, b)] over unlimited registers, the first n_params of which
    are set by the runtime and keep their numbers. Returns (new code, register count)."""
    accesses = [_accesses(*instruction) for instruction in code]
    successors = [_successors(pc, name, a, b) for pc, (name, _, a, b) in enumerate(code)]
    live_in = [0] * (len(code) + 1)

    def live_out(pc):
        mask = 0
        for target in successors[pc]:
            mask |= live_in[target]
        return mask

    changed = True
    while changed:
        changed = False
        for pc in range(len(code) - 1, -1, -1):
            read, written = accesses[pc]
            mask = read | (live_out(pc) & ~written)
            if mask != live_in[pc]:
                live_in[pc], changed = mask, True

    neighbours = {}

    def interfere(first, second):
        neighbours.setdefault(first, set()).add(second)
        neighbours.setdefault(second, set()).add(first)

    used = 0
    for pc, (read, written) in enumerate(accesses):
        used |= read | written
        for target in _members(written):
            for other in _members(live_out(pc) & ~written):
                interfere(target, other)
    # parameters, and registers read before any write (they must start at zero)
    at_entry = sorted(set(range(n_params)) | set(_members(live_in[0])))
    for i, first in enumerate(at_entry):
        for second in at_entry[i + 1:]:
            interfere(first, second)

    colour = {register: register for register in range(n_params)}
    for register in _members(used):
        if register in colour:
            continue
        taken = {colour[other] for other in neighbours.get(register, ()) if other in colour}
        colour[register] = next(c for c in range(len(taken) + 1) if c not in taken)

    renamed = []
    for name, d, a, b in code:
        kinds = KINDS[CODE[name]]
        d, a, b = (colour[value] if kind == "r" else value
                   for kind, value in zip(kinds, (d, a, b)))
        renamed.append((name, d, a, b))
    return renamed, max(colour.values()) + 1
