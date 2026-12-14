// Typed constructors for the Python-shaped AST JSON expected by rust/src/compiler.rs.

export type PyAstNode = { _type: string; [key: string]: unknown };

export const SCALAR_TYPES = new Set(["i32", "u32", "f32"]);
export const ARRAY_TYPES = new Set(["i32s", "u32s", "f32s"]);

export function pyName(id: string, ctx: "Load" | "Store" = "Load"): PyAstNode {
  return { _type: "Name", id, ctx: { _type: ctx } };
}

export function pyInt(value: string | number | bigint): PyAstNode {
  return { _type: "Constant", integer: String(value) };
}

export function pyFloat(value: number): PyAstNode {
  const buf = new ArrayBuffer(8);
  const view = new DataView(buf);
  view.setFloat64(0, value, true);
  return { _type: "Constant", float_bits: view.getBigUint64(0, true).toString() };
}

export function pyNone(): PyAstNode {
  return { _type: "Constant", value: null };
}

export function pyAssign(target: PyAstNode, value: PyAstNode): PyAstNode {
  return { _type: "Assign", targets: [target], value };
}

export function pyAugAssign(target: PyAstNode, op: string, value: PyAstNode): PyAstNode {
  return { _type: "AugAssign", target, op: { _type: op }, value };
}

export function pyBinOp(left: PyAstNode, op: string, right: PyAstNode): PyAstNode {
  return { _type: "BinOp", left, op: { _type: op }, right };
}

export function pyUnaryOp(op: string, operand: PyAstNode): PyAstNode {
  return { _type: "UnaryOp", op: { _type: op }, operand };
}

export function pyBoolOp(op: "And" | "Or", values: PyAstNode[]): PyAstNode {
  return { _type: "BoolOp", op: { _type: op }, values };
}

export function pyCompare(left: PyAstNode, op: string, right: PyAstNode): PyAstNode {
  return { _type: "Compare", left, ops: [{ _type: op }], comparators: [right] };
}

export function pySubscript(arrayName: string, slice: PyAstNode, ctx: "Load" | "Store" = "Load"): PyAstNode {
  return { _type: "Subscript", value: pyName(arrayName, "Load"), slice, ctx: { _type: ctx } };
}

export function pyCall(name: string, args: PyAstNode[]): PyAstNode {
  return { _type: "Call", func: pyName(name, "Load"), args, keywords: [] };
}

/** `name: annotation = shared(words)`: an array shared by the threads of a group. */
export function pySharedDecl(name: string, annotation: string, words: number): PyAstNode {
  return {
    _type: "AnnAssign",
    target: pyName(name, "Store"),
    annotation: pyName(annotation, "Load"),
    value: pyCall("shared", [pyInt(words)]),
    simple: 1,
  };
}

export function pyIf(test: PyAstNode, body: PyAstNode[], orelse: PyAstNode[] = []): PyAstNode {
  return { _type: "If", test, body, orelse };
}

export function pyWhile(test: PyAstNode, body: PyAstNode[], orelse: PyAstNode[] = []): PyAstNode {
  return { _type: "While", test, body, orelse };
}

export function pyReturn(value: PyAstNode | null = null): PyAstNode {
  return { _type: "Return", value };
}

export function pyBreak(): PyAstNode {
  return { _type: "Break" };
}

export function pyContinue(): PyAstNode {
  return { _type: "Continue" };
}

export function pyPass(): PyAstNode {
  return { _type: "Pass" };
}

export function pyExprStmt(value: PyAstNode): PyAstNode {
  return { _type: "Expr", value };
}

export function pyArg(name: string, typeName: string): PyAstNode {
  return { _type: "arg", arg: name, annotation: pyName(typeName, "Load") };
}

export function pyFunctionDef(
  name: string,
  args: PyAstNode[],
  returns: string | null,
  body: PyAstNode[]
): PyAstNode {
  return {
    _type: "FunctionDef",
    name,
    args: {
      _type: "arguments",
      posonlyargs: [],
      args,
      vararg: null,
      kwonlyargs: [],
      kw_defaults: [],
      kwarg: null,
      defaults: [],
    },
    body,
    decorator_list: [],
    returns: returns && returns !== "none" && returns !== "void" ? pyName(returns, "Load") : pyNone(),
  };
}

export function cloneNode<T>(node: T): T {
  return JSON.parse(JSON.stringify(node));
}

export function walkAst(node: unknown, visitor: (n: PyAstNode) => void): void {
  if (Array.isArray(node)) {
    for (const item of node) walkAst(item, visitor);
    return;
  }
  if (node && typeof node === "object") {
    const rec = node as Record<string, unknown>;
    if (typeof rec._type === "string") {
      visitor(rec as PyAstNode);
    }
    for (const val of Object.values(rec)) {
      walkAst(val, visitor);
    }
  }
}

export function mapAst(node: unknown, fn: (n: PyAstNode) => PyAstNode): unknown {
  if (Array.isArray(node)) {
    return node.map((item) => mapAst(item, fn));
  }
  if (node && typeof node === "object") {
    const rec = node as Record<string, unknown>;
    const copy: Record<string, unknown> = {};
    for (const [k, v] of Object.entries(rec)) {
      copy[k] = mapAst(v, fn);
    }
    if (typeof copy._type === "string") {
      return fn(copy as PyAstNode);
    }
    return copy;
  }
  return node;
}
