// Desugarer and helper inliner for TypeScript/JavaScript SynBit kernels.
// Mirrors synbit/inline.py and synbit/desugar.py so the Rust compiler sees
// the exact same simplified AST JSON structure.

import {
  ARRAY_TYPES,
  SCALAR_TYPES,
  cloneNode,
  pyArg,
  pyAssign,
  pyAugAssign,
  pyBinOp,
  pyBoolOp,
  pyBreak,
  pyCall,
  pyCompare,
  pyContinue,
  pyExprStmt,
  pyFloat,
  pyFunctionDef,
  pyIf,
  pyInt,
  pyName,
  pyReturn,
  pySharedDecl,
  pySubscript,
  pyUnaryOp,
  pyWhile,
  walkAst,
  type PyAstNode,
} from "./ast.ts";
import { MATHLIB_FUNCTIONS } from "./mathlib.ts";
import { parseJsModule, type JsExpr, type JsFunction, type JsStmt } from "./parser.ts";

export class DesugarError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "DesugarError";
  }
}

function isKernel(fn: JsFunction): boolean {
  return fn.params.length > 0 && fn.params[0].type === "index";
}

function splitModule(functions: JsFunction[]): {
  kernel: JsFunction;
  helpers: Map<string, JsFunction>;
} {
  const kernels = functions.filter(isKernel);
  if (kernels.length !== 1) {
    throw new DesugarError(
      "expected exactly one kernel: a function whose first parameter has type `index`"
    );
  }
  const kernel = kernels[0];
  const helpers = new Map<string, JsFunction>();
  for (const fn of functions) {
    if (fn === kernel) continue;
    if (helpers.has(fn.name) || fn.name === kernel.name) {
      throw new DesugarError(`two functions have the same name '${fn.name}'`);
    }
    helpers.set(fn.name, fn);
  }
  return { kernel, helpers };
}

function checkHelperSignature(fn: JsFunction): { kinds: string[]; returnsValue: boolean } {
  const kinds: string[] = [];
  for (const p of fn.params) {
    if (!SCALAR_TYPES.has(p.type) && !ARRAY_TYPES.has(p.type)) {
      throw new DesugarError(
        `${fn.name}: parameter ${p.name} must have type i32/u32/f32/i32s/u32s/f32s`
      );
    }
    kinds.push(p.type);
  }
  if (fn.returns === "none") {
    return { kinds, returnsValue: false };
  }
  if (SCALAR_TYPES.has(fn.returns)) {
    return { kinds, returnsValue: true };
  }
  throw new DesugarError(`${fn.name}: return type must be i32, u32, f32 or void`);
}

function exprHasFaultRisk(expr: JsExpr): boolean {
  switch (expr.kind) {
    case "subscript":
      return true;
    case "binop":
      return exprHasFaultRisk(expr.left) || exprHasFaultRisk(expr.right);
    case "unary":
      return exprHasFaultRisk(expr.operand);
    case "compare":
      return exprHasFaultRisk(expr.left) || exprHasFaultRisk(expr.right);
    case "boolop":
      return expr.values.some(exprHasFaultRisk);
    case "call":
      return expr.args.some(exprHasFaultRisk);
    case "ternary":
      return (
        exprHasFaultRisk(expr.test) ||
        exprHasFaultRisk(expr.whenTrue) ||
        exprHasFaultRisk(expr.whenFalse)
      );
    default:
      return false;
  }
}

function helperMayFault(
  fn: JsFunction,
  helpers: Map<string, JsFunction>,
  seen: Set<string> = new Set()
): boolean {
  const checkExpr = (e: JsExpr): boolean => {
    if (e.kind === "subscript") return true;
    if (e.kind === "call") {
      const other = helpers.get(e.name);
      if (other && !seen.has(other.name)) {
        const nextSeen = new Set(seen);
        nextSeen.add(fn.name);
        if (helperMayFault(other, helpers, nextSeen)) return true;
      }
      return e.args.some(checkExpr);
    }
    if (e.kind === "binop" || e.kind === "compare") {
      return checkExpr(e.left) || checkExpr(e.right);
    }
    if (e.kind === "unary") return checkExpr(e.operand);
    if (e.kind === "boolop") return e.values.some(checkExpr);
    if (e.kind === "ternary") {
      return checkExpr(e.test) || checkExpr(e.whenTrue) || checkExpr(e.whenFalse);
    }
    return false;
  };

  const checkStmts = (stmts: JsStmt[]): boolean => {
    for (const s of stmts) {
      if (s.kind === "while" || s.kind === "for") return true;
      if (s.kind === "if") {
        if (checkExpr(s.test) || checkStmts(s.body) || checkStmts(s.orelse)) return true;
      } else if (s.kind === "assign") {
        if (checkExpr(s.target) || checkExpr(s.value)) return true;
      } else if (s.kind === "return" && s.value) {
        if (checkExpr(s.value)) return true;
      } else if (s.kind === "expr") {
        if (checkExpr(s.value)) return true;
      }
    }
    return false;
  };
  return checkStmts(fn.body);
}

function helperWritesArrays(fn: JsFunction): boolean {
  const checkExpr = (e: JsExpr): boolean => {
    if (e.kind === "call") {
      if (e.name.startsWith("atomic_")) return true;
      return e.args.some(checkExpr);
    }
    if (e.kind === "binop" || e.kind === "compare") {
      return checkExpr(e.left) || checkExpr(e.right);
    }
    if (e.kind === "unary") return checkExpr(e.operand);
    if (e.kind === "boolop") return e.values.some(checkExpr);
    if (e.kind === "ternary") {
      return checkExpr(e.test) || checkExpr(e.whenTrue) || checkExpr(e.whenFalse);
    }
    return false;
  };
  const checkStmts = (stmts: JsStmt[]): boolean => {
    for (const s of stmts) {
      if (s.kind === "assign") {
        if (s.target.kind === "subscript") return true;
        if (checkExpr(s.value)) return true;
      } else if (s.kind === "if") {
        if (checkStmts(s.body) || checkStmts(s.orelse)) return true;
      } else if (s.kind === "while" || s.kind === "for") {
        if (checkStmts(s.body)) return true;
      } else if (s.kind === "expr") {
        if (checkExpr(s.value)) return true;
      }
    }
    return false;
  };
  return checkStmts(fn.body);
}

function alwaysReturns(stmts: JsStmt[]): boolean {
  const last = stmts[stmts.length - 1];
  if (!last) return false;
  if (last.kind === "return") return last.value !== null;
  if (last.kind === "if") {
    return alwaysReturns(last.body) && alwaysReturns(last.orelse);
  }
  return false;
}

function collectAssignedNames(stmts: JsStmt[], out: Set<string>): void {
  for (const s of stmts) {
    if (s.kind === "assign" && s.target.kind === "name") {
      out.add(s.target.id);
    } else if (s.kind === "for") {
      out.add(s.target);
      collectAssignedNames(s.body, out);
    } else if (s.kind === "if") {
      collectAssignedNames(s.body, out);
      collectAssignedNames(s.orelse, out);
    } else if (s.kind === "while") {
      collectAssignedNames(s.body, out);
    }
  }
}

function renameJsExpr(
  owner: string,
  expr: JsExpr,
  privateMap: Map<string, string>,
  arrayArgs: Map<string, string>
): JsExpr {
  switch (expr.kind) {
    case "int":
    case "float":
    case "bool":
      return expr;
    case "name": {
      const arr = arrayArgs.get(expr.id);
      if (arr !== undefined) return { kind: "name", id: arr };
      const priv = privateMap.get(expr.id);
      if (priv !== undefined) return { kind: "name", id: priv };
      throw new DesugarError(
        `${owner}: unknown name ${expr.id} (a helper sees only its parameters and locals)`
      );
    }
    case "subscript": {
      const arr = arrayArgs.get(expr.array);
      if (arr === undefined) {
        throw new DesugarError(
          `${owner}: unknown array ${expr.array} (a helper sees only its parameters and locals)`
        );
      }
      return {
        kind: "subscript",
        array: arr,
        index: renameJsExpr(owner, expr.index, privateMap, arrayArgs),
      };
    }
    case "binop":
      return {
        kind: "binop",
        op: expr.op,
        left: renameJsExpr(owner, expr.left, privateMap, arrayArgs),
        right: renameJsExpr(owner, expr.right, privateMap, arrayArgs),
      };
    case "unary":
      return {
        kind: "unary",
        op: expr.op,
        operand: renameJsExpr(owner, expr.operand, privateMap, arrayArgs),
      };
    case "compare":
      return {
        kind: "compare",
        op: expr.op,
        left: renameJsExpr(owner, expr.left, privateMap, arrayArgs),
        right: renameJsExpr(owner, expr.right, privateMap, arrayArgs),
      };
    case "boolop":
      return {
        kind: "boolop",
        op: expr.op,
        values: expr.values.map((v) => renameJsExpr(owner, v, privateMap, arrayArgs)),
      };
    case "ternary":
      return {
        kind: "ternary",
        test: renameJsExpr(owner, expr.test, privateMap, arrayArgs),
        whenTrue: renameJsExpr(owner, expr.whenTrue, privateMap, arrayArgs),
        whenFalse: renameJsExpr(owner, expr.whenFalse, privateMap, arrayArgs),
      };
    case "call":
      return {
        kind: "call",
        name: expr.name,
        args: expr.args.map((a) => renameJsExpr(owner, a, privateMap, arrayArgs)),
      };
  }
}

function renameJsStmts(
  owner: string,
  stmts: JsStmt[],
  privateMap: Map<string, string>,
  arrayArgs: Map<string, string>
): JsStmt[] {
  return stmts.map((s): JsStmt => {
    switch (s.kind) {
      case "assign":
        return {
          ...s,
          target: renameJsExpr(owner, s.target, privateMap, arrayArgs),
          value: renameJsExpr(owner, s.value, privateMap, arrayArgs),
        };
      case "if":
        return {
          ...s,
          test: renameJsExpr(owner, s.test, privateMap, arrayArgs),
          body: renameJsStmts(owner, s.body, privateMap, arrayArgs),
          orelse: renameJsStmts(owner, s.orelse, privateMap, arrayArgs),
        };
      case "while":
        return {
          ...s,
          test: renameJsExpr(owner, s.test, privateMap, arrayArgs),
          body: renameJsStmts(owner, s.body, privateMap, arrayArgs),
        };
      case "for": {
        const privTarget = privateMap.get(s.target);
        if (!privTarget) {
          throw new DesugarError(`${owner}: unknown loop variable ${s.target}`);
        }
        return {
          ...s,
          target: privTarget,
          start: renameJsExpr(owner, s.start, privateMap, arrayArgs),
          stop: renameJsExpr(owner, s.stop, privateMap, arrayArgs),
          step: renameJsExpr(owner, s.step, privateMap, arrayArgs),
          body: renameJsStmts(owner, s.body, privateMap, arrayArgs),
        };
      }
      case "return":
        return {
          ...s,
          value: s.value ? renameJsExpr(owner, s.value, privateMap, arrayArgs) : null,
        };
      case "expr":
        return {
          ...s,
          value: renameJsExpr(owner, s.value, privateMap, arrayArgs),
        };
      case "shared":
        throw new DesugarError(`${owner}: a shared array is declared in the main function, not in a helper`);
      case "break":
      case "continue":
      case "noop":
        return s;
    }
  });
}

function countReturns(stmts: PyAstNode[]): number {
  let count = 0;
  walkAst(stmts, (n) => {
    if (n._type === "Return") count++;
  });
  return count;
}

function hasReturn(node: PyAstNode): boolean {
  let found = false;
  walkAst(node, (n) => {
    if (n._type === "Return") found = true;
  });
  return found;
}

function checkExits(stmts: PyAstNode[], depth: number): void {
  for (const s of stmts) {
    if ((s._type === "Break" || s._type === "Continue") && depth === 0) {
      throw new DesugarError("break and continue are only allowed inside a loop of the helper");
    }
    if (s._type === "If") {
      checkExits(s.body as PyAstNode[], depth);
      checkExits(s.orelse as PyAstNode[], depth);
    } else if (s._type === "While") {
      checkExits(s.body as PyAstNode[], depth + 1);
    }
  }
}

class ReturnLowerer {
  usedFlag = false;
  private readonly result: string | null;
  private readonly flag: string;

  constructor(result: string | null, flag: string) {
    this.result = result;
    this.flag = flag;
  }

  block(stmts: PyAstNode[], depth: number): PyAstNode[] {
    const out: PyAstNode[] = [];
    for (const s of stmts) {
      out.push(...this.statement(s, depth));
    }
    return out;
  }

  private statement(s: PyAstNode, depth: number): PyAstNode[] {
    if (s._type === "Return") {
      const out: PyAstNode[] = [];
      if (s.value !== null && s.value !== undefined && this.result) {
        out.push(pyAssign(pyName(this.result, "Store"), s.value as PyAstNode));
      }
      if (depth > 0) {
        this.usedFlag = true;
        out.push(pyAssign(pyName(this.flag, "Store"), pyInt(1)));
      }
      out.push(pyBreak());
      return out;
    }
    if ((s._type === "Break" || s._type === "Continue") && depth === 0) {
      throw new DesugarError("break and continue are only allowed inside a loop of the helper");
    }
    if (s._type === "If") {
      const body = this.block(s.body as PyAstNode[], depth);
      const orelse = this.block(s.orelse as PyAstNode[], depth);
      return [pyIf(s.test as PyAstNode, body, orelse)];
    }
    if (s._type === "While") {
      const inner = this.block(s.body as PyAstNode[], depth + 1);
      const out: PyAstNode[] = [pyWhile(s.test as PyAstNode, inner)];
      if (hasReturn(s)) {
        out.push(pyIf(pyName(this.flag, "Load"), [pyBreak()]));
      }
      return out;
    }
    return [s];
  }
}

function lowerReturns(body: PyAstNode[], prefix: string, result: string | null): PyAstNode[] {
  const last = body[body.length - 1];
  if (countReturns(body) === 1 && last?._type === "Return") {
    checkExits(body, 0);
    const tail =
      result && last.value !== null && last.value !== undefined
        ? [pyAssign(pyName(result, "Store"), last.value as PyAstNode)]
        : [];
    return [...body.slice(0, -1), ...tail];
  }
  const flag = `${prefix}_done`;
  const exits = new ReturnLowerer(result, flag);
  const lowered = exits.block(body, 0);
  const setup = exits.usedFlag ? [pyAssign(pyName(flag, "Store"), pyInt(0))] : [];
  return [...setup, pyWhile(pyInt(1), [...lowered, pyBreak()])];
}

function evalConstStep(expr: JsExpr): number {
  if (expr.kind === "int") {
    const n = Number(expr.value);
    if (!Number.isSafeInteger(n) || n === 0) {
      throw new DesugarError("for loop step must be a nonzero integer literal");
    }
    return n;
  }
  if (expr.kind === "unary" && expr.op === "USub") {
    return -evalConstStep(expr.operand);
  }
  throw new DesugarError("for loop step must be a nonzero integer literal");
}

class Rewriter {
  private readonly helpers: Map<string, JsFunction>;
  private readonly allHelpers: Map<string, JsFunction>;
  private active: string[] = [];
  private pre: PyAstNode[] = [];
  private counter = 0;
  private guarded = 0;

  constructor(helpers: Map<string, JsFunction>) {
    this.helpers = helpers;
    this.allHelpers = new Map([...MATHLIB_FUNCTIONS, ...helpers]);
  }

  private fresh(kind: string): string {
    this.counter++;
    return `__sb_${kind}${this.counter}`;
  }

  private lookupHelper(name: string): JsFunction | undefined {
    return this.helpers.get(name) ?? MATHLIB_FUNCTIONS.get(name);
  }

  block(stmts: JsStmt[]): PyAstNode[] {
    const out: PyAstNode[] = [];
    for (const s of stmts) {
      out.push(...this.statement(s));
    }
    return out;
  }

  private statement(s: JsStmt): PyAstNode[] {
    this.pre = [];
    let rewritten: PyAstNode[];
    switch (s.kind) {
      case "for":
        rewritten = this.forLoop(s);
        break;
      case "while":
        rewritten = this.whileLoop(s);
        break;
      case "if": {
        const test = this.expr(s.test);
        const prelude = this.pre;
        this.pre = [];
        const body = this.block(s.body);
        const orelse = this.block(s.orelse);
        rewritten = [...prelude, pyIf(test, body, orelse)];
        break;
      }
      case "expr": {
        if (s.value.kind === "call") {
          const fn = this.lookupHelper(s.value.name);
          if (fn) {
            this.expand(s.value.name, s.value.args, fn);
            rewritten = this.pre;
            break;
          }
        }
        const val = this.expr(s.value);
        rewritten = [...this.pre, pyExprStmt(val)];
        break;
      }
      case "return": {
        const val = s.value ? this.expr(s.value) : null;
        rewritten = [...this.pre, pyReturn(val)];
        break;
      }
      case "break":
        rewritten = [pyBreak()];
        break;
      case "continue":
        rewritten = [pyContinue()];
        break;
      case "noop":
        rewritten = [];
        break;
      case "shared":
        rewritten = [pySharedDecl(s.name, s.elemType, s.words)];
        break;
      case "assign": {
        const target = this.target(s.target);
        const val = this.expr(s.value);
        const node = s.op ? pyAugAssign(target, s.op, val) : pyAssign(target, val);
        rewritten = [...this.pre, node];
        break;
      }
    }
    this.pre = [];
    return rewritten;
  }

  private target(expr: JsExpr): PyAstNode {
    if (expr.kind === "name") {
      return pyName(expr.id, "Store");
    }
    if (expr.kind === "subscript") {
      return pySubscript(expr.array, this.expr(expr.index), "Store");
    }
    throw new DesugarError("unsupported assignment target");
  }

  private whileLoop(s: Extract<JsStmt, { kind: "while" }>): PyAstNode[] {
    const test = this.expr(s.test);
    const prelude = this.pre;
    this.pre = [];
    const body = this.block(s.body);
    if (prelude.length === 0) {
      return [pyWhile(test, body)];
    }
    const leave = pyIf(pyUnaryOp("Not", test), [pyBreak()]);
    return [pyWhile(pyInt(1), [...prelude, leave, ...body])];
  }

  private forLoop(s: Extract<JsStmt, { kind: "for" }>): PyAstNode[] {
    const step = evalConstStep(s.step);
    if ((step > 0 && s.cmp !== "<" && s.cmp !== "<=") || (step < 0 && s.cmp !== ">" && s.cmp !== ">=")) {
      throw new DesugarError(`for loop direction '${s.cmp}' disagrees with step ${step}`);
    }
    const start = this.expr(s.start);
    const stop = this.expr(s.stop);
    const prelude = this.pre;
    this.pre = [];
    const counter = this.fresh("i");
    const end = this.fresh("e");
    const setup = [
      ...prelude,
      pyAssign(pyName(counter, "Store"), start),
      pyAssign(pyName(end, "Store"), stop),
    ];
    const advance = [
      pyAssign(pyName(s.target, "Store"), pyName(counter, "Load")),
      pyAugAssign(pyName(counter, "Store"), "Add", pyInt(step)),
    ];
    const cmpOp =
      s.cmp === "<" ? "Lt" : s.cmp === "<=" ? "LtE" : s.cmp === ">" ? "Gt" : "GtE";
    const test = pyCompare(pyName(counter, "Load"), cmpOp, pyName(end, "Load"));
    const body = this.block(s.body);
    return [...setup, pyWhile(test, [...advance, ...body])];
  }

  private expr(e: JsExpr): PyAstNode {
    switch (e.kind) {
      case "int":
        return pyInt(e.value);
      case "float":
        return pyFloat(e.value);
      case "bool":
        return pyInt(e.value ? 1 : 0);
      case "name":
        return pyName(e.id, "Load");
      case "binop":
        return pyBinOp(this.expr(e.left), e.op, this.expr(e.right));
      case "unary":
        return pyUnaryOp(e.op, this.expr(e.operand));
      case "compare":
        return pyCompare(this.expr(e.left), e.op, this.expr(e.right));
      case "subscript":
        return pySubscript(e.array, this.expr(e.index), "Load");
      case "boolop": {
        const first = this.expr(e.values[0]);
        this.guarded++;
        const rest = e.values.slice(1).map((v) => this.expr(v));
        this.guarded--;
        return pyBoolOp(e.op, [first, ...rest]);
      }
      case "ternary": {
        if (this.guarded > 0 && (exprHasFaultRisk(e.whenTrue) || exprHasFaultRisk(e.whenFalse))) {
          throw new DesugarError("ternary with an array access inside &&/||: assign it to a variable first");
        }
        const test = this.expr(e.test);
        const result = this.fresh("t");
        // Lower branches independently so side-effect preludes stay inside each branch.
        const saved = this.pre;
        this.pre = [];
        const trueVal = this.expr(e.whenTrue);
        const trueBody = [...this.pre, pyAssign(pyName(result, "Store"), trueVal)];
        this.pre = [];
        const falseVal = this.expr(e.whenFalse);
        const falseBody = [...this.pre, pyAssign(pyName(result, "Store"), falseVal)];
        this.pre = saved;
        this.pre.push(pyIf(test, trueBody, falseBody));
        return pyName(result, "Load");
      }
      case "call": {
        const fn = this.lookupHelper(e.name);
        if (fn) {
          const res = this.expand(e.name, e.args, fn);
          if (!res) {
            throw new DesugarError(`${e.name} returns nothing; call it as a statement`);
          }
          return pyName(res, "Load");
        }
        if (e.name === "min" || e.name === "max") {
          if (e.args.length !== 2) {
            throw new DesugarError(`${e.name} takes exactly two positional arguments`);
          }
          const first = this.expr(e.args[0]);
          const second = this.expr(e.args[1]);
          if (this.guarded > 0 && (exprHasFaultRisk(e.args[0]) || exprHasFaultRisk(e.args[1]))) {
            throw new DesugarError(`${e.name} with an array access inside &&/||: assign it to a variable first`);
          }
          const result = this.fresh("m");
          this.pre.push(pyAssign(pyName(result, "Store"), first));
          let other: PyAstNode;
          if (second._type === "Name" || second._type === "Constant") {
            other = second;
          } else {
            const temp = this.fresh("m");
            this.pre.push(pyAssign(pyName(temp, "Store"), second));
            other = pyName(temp, "Load");
          }
          const better = pyCompare(
            cloneNode(other),
            e.name === "min" ? "Lt" : "Gt",
            pyName(result, "Load")
          );
          this.pre.push(pyIf(better, [pyAssign(pyName(result, "Store"), cloneNode(other))]));
          return pyName(result, "Load");
        }
        return pyCall(e.name, e.args.map((a) => this.expr(a)));
      }
    }
  }

  private expand(callName: string, callArgs: JsExpr[], fn: JsFunction): string | null {
    const { kinds, returnsValue } = checkHelperSignature(fn);
    if (callArgs.length !== kinds.length) {
      throw new DesugarError(`${fn.name} takes ${kinds.length} arguments`);
    }
    if (this.active.includes(fn.name)) {
      throw new DesugarError(`${fn.name} calls itself; recursion is not supported`);
    }
    if (returnsValue && helperWritesArrays(fn)) {
      throw new DesugarError(`${fn.name} returns a value, so it may not write arrays`);
    }
    if (
      this.guarded > 0 &&
      (!returnsValue ||
        helperMayFault(fn, this.allHelpers) ||
        callArgs.some(exprHasFaultRisk))
    ) {
      throw new DesugarError(
        `${callName} inside &&/|| could fault: call it first and use the result`
      );
    }

    const arrayArgs = new Map<string, string>();
    const binds: Array<[string, PyAstNode]> = [];
    for (let i = 0; i < fn.params.length; i++) {
      const param = fn.params[i];
      const kind = kinds[i];
      const rawArg = callArgs[i];
      const arg = this.expr(rawArg);
      if (ARRAY_TYPES.has(kind)) {
        if (arg._type !== "Name") {
          throw new DesugarError(`${fn.name}: argument ${param.name} must be an array name`);
        }
        arrayArgs.set(param.name, String(arg.id));
      } else {
        binds.push([param.name, arg]);
      }
    }

    if (returnsValue && !alwaysReturns(fn.body)) {
      throw new DesugarError(`${fn.name}: every path must end in a return`);
    }

    const prefix = this.fresh(fn.name);
    const stored = new Set<string>();
    collectAssignedNames(fn.body, stored);
    const scalarParams = fn.params
      .filter((_, idx) => SCALAR_TYPES.has(kinds[idx]))
      .map((p) => p.name);
    const privateMap = new Map<string, string>();
    for (const name of new Set([...stored, ...scalarParams])) {
      privateMap.set(name, `${prefix}_${name}`);
    }

    const renamedJs = renameJsStmts(fn.name, fn.body, privateMap, arrayArgs);

    const savedPre = this.pre;
    const savedGuarded = this.guarded;
    this.pre = [];
    this.guarded = 0;
    this.active.push(fn.name);
    let bodyAst: PyAstNode[];
    try {
      bodyAst = this.block(renamedJs);
    } finally {
      this.active.pop();
      this.pre = savedPre;
      this.guarded = savedGuarded;
    }

    const resultName = returnsValue ? `${prefix}_result` : null;
    const lowered = lowerReturns(bodyAst, prefix, resultName);

    for (const [paramName, val] of binds) {
      this.pre.push(pyAssign(pyName(privateMap.get(paramName)!, "Store"), val));
    }
    this.pre.push(...lowered);
    return resultName;
  }
}

export function prepareJsTree(source: string): { function: PyAstNode; locals: string[] } {
  const functions = parseJsModule(source);
  const { kernel, helpers } = splitModule(functions);
  const rewriter = new Rewriter(helpers);
  const body = rewriter.block(kernel.body);
  const fnAst = pyFunctionDef(
    kernel.name,
    kernel.params.map((p) => pyArg(p.name, p.type)),
    kernel.returns,
    body
  );

  const locals: string[] = [];
  const seen = new Set<string>();
  // A shared array is not a register (the Python compiler leaves it out too).
  walkAst(fnAst, (n) => {
    if (n._type === "AnnAssign" && (n.value as PyAstNode).func) seen.add(String((n.target as PyAstNode).id));
  });
  walkAst(fnAst, (n) => {
    if (n._type === "Name" && (n.ctx as PyAstNode | undefined)?._type === "Store") {
      const id = String(n.id);
      if (!seen.has(id)) {
        seen.add(id);
        locals.push(id);
      }
    }
  });
  return { function: fnAst, locals };
}
