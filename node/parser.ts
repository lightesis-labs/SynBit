// Lexer and recursive-descent parser for a TypeScript/JavaScript kernel subset.
// Produces a clean internal IR (functions, loops, expressions) that desugar.ts
// lowers into the exact Python-shaped AST consumed by rust/src/compiler.rs.

export class CompileSyntaxError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "CompileSyntaxError";
  }
}

type TokKind = "ident" | "int" | "float" | "op" | "eof";

interface Token {
  kind: TokKind;
  value: string;
  line: number;
}

const THREE_CHAR_OPS = new Set(["===", "!==", ">>>", "<<=", ">>="]);
const TWO_CHAR_OPS = new Set([
  "==",
  "!=",
  "<=",
  ">=",
  "&&",
  "||",
  "<<",
  ">>",
  "+=",
  "-=",
  "*=",
  "/=",
  "%=",
  "&=",
  "|=",
  "^=",
  "++",
  "--",
  "=>",
  "**",
]);
const ONE_CHAR_OPS = new Set([
  "+",
  "-",
  "*",
  "/",
  "%",
  "&",
  "|",
  "^",
  "~",
  "!",
  "<",
  ">",
  "=",
  "(",
  ")",
  "{",
  "}",
  "[",
  "]",
  ":",
  ";",
  ",",
  ".",
  "?",
]);

function tokenize(source: string): Token[] {
  const tokens: Token[] = [];
  let i = 0;
  let line = 1;
  const n = source.length;

  while (i < n) {
    const ch = source[i];
    if (ch === " " || ch === "\t" || ch === "\r") {
      i++;
      continue;
    }
    if (ch === "\n") {
      line++;
      i++;
      continue;
    }
    if (ch === "/" && source[i + 1] === "/") {
      i += 2;
      while (i < n && source[i] !== "\n") i++;
      continue;
    }
    if (ch === "/" && source[i + 1] === "*") {
      i += 2;
      while (i < n && !(source[i] === "*" && source[i + 1] === "/")) {
        if (source[i] === "\n") line++;
        i++;
      }
      if (i >= n) throw new CompileSyntaxError(`line ${line}: unterminated block comment`);
      i += 2;
      continue;
    }

    // Numbers: hex/bin/oct/int or float (including leading .5)
    if (
      (ch >= "0" && ch <= "9") ||
      (ch === "." && i + 1 < n && source[i + 1] >= "0" && source[i + 1] <= "9")
    ) {
      const start = i;
      if (ch === "0" && (source[i + 1] === "x" || source[i + 1] === "X")) {
        i += 2;
        while (i < n && /[0-9a-fA-F_]/.test(source[i])) i++;
        const raw = source.slice(start, i).replace(/_/g, "");
        if (raw.length <= 2) throw new CompileSyntaxError(`line ${line}: invalid hex literal`);
        tokens.push({ kind: "int", value: BigInt(raw).toString(10), line });
        continue;
      }
      if (ch === "0" && (source[i + 1] === "b" || source[i + 1] === "B")) {
        i += 2;
        while (i < n && /[01_]/.test(source[i])) i++;
        const raw = source.slice(start, i).replace(/_/g, "");
        if (raw.length <= 2) throw new CompileSyntaxError(`line ${line}: invalid binary literal`);
        tokens.push({ kind: "int", value: BigInt(raw).toString(10), line });
        continue;
      }
      if (ch === "0" && (source[i + 1] === "o" || source[i + 1] === "O")) {
        i += 2;
        while (i < n && /[0-7_]/.test(source[i])) i++;
        const raw = source.slice(start, i).replace(/_/g, "");
        if (raw.length <= 2) throw new CompileSyntaxError(`line ${line}: invalid octal literal`);
        tokens.push({ kind: "int", value: BigInt(raw).toString(10), line });
        continue;
      }
      let isFloat = false;
      while (i < n && /[0-9_]/.test(source[i])) i++;
      if (source[i] === ".") {
        isFloat = true;
        i++;
        while (i < n && /[0-9_]/.test(source[i])) i++;
      }
      if (source[i] === "e" || source[i] === "E") {
        isFloat = true;
        i++;
        if (source[i] === "+" || source[i] === "-") i++;
        const expStart = i;
        while (i < n && /[0-9_]/.test(source[i])) i++;
        if (i === expStart) throw new CompileSyntaxError(`line ${line}: invalid exponent`);
      }
      if (source[i] === "n" && !isFloat) {
        i++;
        const raw = source.slice(start, i - 1).replace(/_/g, "");
        tokens.push({ kind: "int", value: raw, line });
        continue;
      }
      const raw = source.slice(start, i).replace(/_/g, "");
      tokens.push({ kind: isFloat ? "float" : "int", value: raw, line });
      continue;
    }

    if ((ch >= "a" && ch <= "z") || (ch >= "A" && ch <= "Z") || ch === "_" || ch === "$") {
      const start = i;
      i++;
      while (i < n && /[a-zA-Z0-9_$]/.test(source[i])) i++;
      tokens.push({ kind: "ident", value: source.slice(start, i), line });
      continue;
    }

    if (source.slice(i, i + 4) === ">>>=") {
      tokens.push({ kind: "op", value: ">>>=", line });
      i += 4;
      continue;
    }
    const tri = source.slice(i, i + 3);
    if (THREE_CHAR_OPS.has(tri)) {
      tokens.push({ kind: "op", value: tri, line });
      i += 3;
      continue;
    }
    const two = source.slice(i, i + 2);
    if (TWO_CHAR_OPS.has(two)) {
      tokens.push({ kind: "op", value: two, line });
      i += 2;
      continue;
    }
    if (ONE_CHAR_OPS.has(ch)) {
      tokens.push({ kind: "op", value: ch, line });
      i++;
      continue;
    }
    throw new CompileSyntaxError(`line ${line}: unexpected character '${ch}'`);
  }

  tokens.push({ kind: "eof", value: "", line });
  return tokens;
}

export interface JsParam {
  name: string;
  type: string;
}

export interface JsFunction {
  name: string;
  params: JsParam[];
  returns: string;
  body: JsStmt[];
}

export type JsStmt =
  | { kind: "assign"; target: JsExpr; op?: string; value: JsExpr; line: number }
  | { kind: "if"; test: JsExpr; body: JsStmt[]; orelse: JsStmt[]; line: number }
  | { kind: "while"; test: JsExpr; body: JsStmt[]; line: number }
  | {
      kind: "for";
      target: string;
      start: JsExpr;
      cmp: "<" | "<=" | ">" | ">=";
      stop: JsExpr;
      step: JsExpr;
      body: JsStmt[];
      line: number;
    }
  | { kind: "return"; value: JsExpr | null; line: number }
  | { kind: "break"; line: number }
  | { kind: "continue"; line: number }
  | { kind: "noop"; line: number }
  | { kind: "shared"; name: string; elemType: string; words: number; line: number }
  | { kind: "expr"; value: JsExpr; line: number };

export type JsExpr =
  | { kind: "int"; value: string }
  | { kind: "float"; value: number }
  | { kind: "bool"; value: boolean }
  | { kind: "name"; id: string }
  | { kind: "binop"; op: string; left: JsExpr; right: JsExpr }
  | { kind: "unary"; op: string; operand: JsExpr }
  | { kind: "boolop"; op: "And" | "Or"; values: JsExpr[] }
  | { kind: "compare"; op: string; left: JsExpr; right: JsExpr }
  | { kind: "subscript"; array: string; index: JsExpr }
  | { kind: "call"; name: string; args: JsExpr[] }
  | { kind: "ternary"; test: JsExpr; whenTrue: JsExpr; whenFalse: JsExpr };

const TYPE_ALIASES: Record<string, string> = {
  index: "index",
  i32: "i32",
  u32: "u32",
  f32: "f32",
  number: "f32",
  i32s: "i32s",
  u32s: "u32s",
  f32s: "f32s",
  Int32Array: "i32s",
  Uint32Array: "u32s",
  Float32Array: "f32s",
  void: "none",
  none: "none",
  None: "none",
};

const COMPARE_OPS = new Map<string, string>([
  ["===", "Eq"],
  ["==", "Eq"],
  ["!==", "NotEq"],
  ["!=", "NotEq"],
  ["<", "Lt"],
  ["<=", "LtE"],
  [">", "Gt"],
  [">=", "GtE"],
]);

const AUG_OPS = new Map<string, string>([
  ["+=", "Add"],
  ["-=", "Sub"],
  ["*=", "Mult"],
  ["/=", "Div"],
  ["%=", "Mod"],
  ["&=", "BitAnd"],
  ["|=", "BitOr"],
  ["^=", "BitXor"],
  ["<<=", "LShift"],
  [">>=", "RShift"],
  [">>>=", "RShift"],
]);

/** True when a `break` in these statements would leave the enclosing switch (loops own their breaks). */
function hasOwnBreak(stmts: JsStmt[]): boolean {
  return stmts.some((s) => s.kind === "break" || (s.kind === "if" && (hasOwnBreak(s.body) || hasOwnBreak(s.orelse))));
}

class Parser {
  private pos = 0;
  private tmp = 0;
  private readonly tokens: Token[];
  constructor(tokens: Token[]) {
    this.tokens = tokens;
  }

  private peek(offset = 0): Token {
    return this.tokens[Math.min(this.pos + offset, this.tokens.length - 1)];
  }

  private next(): Token {
    const t = this.peek();
    if (t.kind !== "eof") this.pos++;
    return t;
  }

  private at(value: string): boolean {
    return this.peek().value === value && this.peek().kind !== "eof";
  }

  private eat(value: string): boolean {
    if (this.at(value)) {
      this.pos++;
      return true;
    }
    return false;
  }

  private expect(value: string, context?: string): Token {
    const t = this.peek();
    if (t.value !== value || t.kind === "eof") {
      const extra = context ? ` (${context})` : "";
      throw new CompileSyntaxError(`line ${t.line}: expected '${value}'${extra}, got '${t.value || "EOF"}'`);
    }
    this.pos++;
    return t;
  }

  private expectIdent(context?: string): string {
    const t = this.peek();
    if (t.kind !== "ident") {
      const extra = context ? ` (${context})` : "";
      throw new CompileSyntaxError(`line ${t.line}: expected identifier${extra}, got '${t.value || "EOF"}'`);
    }
    this.pos++;
    return t.value;
  }

  private parseTypeName(): string {
    const line = this.peek().line;
    const raw = this.expectIdent("type annotation");
    const mapped = TYPE_ALIASES[raw];
    if (!mapped) {
      throw new CompileSyntaxError(`line ${line}: unknown SynBit type '${raw}'`);
    }
    return mapped;
  }

  parseProgram(): JsFunction[] {
    const functions: JsFunction[] = [];
    while (this.peek().kind !== "eof") {
      while (this.eat(";")) {
        // skip stray semicolons
      }
      if (this.peek().kind === "eof") break;
      this.eat("export");
      if (this.at("function")) {
        functions.push(this.parseFunctionDecl());
      } else if (this.at("const") || this.at("let") || this.at("var")) {
        functions.push(this.parseArrowFunctionDecl());
      } else {
        const t = this.peek();
        throw new CompileSyntaxError(
          `line ${t.line}: top-level declarations must be functions (got '${t.value}')`
        );
      }
    }
    return functions;
  }

  private parseParams(): JsParam[] {
    this.expect("(", "parameter list");
    const params: JsParam[] = [];
    while (!this.at(")")) {
      const name = this.expectIdent("parameter name");
      this.expect(":", `type annotation for '${name}'`);
      const type = this.parseTypeName();
      params.push({ name, type });
      if (!this.eat(",")) break;
    }
    this.expect(")", "parameter list");
    return params;
  }

  private parseFunctionDecl(): JsFunction {
    this.expect("function");
    const name = this.expectIdent("function name");
    const params = this.parseParams();
    let returns = "none";
    if (this.eat(":")) {
      returns = this.parseTypeName();
    }
    const body = this.parseBlock();
    return { name, params, returns, body };
  }

  private parseArrowFunctionDecl(): JsFunction {
    this.next(); // const / let / var
    const name = this.expectIdent("function name");
    this.expect("=", "arrow function");
    const params = this.parseParams();
    let returns = "none";
    if (this.eat(":")) {
      returns = this.parseTypeName();
    }
    this.expect("=>", "arrow function");
    let body: JsStmt[];
    if (this.at("{")) {
      body = this.parseBlock();
    } else {
      const line = this.peek().line;
      const expr = this.parseExpr();
      this.eat(";");
      body = [{ kind: "return", value: expr, line }];
    }
    return { name, params, returns, body };
  }

  private parseBlock(): JsStmt[] {
    this.expect("{");
    const stmts: JsStmt[] = [];
    while (!this.at("}")) {
      if (this.peek().kind === "eof") {
        throw new CompileSyntaxError(`line ${this.peek().line}: unexpected end of file inside block`);
      }
      stmts.push(...this.parseStmtOrBlock());
    }
    this.expect("}");
    return stmts;
  }

  private parseStmtOrBlock(): JsStmt[] {
    if (this.at("{")) return this.parseBlock();
    if (this.eat(";")) return [];
    const stmt = this.parseStmt();
    return Array.isArray(stmt) ? stmt : [stmt];
  }

  private fresh(prefix: string): string {
    return `__${prefix}${++this.tmp}`;
  }

  /** do { body } while (test): a flag makes the first pass skip the test, so `continue` still reaches it. */
  private parseDoWhile(line: number): JsStmt[] {
    const flag = this.fresh("do");
    const body = this.parseStmtOrBlock();
    this.expect("while");
    this.expect("(");
    const test = this.parseExpr();
    this.expect(")");
    this.eat(";");
    const first: JsExpr = { kind: "name", id: flag };
    return [
      { kind: "assign", target: first, value: { kind: "int", value: "1" }, line },
      {
        kind: "while",
        test: { kind: "boolop", op: "Or", values: [first, test] },
        body: [{ kind: "assign", target: first, value: { kind: "int", value: "0" }, line }, ...body],
        line,
      },
    ];
  }

  /**
   * switch (v) { case a: case b: ...; break; default: ... } as an if / else chain. Falling from one
   * group into the next, and a `break` anywhere but the end of a group, are errors rather than guesses.
   */
  private parseSwitch(line: number): JsStmt[] {
    this.expect("(");
    const subject = this.parseExpr();
    this.expect(")");
    this.expect("{");
    const name = this.fresh("sw");
    const groups: { tests: JsExpr[]; isDefault: boolean; body: JsStmt[] }[] = [];
    while (!this.at("}")) {
      if (this.peek().kind === "eof") {
        throw new CompileSyntaxError(`line ${this.peek().line}: unexpected end of file inside switch`);
      }
      const group = { tests: [] as JsExpr[], isDefault: false, body: [] as JsStmt[] };
      while (this.at("case") || this.at("default")) {
        if (this.eat("default")) group.isDefault = true;
        else {
          this.next();
          group.tests.push({
            kind: "compare",
            op: "Eq",
            left: { kind: "name", id: name },
            right: this.parseExpr(),
          });
        }
        this.expect(":");
      }
      if (!group.tests.length && !group.isDefault) {
        throw new CompileSyntaxError(`line ${this.peek().line}: expected 'case' or 'default' inside switch`);
      }
      while (!this.at("case") && !this.at("default") && !this.at("}")) {
        if (this.peek().kind === "eof") {
          throw new CompileSyntaxError(`line ${this.peek().line}: unexpected end of file inside switch`);
        }
        group.body.push(...this.parseStmtOrBlock());
      }
      groups.push(group);
    }
    this.expect("}");
    // No fall-through, so the order of the groups does not matter: `default` is the last else.
    let chain: JsStmt[] = [];
    for (const g of groups.filter((x) => x.isDefault)) chain = this.switchBody(g.body, line);
    for (let i = groups.length - 1; i >= 0; i--) {
      const g = groups[i];
      const last = g.body[g.body.length - 1];
      const ends = last && (last.kind === "break" || last.kind === "return" || last.kind === "continue");
      if (!ends && i < groups.length - 1 && g.body.length) {
        throw new CompileSyntaxError(
          `line ${line}: a switch group must end with break, return or continue (falling through is not supported)`
        );
      }
      if (g.isDefault && !g.tests.length) continue;
      const test: JsExpr = g.tests.length === 1 ? g.tests[0] : { kind: "boolop", op: "Or", values: g.tests };
      chain = [{ kind: "if", test, body: this.switchBody(g.body, line), orelse: chain, line }];
    }
    return [{ kind: "assign", target: { kind: "name", id: name }, value: subject, line }, ...chain];
  }

  private switchBody(body: JsStmt[], line: number): JsStmt[] {
    const last = body[body.length - 1];
    const trimmed = last && last.kind === "break" ? body.slice(0, -1) : body;
    if (hasOwnBreak(trimmed)) {
      throw new CompileSyntaxError(`line ${line}: 'break' inside a switch is only supported as the last statement of a group`);
    }
    return trimmed;
  }

  private parseStmt(): JsStmt | JsStmt[] {
    const t = this.peek();
    if (this.eat("if")) {
      this.expect("(");
      const test = this.parseExpr();
      this.expect(")");
      const body = this.parseStmtOrBlock();
      const orelse = this.eat("else") ? this.parseStmtOrBlock() : [];
      return { kind: "if", test, body, orelse, line: t.line };
    }
    if (this.eat("while")) {
      this.expect("(");
      const test = this.parseExpr();
      this.expect(")");
      const body = this.parseStmtOrBlock();
      return { kind: "while", test, body, line: t.line };
    }
    if (this.eat("for")) {
      return this.parseForStmt(t.line);
    }
    if (this.eat("do")) {
      return this.parseDoWhile(t.line);
    }
    if (this.eat("switch")) {
      return this.parseSwitch(t.line);
    }
    if (this.eat("return")) {
      if (this.at(";") || this.at("}")) {
        this.eat(";");
        return { kind: "return", value: null, line: t.line };
      }
      const value = this.parseExpr();
      this.eat(";");
      return { kind: "return", value, line: t.line };
    }
    if (this.eat("break")) {
      this.eat(";");
      return { kind: "break", line: t.line };
    }
    if (this.eat("continue")) {
      this.eat(";");
      return { kind: "continue", line: t.line };
    }
    if (this.at("let") || this.at("const") || this.at("var")) {
      const kw = this.next().value;
      const name = this.expectIdent("variable name");
      let declaredType: string | null = null;
      if (this.eat(":")) {
        declaredType = this.parseTypeName();
        if (declaredType.endsWith("s") && declaredType !== "index" && this.at("=") ) {
          // `const tile: f32s = shared(256)`: an array shared by the threads of a group.
          this.next();
          const init = this.parseExpr();
          if (init.kind !== "call" || init.name !== "shared" || init.args.length !== 1 || init.args[0].kind !== "int") {
            throw new CompileSyntaxError(
              `line ${t.line}: an array local is declared as \`const ${name}: f32s = shared(256)\` with a literal size`
            );
          }
          this.eat(";");
          return { kind: "shared", name, elemType: declaredType, words: Number(init.args[0].value), line: t.line };
        }
        if (declaredType === "index" || declaredType === "none" || declaredType.endsWith("s")) {
          throw new CompileSyntaxError(`line ${t.line}: local variable cannot have type '${declaredType}'`);
        }
      }
      if (!this.eat("=")) {
        if (kw === "const") {
          throw new CompileSyntaxError(`line ${t.line}: 'const' declaration requires an initializer`);
        }
        this.eat(";");
        return { kind: "noop", line: t.line };
      }
      let value = this.parseExpr();
      if (declaredType) {
        value = { kind: "call", name: declaredType, args: [value] };
      }
      this.eat(";");
      return { kind: "assign", target: { kind: "name", id: name }, value, line: t.line };
    }

    // Prefix ++x / --x as statement
    if (this.at("++") || this.at("--")) {
      const op = this.next().value === "++" ? "Add" : "Sub";
      const name = this.expectIdent("increment target");
      this.eat(";");
      return {
        kind: "assign",
        target: { kind: "name", id: name },
        op,
        value: { kind: "int", value: "1" },
        line: t.line,
      };
    }

    const expr = this.parseExpr();
    if (this.eat("=")) {
      const value = this.parseExpr();
      this.eat(";");
      return { kind: "assign", target: expr, value, line: t.line };
    }
    const aug = AUG_OPS.get(this.peek().value);
    if (aug) {
      this.next();
      const value = this.parseExpr();
      this.eat(";");
      return { kind: "assign", target: expr, op: aug, value, line: t.line };
    }
    if (this.eat("++") || this.eat("--")) {
      const op = this.tokens[this.pos - 1].value === "++" ? "Add" : "Sub";
      this.eat(";");
      return {
        kind: "assign",
        target: expr,
        op,
        value: { kind: "int", value: "1" },
        line: t.line,
      };
    }
    this.eat(";");
    return { kind: "expr", value: expr, line: t.line };
  }

  private parseForStmt(line: number): JsStmt {
    this.expect("(");
    if (this.at("let") || this.at("var")) {
      this.next();
    }
    const target = this.expectIdent("for loop variable");
    if (this.eat(":")) {
      this.parseTypeName();
    }
    this.expect("=", "for loop initializer");
    const start = this.parseExpr();
    this.expect(";", "for loop initializer");

    const condLeft = this.expectIdent("for loop condition");
    if (condLeft !== target) {
      throw new CompileSyntaxError(`line ${line}: for condition must compare loop variable '${target}'`);
    }
    const cmpTok = this.next().value;
    if (cmpTok !== "<" && cmpTok !== "<=" && cmpTok !== ">" && cmpTok !== ">=") {
      throw new CompileSyntaxError(`line ${line}: unsupported for loop comparison '${cmpTok}'`);
    }
    const stop = this.parseExpr();
    this.expect(";", "for loop condition");

    let step: JsExpr;
    if (this.at("++") || this.at("--")) {
      const inc = this.next().value === "++";
      const upd = this.expectIdent("for loop step");
      if (upd !== target) {
        throw new CompileSyntaxError(`line ${line}: for step must update '${target}'`);
      }
      step = { kind: "int", value: inc ? "1" : "-1" };
    } else {
      const upd = this.expectIdent("for loop step");
      if (upd !== target) {
        throw new CompileSyntaxError(`line ${line}: for step must update '${target}'`);
      }
      if (this.eat("++")) {
        step = { kind: "int", value: "1" };
      } else if (this.eat("--")) {
        step = { kind: "int", value: "-1" };
      } else if (this.eat("+=")) {
        step = this.parseExpr();
      } else if (this.eat("-=")) {
        const rhs = this.parseExpr();
        step = { kind: "unary", op: "USub", operand: rhs };
      } else if (this.eat("=")) {
        const lhs = this.expectIdent("for loop step");
        if (lhs !== target) {
          throw new CompileSyntaxError(`line ${line}: for step must update '${target}'`);
        }
        if (this.eat("+")) {
          step = this.parseExpr();
        } else if (this.eat("-")) {
          step = { kind: "unary", op: "USub", operand: this.parseExpr() };
        } else {
          throw new CompileSyntaxError(`line ${line}: unsupported for loop step`);
        }
      } else {
        throw new CompileSyntaxError(`line ${line}: unsupported for loop step`);
      }
    }
    this.expect(")");
    const body = this.parseStmtOrBlock();
    return { kind: "for", target, start, cmp: cmpTok, stop, step, body, line };
  }

  private parseExpr(): JsExpr {
    return this.parseTernary();
  }

  private parseTernary(): JsExpr {
    const test = this.parseOr();
    if (!this.eat("?")) return test;
    const whenTrue = this.parseTernary();
    this.expect(":");
    const whenFalse = this.parseTernary();
    return { kind: "ternary", test, whenTrue, whenFalse };
  }

  private parseOr(): JsExpr {
    const values = [this.parseAnd()];
    while (this.eat("||")) {
      values.push(this.parseAnd());
    }
    return values.length === 1 ? values[0] : { kind: "boolop", op: "Or", values };
  }

  private parseAnd(): JsExpr {
    const values = [this.parseBitOr()];
    while (this.eat("&&")) {
      values.push(this.parseBitOr());
    }
    return values.length === 1 ? values[0] : { kind: "boolop", op: "And", values };
  }

  private parseBitOr(): JsExpr {
    let left = this.parseBitXor();
    while (this.eat("|")) {
      left = { kind: "binop", op: "BitOr", left, right: this.parseBitXor() };
    }
    return left;
  }

  private parseBitXor(): JsExpr {
    let left = this.parseBitAnd();
    while (this.eat("^")) {
      left = { kind: "binop", op: "BitXor", left, right: this.parseBitAnd() };
    }
    return left;
  }

  private parseBitAnd(): JsExpr {
    let left = this.parseEquality();
    while (this.eat("&")) {
      left = { kind: "binop", op: "BitAnd", left, right: this.parseEquality() };
    }
    return left;
  }

  private parseEquality(): JsExpr {
    let left = this.parseRelational();
    while (this.at("===") || this.at("==") || this.at("!==") || this.at("!=")) {
      const op = COMPARE_OPS.get(this.next().value)!;
      left = { kind: "compare", op, left, right: this.parseRelational() };
    }
    return left;
  }

  private parseRelational(): JsExpr {
    let left = this.parseShift();
    while (this.at("<") || this.at("<=") || this.at(">") || this.at(">=")) {
      const op = COMPARE_OPS.get(this.next().value)!;
      left = { kind: "compare", op, left, right: this.parseShift() };
    }
    return left;
  }

  private parseShift(): JsExpr {
    let left = this.parseAdd();
    while (this.at("<<") || this.at(">>") || this.at(">>>")) {
      const tok = this.next().value;
      const op = tok === "<<" ? "LShift" : "RShift";
      let right = this.parseAdd();
      if (tok === ">>>") {
        // Unsigned right shift: ensure operands are treated as u32 when possible.
        left = { kind: "call", name: "u32", args: [left] };
        right = { kind: "call", name: "u32", args: [right] };
      }
      left = { kind: "binop", op, left, right };
    }
    return left;
  }

  private parseAdd(): JsExpr {
    let left = this.parseMul();
    while (this.at("+") || this.at("-")) {
      const op = this.next().value === "+" ? "Add" : "Sub";
      left = { kind: "binop", op, left, right: this.parseMul() };
    }
    return left;
  }

  private parseMul(): JsExpr {
    let left = this.parseUnary();
    while (this.at("*") || this.at("/") || this.at("%")) {
      const tok = this.next().value;
      const op = tok === "*" ? "Mult" : tok === "/" ? "Div" : "Mod";
      left = { kind: "binop", op, left, right: this.parseUnary() };
    }
    return left;
  }

  private parseUnary(): JsExpr {
    if (this.eat("!")) {
      return { kind: "unary", op: "Not", operand: this.parseUnary() };
    }
    if (this.eat("-")) {
      return { kind: "unary", op: "USub", operand: this.parseUnary() };
    }
    if (this.eat("~")) {
      return { kind: "binop", op: "BitXor", left: this.parseUnary(), right: { kind: "int", value: "-1" } };
    }
    if (this.eat("+")) {
      return this.parseUnary();
    }
    let expr = this.parsePostfix();
    if (this.eat("**")) {
      // right-associative, binds tighter than * and /; computed by the pow() library function (f32)
      expr = { kind: "call", name: "pow", args: [expr, this.parseUnary()] };
    }
    while (this.eat("as")) {
      const target = this.parseTypeName();
      if (target !== "i32" && target !== "u32" && target !== "f32") {
        throw new CompileSyntaxError(`line ${this.peek().line}: 'as' only supports i32, u32, or f32`);
      }
      expr = { kind: "call", name: target, args: [expr] };
    }
    return expr;
  }

  private parsePostfix(): JsExpr {
    let expr = this.parsePrimary();
    for (;;) {
      if (this.eat("[")) {
        if (expr.kind !== "name") {
          throw new CompileSyntaxError(`line ${this.peek().line}: subscript target must be an array name`);
        }
        const index = this.parseExpr();
        this.expect("]");
        expr = { kind: "subscript", array: expr.id, index };
      } else if (this.eat(".")) {
        const prop = this.expectIdent("property name");
        if (prop === "length" && expr.kind === "name") {
          expr = { kind: "call", name: "len", args: [expr] };
        } else if (expr.kind === "name" && expr.id === "Math" && this.eat("(")) {
          const args = this.parseArgList();
          if (prop === "imul") {
            if (args.length !== 2) throw new CompileSyntaxError("Math.imul takes 2 arguments");
            expr = { kind: "binop", op: "Mult", left: args[0], right: args[1] };
          } else if (prop === "trunc" && args.length === 1 && args[0].kind === "binop" && args[0].op === "Div") {
            expr = { kind: "binop", op: "FloorDiv", left: args[0].left, right: args[0].right };
          } else {
            expr = { kind: "call", name: prop, args };
          }
        } else if (expr.kind === "name" && expr.id === "Number") {
          if (prop === "POSITIVE_INFINITY") {
            expr = { kind: "binop", op: "Mult", left: { kind: "float", value: 3.0e38 }, right: { kind: "float", value: 10.0 } };
          } else if (prop === "NEGATIVE_INFINITY") {
            expr = { kind: "binop", op: "Sub", left: { kind: "float", value: 0.0 }, right: { kind: "binop", op: "Mult", left: { kind: "float", value: 3.0e38 }, right: { kind: "float", value: 10.0 } } };
          } else if (prop === "NaN") {
            expr = { kind: "binop", op: "Div", left: { kind: "float", value: 0.0 }, right: { kind: "float", value: 0.0 } };
          } else {
            throw new CompileSyntaxError(`line ${this.peek().line}: unsupported Number.${prop}`);
          }
        } else {
          throw new CompileSyntaxError(`line ${this.peek().line}: unsupported property access '.${prop}'`);
        }
      } else if (this.eat("(")) {
        if (expr.kind !== "name") {
          throw new CompileSyntaxError(`line ${this.peek().line}: call target must be a function name`);
        }
        const args = this.parseArgList();
        const name = expr.id;
        if (name === "idiv" || name === "udiv") {
          if (args.length !== 2) throw new CompileSyntaxError(`${name} takes 2 arguments`);
          const a = name === "udiv" ? { kind: "call" as const, name: "u32", args: [args[0]] } : args[0];
          const b = name === "udiv" ? { kind: "call" as const, name: "u32", args: [args[1]] } : args[1];
          expr = { kind: "binop", op: "FloorDiv", left: a, right: b };
        } else if (name === "atomicAdd") {
          expr = { kind: "call", name: "atomic_add", args };
        } else if (name === "atomicMin") {
          expr = { kind: "call", name: "atomic_min", args };
        } else if (name === "atomicMax") {
          expr = { kind: "call", name: "atomic_max", args };
        } else {
          expr = { kind: "call", name, args };
        }
      } else {
        break;
      }
    }
    return expr;
  }

  private parseArgList(): JsExpr[] {
    const args: JsExpr[] = [];
    while (!this.at(")")) {
      args.push(this.parseExpr());
      if (!this.eat(",")) break;
    }
    this.expect(")");
    return args;
  }

  private parsePrimary(): JsExpr {
    const t = this.peek();
    if (this.eat("(")) {
      const expr = this.parseExpr();
      this.expect(")");
      // Support TypeScript `(expr as i32)`? Wait: if someone writes `(x as f32)`, handle `as` inside parens!
      return expr;
    }
    if (t.kind === "int") {
      this.next();
      return { kind: "int", value: t.value };
    }
    if (t.kind === "float") {
      this.next();
      return { kind: "float", value: Number(t.value) };
    }
    if (t.kind === "ident") {
      this.next();
      if (t.value === "true") return { kind: "bool", value: true };
      if (t.value === "false") return { kind: "bool", value: false };
      if (t.value === "Infinity") {
        return { kind: "binop", op: "Mult", left: { kind: "float", value: 3.0e38 }, right: { kind: "float", value: 10.0 } };
      }
      if (t.value === "NaN") {
        return { kind: "binop", op: "Div", left: { kind: "float", value: 0.0 }, right: { kind: "float", value: 0.0 } };
      }
      return { kind: "name", id: t.value };
    }
    throw new CompileSyntaxError(`line ${t.line}: unexpected token '${t.value || "EOF"}'`);
  }
}

export function parseJsModule(source: string): JsFunction[] {
  const tokens = tokenize(source);
  return new Parser(tokens).parseProgram();
}
