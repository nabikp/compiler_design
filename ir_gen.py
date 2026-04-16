"""
ir_gen.py — Intermediate Representation (IR) Generator
Compiler Project (Option 1)
Python 3.12+

Walks the AST produced by parser.py and emits
Three-Address Code (TAC) instructions.

TAC instruction forms:
  t1 = a OP b        (binary operation)
  t1 = OP a          (unary operation)
  t1 = a             (copy / assignment)
  t1 = a[i]          (array read)
  a[i] = t1          (array write)
  READ a             (read input into a)
  WRITE a            (write a to output)
  IF t1 GOTO L1      (conditional jump if true)
  GOTO L1            (unconditional jump)
  LABEL L1           (jump target)
  PROGRAM_BEGIN name
  PROGRAM_END
"""

from dataclasses import dataclass
from parser import (
    parse_source,
    ProgramNode, VarDeclNode, CompoundStmtNode,
    AssignNode, IfNode, WhileNode, ReadNode, WriteNode,
    BinaryOpNode, UnaryOpNode, IdentifierNode,
    ArrayAccessNode, IntegerNode, StringNode
)


# ─────────────────────────────────────────────
#  TAC Instruction
# ─────────────────────────────────────────────

@dataclass
class TACInstruction:
    op:     str
    arg1:   str | None = None
    arg2:   str | None = None
    result: str | None = None

    def __str__(self) -> str:
        match self.op:

            # Program markers
            case 'PROGRAM_BEGIN':
                return f"PROGRAM_BEGIN {self.arg1}"
            case 'PROGRAM_END':
                return "PROGRAM_END"

            # Label
            case 'LABEL':
                return f"{self.arg1}:"

            # Unconditional jump
            case 'GOTO':
                return f"    GOTO {self.arg1}"

            # Conditional jump  — IF arg1 GOTO label
            case 'IF_TRUE':
                return f"    IF {self.arg1} GOTO {self.result}"
            case 'IF_FALSE':
                return f"    IF_FALSE {self.arg1} GOTO {self.result}"

            # I/O
            case 'READ':
                return f"    READ {self.result}"
            case 'WRITE':
                return f"    WRITE {self.arg1}"

            # Copy:  result = arg1
            case 'COPY':
                return f"    {self.result} = {self.arg1}"

            # Binary op:  result = arg1 OP arg2
            case 'BINOP':
                return f"    {self.result} = {self.arg1} {self.arg2} ???"  # fallback

            # Unary op:  result = OP arg1
            case 'UNARY':
                return f"    {self.result} = {self.arg2} {self.arg1}"

            # Array read:   result = arg1[arg2]
            case 'ARRAY_READ':
                return f"    {self.result} = {self.arg1}[{self.arg2}]"

            # Array write:  result[arg2] = arg1
            case 'ARRAY_WRITE':
                return f"    {self.result}[{self.arg2}] = {self.arg1}"

            # Arithmetic / relational / logical — stored directly as op string
            case _:
                if self.arg2 is not None:
                    return f"    {self.result} = {self.arg1} {self.op} {self.arg2}"
                elif self.arg1 is not None:
                    return f"    {self.result} = {self.op} {self.arg1}"
                else:
                    return f"    {self.op}"


# ─────────────────────────────────────────────
#  IR Generator
# ─────────────────────────────────────────────

class IRGenerator:
    def __init__(self):
        self.instructions: list[TACInstruction] = []
        self._temp_count  = 0    # for t1, t2, t3 …
        self._label_count = 0    # for L1, L2, L3 …

    # ── helpers ──────────────────────────────

    def _new_temp(self) -> str:
        self._temp_count += 1
        return f"t{self._temp_count}"

    def _new_label(self) -> str:
        self._label_count += 1
        return f"L{self._label_count}"

    def _emit(self, instr: TACInstruction):
        self.instructions.append(instr)

    # ── top-level ────────────────────────────

    def generate(self, ast: ProgramNode) -> list[TACInstruction]:
        self._emit(TACInstruction(op='PROGRAM_BEGIN', arg1=ast.name))
        self._gen_compound(ast.body)
        self._emit(TACInstruction(op='PROGRAM_END'))
        return self.instructions

    # ── statements ───────────────────────────

    def _gen_stmt(self, node):
        if node is None:
            return
        match node:
            case CompoundStmtNode():
                self._gen_compound(node)
            case AssignNode():
                self._gen_assign(node)
            case IfNode():
                self._gen_if(node)
            case WhileNode():
                self._gen_while(node)
            case ReadNode():
                self._gen_read(node)
            case WriteNode():
                self._gen_write(node)

    def _gen_compound(self, node: CompoundStmtNode):
        for stmt in node.statements:
            self._gen_stmt(stmt)

    # assignment:  var := expr   or   arr[idx] := expr
    def _gen_assign(self, node: AssignNode):
        val = self._gen_expr(node.value)

        match node.target:
            case IdentifierNode(name=name):
                self._emit(TACInstruction(op='COPY', arg1=val, result=name))

            case ArrayAccessNode(name=name, index=idx_node):
                idx = self._gen_expr(idx_node)
                self._emit(TACInstruction(op='ARRAY_WRITE',
                                          arg1=val, arg2=idx, result=name))

    # if/then/else
    def _gen_if(self, node: IfNode):
        cond = self._gen_expr(node.condition)

        if node.else_stmt is not None:
            # if cond GOTO then_label
            # (fall-through = else)
            then_label = self._new_label()
            end_label  = self._new_label()

            self._emit(TACInstruction(op='IF_TRUE', arg1=cond, result=then_label))
            self._gen_stmt(node.else_stmt)
            self._emit(TACInstruction(op='GOTO', arg1=end_label))
            self._emit(TACInstruction(op='LABEL', arg1=then_label))
            self._gen_stmt(node.then_stmt)
            self._emit(TACInstruction(op='LABEL', arg1=end_label))
        else:
            end_label = self._new_label()
            self._emit(TACInstruction(op='IF_FALSE', arg1=cond, result=end_label))
            self._gen_stmt(node.then_stmt)
            self._emit(TACInstruction(op='LABEL', arg1=end_label))

    # while loop
    def _gen_while(self, node: WhileNode):
        start_label = self._new_label()
        end_label   = self._new_label()

        self._emit(TACInstruction(op='LABEL', arg1=start_label))
        cond = self._gen_expr(node.condition)
        self._emit(TACInstruction(op='IF_FALSE', arg1=cond, result=end_label))
        self._gen_stmt(node.body)
        self._emit(TACInstruction(op='GOTO', arg1=start_label))
        self._emit(TACInstruction(op='LABEL', arg1=end_label))

    # read ( var1, var2, ... )
    def _gen_read(self, node: ReadNode):
        for var in node.variables:
            self._emit(TACInstruction(op='READ', result=var.name))

    # write ( item1, item2, ... )
    def _gen_write(self, node: WriteNode):
        for item in node.items:
            val = self._gen_expr(item)
            self._emit(TACInstruction(op='WRITE', arg1=val))

    # ── expressions ──────────────────────────
    # Each _gen_expr returns the name of the variable/temp
    # that holds the result.

    def _gen_expr(self, node) -> str:
        match node:

            case IntegerNode(value=v):
                return str(v)

            case StringNode(value=v):
                # Store string literals as quoted constants
                return f'"{v}"'

            case IdentifierNode(name=name):
                return name

            case ArrayAccessNode(name=name, index=idx_node):
                idx  = self._gen_expr(idx_node)
                temp = self._new_temp()
                self._emit(TACInstruction(op='ARRAY_READ',
                                          arg1=name, arg2=idx, result=temp))
                return temp

            case UnaryOpNode(op=op, operand=operand):
                val  = self._gen_expr(operand)
                temp = self._new_temp()
                self._emit(TACInstruction(op=f'{op}', arg1=val,
                                          result=temp, arg2=None))
                # rewrite as  temp = op val
                # already handled by __str__ default case
                return temp

            case BinaryOpNode(op=op, left=left, right=right):
                l    = self._gen_expr(left)
                r    = self._gen_expr(right)
                temp = self._new_temp()
                self._emit(TACInstruction(op=op, arg1=l, arg2=r, result=temp))
                return temp

            case _:
                return '0'   # safe fallback


# ─────────────────────────────────────────────
#  Output helpers
# ─────────────────────────────────────────────

def print_ir(instructions: list[TACInstruction]):
    print("\n─── THREE-ADDRESS CODE (TAC) ────────────────────")
    for instr in instructions:
        print(str(instr))
    print("────────────────────────────────────────────────\n")


def save_ir(instructions: list[TACInstruction], filepath: str = "ir.txt"):
    with open(filepath, 'w') as f:
        f.write("THREE-ADDRESS CODE (TAC)\n")
        f.write("=" * 50 + "\n")
        for instr in instructions:
            f.write(str(instr) + "\n")
    print(f"[✓] IR saved to: {filepath}")


# ─────────────────────────────────────────────
#  Entry point
# ─────────────────────────────────────────────

def generate_ir(source: str):
    """Lex + parse + generate IR. Returns (instructions, all_errors)."""
    ast, parse_errors, lex_errors = parse_source(source)
    all_errors = lex_errors + parse_errors

    if ast is None or all_errors:
        return [], all_errors

    gen          = IRGenerator()
    instructions = gen.generate(ast)
    return instructions, all_errors


def generate_ir_file(source_path: str):
    """Read a file, generate IR, print + save results."""
    with open(source_path) as f:
        source = f.read()

    instructions, errors = generate_ir(source)

    if errors:
        print("─── ERRORS (IR not generated) ───────────────────")
        for e in errors:
            print(f"  {e}")
        print("────────────────────────────────────────────────\n")
        return [], errors

    print_ir(instructions)
    save_ir(instructions)
    return instructions, []


# ─────────────────────────────────────────────
#  Built-in test
# ─────────────────────────────────────────────

if __name__ == "__main__":
    SAMPLE = """\
program example;
var x, y : integer;
var nums : array[10] of integer;
begin
    read(x);
    y := x * 2 + 1;
    if y > 10 then
        write('Big: ', y)
    else
        write('Small: ', y);
    while x > 0 do
    begin
        nums[x] := x * x;
        x := x - 1
    end;
    write('Done')
end.
"""

    print("Source:\n" + "─" * 48)
    print(SAMPLE)
    print("─" * 48)

    instructions, errors = generate_ir(SAMPLE)

    if errors:
        print("ERRORS:")
        for e in errors:
            print(" ", e)
    else:
        print_ir(instructions)
        save_ir(instructions)
