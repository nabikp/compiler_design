"""
semantic.py — Semantic Analyzer
Compiler Project (Option 1) — Extended Feature
Python 3.12+

Performs semantic analysis on the AST:
1. Symbol table construction and scope management
2. Undeclared variable detection
3. Duplicate declaration detection
4. Type checking
5. Procedure/function call validation
6. Array bounds awareness
7. Basic type inheritance — integer subtypes

This phase runs AFTER parsing and BEFORE IR generation.
"""

from dataclasses import dataclass, field
from typing import Any
from parser import (
    ProgramNode, VarDeclNode, CompoundStmtNode,
    AssignNode, IfNode, WhileNode, ReadNode, WriteNode,
    BinaryOpNode, UnaryOpNode, IdentifierNode,
    ArrayAccessNode, IntegerNode, StringNode,
    FunctionNode, ProcedureNode, ProcCallNode, ParamNode, TypeNode
)


# ─────────────────────────────────────────────
#  Type System — supports basic type hierarchy
# ─────────────────────────────────────────────
#
#  Type hierarchy (simple inheritance concept):
#
#       ANY
#        |
#      INTEGER
#        |
#    ARRAY_OF_INTEGER
#
#  INTEGER is a subtype of ANY
#  ARRAY_OF_INTEGER is a subtype of ANY
#  STRING is a separate type used only in write()

class Type:
    """Base class for all types — represents ANY type."""
    name = "any"

    def is_compatible_with(self, other: 'Type') -> bool:
        """
        Type compatibility check — implements subtype polymorphism.
        A type is compatible with another if it is the same type
        or a subtype of it. This is the 'is-a' relationship.
        """
        if isinstance(other, AnyType):
            return True   # everything is compatible with ANY
        return type(self) == type(other)

    def __repr__(self):
        return self.name


class AnyType(Type):
    """Top of the type hierarchy — compatible with everything."""
    name = "any"


class IntegerType(Type):
    """
    Integer type. Subtype of ANY.
    In type theory this is like a class that extends a base class.
    """
    name = "integer"

    def is_compatible_with(self, other: 'Type') -> bool:
        if isinstance(other, AnyType):
            return True    # integer IS-A any
        if isinstance(other, IntegerType):
            return True    # integer IS-A integer
        return False


class ArrayType(Type):
    """
    Array of integer type. Subtype of ANY.
    Stores the declared size for bounds checking.
    """
    name = "array"

    def __init__(self, size: int):
        self.size = size

    def is_compatible_with(self, other: 'Type') -> bool:
        if isinstance(other, AnyType):
            return True
        if isinstance(other, ArrayType):
            return True
        return False

    def __repr__(self):
        return f"array[{self.size}] of integer"


class StringType(Type):
    """String literal type — only valid in write() statements."""
    name = "string"

    def is_compatible_with(self, other: 'Type') -> bool:
        if isinstance(other, AnyType):
            return True
        if isinstance(other, StringType):
            return True
        return False


# Singleton instances
ANY_TYPE     = AnyType()
INT_TYPE     = IntegerType()
STRING_TYPE  = StringType()


# ─────────────────────────────────────────────
#  Symbol — one entry in the symbol table
# ─────────────────────────────────────────────

@dataclass
class Symbol:
    name:      str
    sym_type:  Type
    scope:     str     # 'global' or the name of the function/procedure
    line:      int
    is_param:  bool = False
    is_func:   bool = False
    is_proc:   bool = False
    params:    list = field(default_factory=list)   # for functions/procedures


# ─────────────────────────────────────────────
#  Scope — a single scope level
# ─────────────────────────────────────────────

class Scope:
    def __init__(self, name: str, parent: 'Scope | None' = None):
        self.name    = name
        self.parent  = parent
        self.symbols: dict[str, Symbol] = {}

    def define(self, symbol: Symbol) -> bool:
        """
        Add a symbol to this scope.
        Returns False if already defined (duplicate).
        """
        if symbol.name in self.symbols:
            return False
        self.symbols[symbol.name] = symbol
        return True

    def lookup(self, name: str) -> Symbol | None:
        """
        Look up a name in this scope and all parent scopes.
        This implements lexical scoping — inner scopes can
        access variables from outer scopes.
        """
        if name in self.symbols:
            return self.symbols[name]
        if self.parent:
            return self.parent.lookup(name)
        return None

    def lookup_local(self, name: str) -> Symbol | None:
        """Look up only in this scope, not parents."""
        return self.symbols.get(name)


# ─────────────────────────────────────────────
#  Semantic Analyzer
# ─────────────────────────────────────────────

class SemanticAnalyzer:
    def __init__(self):
        self.errors:   list[str] = []
        self.warnings: list[str] = []
        self.global_scope = Scope('global')
        self.current_scope = self.global_scope
        self._current_subprogram: str | None = None

    # ── helpers ──────────────────────────────

    def _error(self, msg: str, line: int):
        self.errors.append(f"[Line {line}] Semantic Error: {msg}")

    def _warning(self, msg: str, line: int):
        self.warnings.append(f"[Line {line}] Semantic Warning: {msg}")

    def _enter_scope(self, name: str):
        """Push a new scope — called when entering a function/procedure."""
        self.current_scope = Scope(name, parent=self.current_scope)
        self._current_subprogram = name

    def _exit_scope(self):
        """Pop the current scope — called when leaving a function/procedure."""
        self.current_scope = self.current_scope.parent
        self._current_subprogram = None

    def _resolve_type(self, type_node: TypeNode) -> Type:
        """Convert a TypeNode from the AST into a Type object."""
        if type_node.name == 'integer':
            return INT_TYPE
        elif type_node.name == 'array':
            size = type_node.array_size.value if type_node.array_size else 0
            return ArrayType(size)
        return ANY_TYPE

    # ── main entry ───────────────────────────

    def analyze(self, ast: ProgramNode) -> bool:
        """
        Run full semantic analysis on the AST.
        Returns True if no errors, False otherwise.
        """
        self._analyze_program(ast)
        return len(self.errors) == 0

    # ── program ──────────────────────────────

    def _analyze_program(self, node: ProgramNode):
        # Register all variable declarations in global scope
        for decl in node.var_decls:
            self._analyze_var_decl(decl)

        # Register and analyze all subprograms
        for sub in getattr(node, 'subprograms', []):
            if isinstance(sub, FunctionNode):
                self._register_function(sub)
            elif isinstance(sub, ProcedureNode):
                self._register_procedure(sub)

        # Analyze subprogram bodies
        for sub in getattr(node, 'subprograms', []):
            if isinstance(sub, FunctionNode):
                self._analyze_function(sub)
            elif isinstance(sub, ProcedureNode):
                self._analyze_procedure(sub)

        # Analyze main body
        self._analyze_compound(node.body)

    # ── variable declarations ─────────────────

    def _analyze_var_decl(self, node: VarDeclNode):
        var_type = self._resolve_type(node.var_type)
        for name in node.names:
            sym = Symbol(
                name=name,
                sym_type=var_type,
                scope=self.current_scope.name,
                line=node.line
            )
            if not self.current_scope.define(sym):
                self._error(
                    f"Variable '{name}' is already declared in this scope",
                    node.line
                )

    # ── subprogram registration ───────────────

    def _register_function(self, node: FunctionNode):
        """Register a function in the current scope before analyzing its body."""
        params = self._build_param_symbols(node.params, node.line)
        return_type = self._resolve_type(node.return_type)
        sym = Symbol(
            name=node.name,
            sym_type=return_type,
            scope='global',
            line=node.line,
            is_func=True,
            params=params
        )
        if not self.current_scope.define(sym):
            self._error(
                f"Function '{node.name}' is already declared",
                node.line
            )

    def _register_procedure(self, node: ProcedureNode):
        """Register a procedure in the current scope."""
        params = self._build_param_symbols(node.params, node.line)
        sym = Symbol(
            name=node.name,
            sym_type=ANY_TYPE,
            scope='global',
            line=node.line,
            is_proc=True,
            params=params
        )
        if not self.current_scope.define(sym):
            self._error(
                f"Procedure '{node.name}' is already declared",
                node.line
            )

    def _build_param_symbols(self, params: list, line: int) -> list[Symbol]:
        result = []
        for param in params:
            ptype = self._resolve_type(param.var_type)
            for name in param.names:
                result.append(Symbol(
                    name=name, sym_type=ptype,
                    scope='param', line=line, is_param=True
                ))
        return result

    # ── subprogram bodies ─────────────────────

    def _analyze_function(self, node: FunctionNode):
        self._enter_scope(node.name)
        # Add parameters to the new scope
        sym = self.global_scope.lookup(node.name)
        if sym:
            for p in sym.params:
                self.current_scope.define(p)
        for decl in node.var_decls:
            self._analyze_var_decl(decl)
        self._analyze_compound(node.body)
        self._exit_scope()

    def _analyze_procedure(self, node: ProcedureNode):
        self._enter_scope(node.name)
        sym = self.global_scope.lookup(node.name)
        if sym:
            for p in sym.params:
                self.current_scope.define(p)
        for decl in node.var_decls:
            self._analyze_var_decl(decl)
        self._analyze_compound(node.body)
        self._exit_scope()

    # ── statements ───────────────────────────

    def _analyze_stmt(self, node):
        if node is None:
            return
        match node:
            case CompoundStmtNode():
                self._analyze_compound(node)
            case AssignNode():
                self._analyze_assign(node)
            case IfNode():
                self._analyze_if(node)
            case WhileNode():
                self._analyze_while(node)
            case ReadNode():
                self._analyze_read(node)
            case WriteNode():
                self._analyze_write(node)
            case ProcCallNode():
                self._analyze_proc_call(node)

    def _analyze_compound(self, node: CompoundStmtNode):
        for stmt in node.statements:
            self._analyze_stmt(stmt)

    def _analyze_assign(self, node: AssignNode):
        # Check target variable exists
        match node.target:
            case IdentifierNode(name=name, line=line):
                sym = self.current_scope.lookup(name)
                if sym is None:
                    self._error(
                        f"Variable '{name}' used but never declared",
                        node.line
                    )
                elif isinstance(sym.sym_type, ArrayType):
                    self._error(
                        f"Cannot assign to array '{name}' directly — use '{name}[index]'",
                        node.line
                    )
            case ArrayAccessNode(name=name, index=idx, line=line):
                sym = self.current_scope.lookup(name)
                if sym is None:
                    self._error(
                        f"Array '{name}' used but never declared",
                        node.line
                    )
                elif not isinstance(sym.sym_type, ArrayType):
                    self._error(
                        f"'{name}' is not an array — cannot use index access",
                        node.line
                    )
                self._analyze_expr(idx)

        # Check the value expression
        val_type = self._analyze_expr(node.value)

        # Type compatibility check — implements polymorphism concept:
        # any integer expression is compatible with an integer variable
        if val_type and not isinstance(val_type, (IntegerType, AnyType)):
            self._error(
                f"Cannot assign a {val_type.name} value to an integer variable",
                node.line
            )

    def _analyze_if(self, node: IfNode):
        cond_type = self._analyze_expr(node.condition)
        self._analyze_stmt(node.then_stmt)
        if node.else_stmt:
            self._analyze_stmt(node.else_stmt)

    def _analyze_while(self, node: WhileNode):
        self._analyze_expr(node.condition)
        self._analyze_stmt(node.body)

    def _analyze_read(self, node: ReadNode):
        for var in node.variables:
            sym = self.current_scope.lookup(var.name)
            if sym is None:
                self._error(
                    f"Variable '{var.name}' used in read() but never declared",
                    node.line
                )
            elif isinstance(sym.sym_type, ArrayType):
                self._error(
                    f"Cannot read into array '{var.name}' directly — use '{var.name}[index]'",
                    node.line
                )

    def _analyze_write(self, node: WriteNode):
        for item in node.items:
            self._analyze_expr(item)

    def _analyze_proc_call(self, node: ProcCallNode):
        sym = self.current_scope.lookup(node.name)
        if sym is None:
            self._error(
                f"Procedure '{node.name}' called but never declared",
                node.line
            )
            return
        if not sym.is_proc and not sym.is_func:
            self._error(
                f"'{node.name}' is a variable, not a procedure",
                node.line
            )
            return
        # Check argument count matches parameter count
        expected = len(sym.params)
        got      = len(node.args)
        if expected != got:
            self._error(
                f"'{node.name}' expects {expected} argument(s) but got {got}",
                node.line
            )
        # Analyze each argument expression
        for arg in node.args:
            self._analyze_expr(arg)

    # ── expressions ──────────────────────────

    def _analyze_expr(self, node) -> Type | None:
        """
        Analyze an expression and return its type.
        This is where type checking and polymorphism happen.
        """
        match node:
            case IntegerNode():
                return INT_TYPE

            case StringNode():
                return STRING_TYPE

            case IdentifierNode(name=name, line=line):
                sym = self.current_scope.lookup(name)
                if sym is None:
                    self._error(
                        f"Variable '{name}' used but never declared",
                        line
                    )
                    return ANY_TYPE
                if isinstance(sym.sym_type, ArrayType):
                    self._warning(
                        f"Array '{name}' used without index — did you mean '{name}[i]'?",
                        line
                    )
                return sym.sym_type

            case ArrayAccessNode(name=name, index=idx, line=line):
                sym = self.current_scope.lookup(name)
                if sym is None:
                    self._error(
                        f"Array '{name}' used but never declared",
                        line
                    )
                    return ANY_TYPE
                if not isinstance(sym.sym_type, ArrayType):
                    self._error(
                        f"'{name}' is not an array — cannot use index access",
                        line
                    )
                    return ANY_TYPE
                # Check for constant index out of bounds
                if isinstance(idx, IntegerNode):
                    size = sym.sym_type.size
                    if idx.value < 0 or idx.value >= size:
                        self._warning(
                            f"Array index {idx.value} may be out of bounds "
                            f"for '{name}' declared as array[{size}]",
                            line
                        )
                self._analyze_expr(idx)
                return INT_TYPE

            case UnaryOpNode(op=op, operand=operand, line=line):
                operand_type = self._analyze_expr(operand)
                if op == 'not':
                    return INT_TYPE
                if operand_type and not isinstance(operand_type, (IntegerType, AnyType)):
                    self._error(
                        f"Unary '{op}' requires an integer operand",
                        line
                    )
                return INT_TYPE

            case BinaryOpNode(op=op, left=left, right=right, line=line):
                left_type  = self._analyze_expr(left)
                right_type = self._analyze_expr(right)

                # Type compatibility — polymorphism:
                # both sides must be compatible types
                if (left_type and right_type and
                    not isinstance(left_type, AnyType) and
                    not isinstance(right_type, AnyType)):
                    if not left_type.is_compatible_with(right_type):
                        self._error(
                            f"Type mismatch: cannot apply '{op}' to "
                            f"{left_type.name} and {right_type.name}",
                            line
                        )

                # Relational operators return integer (boolean-like)
                if op in ('=', '<>', '<', '<=', '>', '>='):
                    return INT_TYPE
                return INT_TYPE

            case ProcCallNode(name=name, line=line):
                # Function call used as expression
                sym = self.current_scope.lookup(name)
                if sym is None:
                    self._error(
                        f"Function '{name}' called but never declared",
                        line
                    )
                    return ANY_TYPE
                return sym.sym_type

        return ANY_TYPE


# ─────────────────────────────────────────────
#  Output helpers
# ─────────────────────────────────────────────

def print_semantic_results(analyzer: SemanticAnalyzer):
    print("\n─── SEMANTIC ANALYSIS ───────────────────────────")

    if analyzer.errors:
        print(f"  {len(analyzer.errors)} semantic error(s) found:\n")
        for e in analyzer.errors:
            print(f"  {e}")
    else:
        print("  [OK] No semantic errors found.")

    if analyzer.warnings:
        print(f"\n  {len(analyzer.warnings)} warning(s):\n")
        for w in analyzer.warnings:
            print(f"  {w}")

    print("\n  Symbol table (global scope):")
    for name, sym in analyzer.global_scope.symbols.items():
        kind = "function" if sym.is_func else "procedure" if sym.is_proc else "variable"
        print(f"    {name:<20} {kind:<12} type: {sym.sym_type}")

    print("────────────────────────────────────────────────\n")


def print_type_hierarchy():
    print("\n─── TYPE HIERARCHY ──────────────────────────────")
    print("  ANY")
    print("   ├── INTEGER       (basic numeric type)")
    print("   ├── ARRAY         (array of integer)")
    print("   └── STRING        (string literals, write() only)")
    print()
    print("  Subtype rules:")
    print("   INTEGER  is compatible with  INTEGER  ✓")
    print("   INTEGER  is compatible with  ANY      ✓")
    print("   ARRAY    is compatible with  ARRAY    ✓")
    print("   ARRAY    is compatible with  ANY      ✓")
    print("   INTEGER  is compatible with  ARRAY    ✗")
    print("   ARRAY    is compatible with  INTEGER  ✗")
    print("────────────────────────────────────────────────\n")


# ─────────────────────────────────────────────
#  Entry point
# ─────────────────────────────────────────────

def analyze_source(source: str):
    """Run full pipeline including semantic analysis."""
    from parser import parse_source as _parse
    ast, parse_errors, lex_errors = _parse(source)
    all_errors = lex_errors + parse_errors

    if all_errors:
        print("Cannot run semantic analysis — fix lexer/parser errors first:")
        for e in all_errors:
            print(f"  {e}")
        return None, all_errors

    analyzer = SemanticAnalyzer()
    analyzer.analyze(ast)
    return analyzer, []


if __name__ == "__main__":
    print_type_hierarchy()

    # ── Test 1: Clean program ─────────────────
    print("TEST 1: Clean program — should have no errors")
    print("─" * 48)
    src1 = """\
program clean;
var x, y : integer;
var nums : array[5] of integer;
begin
    read(x);
    y := x * 2 + 1;
    nums[0] := y;
    if y > 10 then
        write('Big: ', y)
    else
        write('Small: ', y)
end.
"""
    analyzer, _ = analyze_source(src1)
    if analyzer:
        print_semantic_results(analyzer)

    # ── Test 2: Undeclared variable ───────────
    print("TEST 2: Undeclared variable — should catch error")
    print("─" * 48)
    src2 = """\
program undeclared;
var x : integer;
begin
    x := 5;
    y := x + 1;
    write(z)
end.
"""
    analyzer, _ = analyze_source(src2)
    if analyzer:
        print_semantic_results(analyzer)

    # ── Test 3: Duplicate declaration ────────
    print("TEST 3: Duplicate variable — should catch error")
    print("─" * 48)
    src3 = """\
program duplicate;
var x : integer;
var x : integer;
begin
    x := 10;
    write(x)
end.
"""
    analyzer, _ = analyze_source(src3)
    if analyzer:
        print_semantic_results(analyzer)

    # ── Test 4: Wrong procedure call ─────────
    print("TEST 4: Procedure call with wrong args — should catch error")
    print("─" * 48)
    src4 = """\
program proctest;
var x : integer;

procedure show(a : integer; b : integer);
begin
    write(a, b)
end;

begin
    x := 5;
    show(x)
end.
"""
    analyzer, _ = analyze_source(src4)
    if analyzer:
        print_semantic_results(analyzer)

    # ── Test 5: Array out of bounds ───────────
    print("TEST 5: Array index warning — constant out of bounds")
    print("─" * 48)
    src5 = """\
program arraytest;
var nums : array[3] of integer;
begin
    nums[0] := 10;
    nums[5] := 20;
    write(nums[0])
end.
"""
    analyzer, _ = analyze_source(src5)
    if analyzer:
        print_semantic_results(analyzer)