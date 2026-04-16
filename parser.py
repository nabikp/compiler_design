"""
parser.py — Recursive Descent Parser
Compiler Project (Option 1)
Python 3.12+

Consumes the token stream from lexer.py and builds an AST.
Every grammar rule from the spec has its own parse_* method.
Errors are logged with line numbers; parsing continues (error recovery).
"""

from dataclasses import dataclass, field
from typing import Any
from lexer import Lexer, Token, TokenType


# ─────────────────────────────────────────────
#  AST Node definitions
# ─────────────────────────────────────────────

@dataclass
class ProgramNode:
    name:        str
    var_decls:   list   # list of VarDeclNode
    subprograms: list   # list of FunctionNode / ProcedureNode
    body:        Any    # CompoundStmtNode
    line:        int

@dataclass
class ParamNode:
    names:    list[str]
    var_type: Any
    line:     int

@dataclass
class FunctionNode:
    name:        str
    params:      list
    return_type: Any
    var_decls:   list
    body:        Any
    line:        int

@dataclass
class ProcedureNode:
    name:      str
    params:    list
    var_decls: list
    body:      Any
    line:      int

@dataclass
class ProcCallNode:
    name: str
    args: list
    line: int

@dataclass
class VarDeclNode:
    names:    list[str]
    var_type: Any      # TypeNode
    line:     int

@dataclass
class TypeNode:
    name:       str          # 'integer' or 'array'
    array_size: Any = None   # IntegerNode if array
    line:       int = 0

@dataclass
class CompoundStmtNode:
    statements: list
    line:       int

@dataclass
class AssignNode:
    target:     Any   # IdentifierNode or ArrayAccessNode
    value:      Any   # expression node
    line:       int

@dataclass
class IfNode:
    condition:  Any
    then_stmt:  Any
    else_stmt:  Any = None
    line:       int = 0

@dataclass
class WhileNode:
    condition: Any
    body:      Any
    line:      int

@dataclass
class ReadNode:
    variables: list   # list of IdentifierNode
    line:      int

@dataclass
class WriteNode:
    items: list       # list of expression nodes or StringNode
    line:  int

@dataclass
class BinaryOpNode:
    op:    str
    left:  Any
    right: Any
    line:  int

@dataclass
class UnaryOpNode:
    op:      str
    operand: Any
    line:    int

@dataclass
class IdentifierNode:
    name: str
    line: int

@dataclass
class ArrayAccessNode:
    name:  str
    index: Any   # expression node
    line:  int

@dataclass
class IntegerNode:
    value: int
    line:  int

@dataclass
class StringNode:
    value: str
    line:  int


# ─────────────────────────────────────────────
#  Parser
# ─────────────────────────────────────────────

class ParseError(Exception):
    pass


class Parser:
    def __init__(self, tokens: list[Token]):
        # Filter out ERROR tokens from the lexer — we already logged those
        self.tokens  = [t for t in tokens if t.type != TokenType.ERROR]
        self.pos     = 0
        self.errors: list[str] = []

    # ── token navigation ─────────────────────

    def _current(self) -> Token:
        if self.pos < len(self.tokens):
            return self.tokens[self.pos]
        return self.tokens[-1]   # EOF

    def _peek(self) -> Token:
        nxt = self.pos + 1
        if nxt < len(self.tokens):
            return self.tokens[nxt]
        return self.tokens[-1]

    def _advance(self) -> Token:
        tok = self._current()
        if tok.type != TokenType.EOF:
            self.pos += 1
        return tok

    def _check(self, ttype: TokenType, value: str | None = None) -> bool:
        tok = self._current()
        if tok.type != ttype:
            return False
        if value is not None and tok.value != value:
            return False
        return True

    def _match(self, ttype: TokenType, value: str | None = None) -> bool:
        """Advance if current token matches; return True/False."""
        if self._check(ttype, value):
            self._advance()
            return True
        return False

    def _expect(self, ttype: TokenType, value: str | None = None) -> Token:
        """
        Consume and return current token if it matches.
        On mismatch: log error, do NOT advance (let caller recover).
        """
        tok = self._current()
        if self._check(ttype, value):
            return self._advance()
        # Build a helpful message
        expected = f"'{value}'" if value else ttype.name
        got = f"'{tok.value}'" if tok.value else tok.type.name
        self._error(f"Expected {expected}, got {got}", tok.line)
        # Return a synthetic token so callers don't crash
        return Token(ttype, value or '', tok.line)

    def _error(self, msg: str, line: int):
        full = f"[Line {line}] Syntax Error: {msg}"
        self.errors.append(full)

    def _sync(self, *stop_values: str):
        """
        Panic-mode error recovery.
        Skip tokens until we hit one of the stop values or EOF.
        Used to resync after an error so parsing can continue.
        """
        while self._current().type != TokenType.EOF:
            if self._current().value in stop_values:
                return
            if self._current().type == TokenType.KEYWORD and \
               self._current().value in ('begin', 'end', 'if', 'while', 'read', 'write'):
                return
            self._advance()

    # ── grammar rules ────────────────────────
    #
    # Each method corresponds to one production rule
    # from the assignment spec grammar.
    #
    # program -> 'program' id ';' var_section? compound_stmt '.'

    def parse(self) -> ProgramNode | None:
        """Entry point. Returns the root AST node."""
        try:
            node = self._parse_program()
            if self._current().type != TokenType.EOF:
                self._error(
                    f"Unexpected token '{self._current().value}' after program end",
                    self._current().line
                )
            return node
        except ParseError:
            return None

    def _parse_program(self) -> ProgramNode:
        line = self._current().line
        self._expect(TokenType.KEYWORD, 'program')
        name_tok = self._expect(TokenType.IDENTIFIER)
        name = name_tok.value
        self._expect(TokenType.DELIMITER, ';')

        var_decls = []
        if self._check(TokenType.KEYWORD, 'var'):
            var_decls = self._parse_var_section()

        # Parse function and procedure declarations before the main body
        subprograms = []
        while self._current().value in ('function', 'procedure'):
            if self._current().value == 'function':
                subprograms.append(self._parse_function())
            else:
                subprograms.append(self._parse_procedure())

        body = self._parse_compound_stmt()
        self._expect(TokenType.DELIMITER, '.')

        return ProgramNode(name=name, var_decls=var_decls,
                           subprograms=subprograms, body=body, line=line)

    # function name (params) : return_type; var? begin ... end;
    def _parse_function(self) -> 'FunctionNode':
        line = self._current().line
        self._advance()   # consume 'function'
        name = self._expect(TokenType.IDENTIFIER).value
        params = self._parse_param_list()
        self._expect(TokenType.DELIMITER, ':')
        return_type = self._parse_type()
        self._expect(TokenType.DELIMITER, ';')
        var_decls = []
        if self._check(TokenType.KEYWORD, 'var'):
            var_decls = self._parse_var_section()
        body = self._parse_compound_stmt()
        self._expect(TokenType.DELIMITER, ';')
        return FunctionNode(name=name, params=params, return_type=return_type,
                            var_decls=var_decls, body=body, line=line)

    # procedure name (params); var? begin ... end;
    def _parse_procedure(self) -> 'ProcedureNode':
        line = self._current().line
        self._advance()   # consume 'procedure'
        name = self._expect(TokenType.IDENTIFIER).value
        params = self._parse_param_list()
        self._expect(TokenType.DELIMITER, ';')
        var_decls = []
        if self._check(TokenType.KEYWORD, 'var'):
            var_decls = self._parse_var_section()
        body = self._parse_compound_stmt()
        self._expect(TokenType.DELIMITER, ';')
        return ProcedureNode(name=name, params=params,
                             var_decls=var_decls, body=body, line=line)

    # (param1, param2 : type; param3 : type) or ()
    def _parse_param_list(self) -> list:
        params = []
        if not self._check(TokenType.DELIMITER, '('):
            return params
        self._advance()   # consume '('
        if self._check(TokenType.DELIMITER, ')'):
            self._advance()
            return params
        params.append(self._parse_param_group())
        while self._check(TokenType.DELIMITER, ';'):
            self._advance()
            params.append(self._parse_param_group())
        self._expect(TokenType.DELIMITER, ')')
        return params

    def _parse_param_group(self) -> 'ParamNode':
        line = self._current().line
        names = self._parse_identifier_list()
        self._expect(TokenType.DELIMITER, ':')
        var_type = self._parse_type()
        return ParamNode(names=names, var_type=var_type, line=line)

    # var_section -> ('var' var_decl+)+
    # Supports one OR multiple 'var' blocks
    def _parse_var_section(self) -> list:
        decls = []
        while self._check(TokenType.KEYWORD, 'var'):
            self._advance()   # consume 'var'
            while self._check(TokenType.IDENTIFIER):
                decls.append(self._parse_var_decl())
        return decls

    # var_decl -> identifier_list ':' type ';'
    def _parse_var_decl(self) -> VarDeclNode:
        line = self._current().line
        names = self._parse_identifier_list()
        self._expect(TokenType.DELIMITER, ':')
        var_type = self._parse_type()
        self._expect(TokenType.DELIMITER, ';')
        return VarDeclNode(names=names, var_type=var_type, line=line)

    # identifier_list -> id (',' id)*
    def _parse_identifier_list(self) -> list[str]:
        names = []
        tok = self._expect(TokenType.IDENTIFIER)
        names.append(tok.value)
        while self._check(TokenType.DELIMITER, ','):
            self._advance()   # consume ','
            tok = self._expect(TokenType.IDENTIFIER)
            names.append(tok.value)
        return names

    # type -> 'integer' | 'array' '[' num ']' 'of' 'integer'
    def _parse_type(self) -> TypeNode:
        line = self._current().line
        if self._check(TokenType.KEYWORD, 'integer'):
            self._advance()
            return TypeNode(name='integer', line=line)
        elif self._check(TokenType.KEYWORD, 'array'):
            self._advance()
            self._expect(TokenType.DELIMITER, '[')
            size_tok = self._expect(TokenType.INTEGER)
            size = IntegerNode(value=int(size_tok.value), line=size_tok.line)
            self._expect(TokenType.DELIMITER, ']')
            self._expect(TokenType.KEYWORD, 'of')
            self._expect(TokenType.KEYWORD, 'integer')
            return TypeNode(name='array', array_size=size, line=line)
        else:
            self._error(
                f"Expected type ('integer' or 'array'), got '{self._current().value}'",
                line
            )
            return TypeNode(name='unknown', line=line)

    # compound_stmt -> 'begin' statement (';' statement)* 'end'
    def _parse_compound_stmt(self) -> CompoundStmtNode:
        line = self._current().line
        self._expect(TokenType.KEYWORD, 'begin')
        stmts = []

        # Parse statements separated by semicolons
        if not self._check(TokenType.KEYWORD, 'end'):
            stmts.append(self._parse_statement())
            while self._check(TokenType.DELIMITER, ';'):
                self._advance()   # consume ';'
                # Allow trailing semicolon before 'end'
                if self._check(TokenType.KEYWORD, 'end'):
                    break
                stmts.append(self._parse_statement())

        self._expect(TokenType.KEYWORD, 'end')
        return CompoundStmtNode(statements=stmts, line=line)

    # statement -> assignment | compound | if | while | read | write | empty
    def _parse_statement(self) -> Any:
        tok = self._current()

        if tok.type == TokenType.KEYWORD:
            if tok.value == 'begin':
                return self._parse_compound_stmt()
            elif tok.value == 'if':
                return self._parse_if_stmt()
            elif tok.value == 'while':
                return self._parse_while_stmt()
            elif tok.value == 'read':
                return self._parse_read_stmt()
            elif tok.value == 'write':
                return self._parse_write_stmt()
            else:
                self._error(f"Unexpected keyword '{tok.value}' in statement", tok.line)
                self._sync(';', 'end')
                return None

        elif tok.type == TokenType.IDENTIFIER:
            # Check if this is a procedure call: id(args) or just id :=
            if self._peek().value == '(':
                return self._parse_proc_call()
            return self._parse_assign_stmt()

        elif tok.type == TokenType.EOF:
            return None

        else:
            self._error(f"Unexpected token '{tok.value}' in statement", tok.line)
            self._sync(';', 'end')
            return None

    # procedure call -> id '(' args ')'
    def _parse_proc_call(self) -> ProcCallNode:
        line = self._current().line
        name = self._advance().value   # consume identifier
        self._advance()                # consume '('
        args = []
        if not self._check(TokenType.DELIMITER, ')'):
            args.append(self._parse_expression())
            while self._check(TokenType.DELIMITER, ','):
                self._advance()
                args.append(self._parse_expression())
        self._expect(TokenType.DELIMITER, ')')
        return ProcCallNode(name=name, args=args, line=line)

    # assignment -> variable ':=' expression
    # variable   -> id | id '[' expression ']'
    def _parse_assign_stmt(self) -> AssignNode:
        line = self._current().line
        target = self._parse_variable()
        self._expect(TokenType.DELIMITER, ':=')
        value = self._parse_expression()
        return AssignNode(target=target, value=value, line=line)

    def _parse_variable(self) -> IdentifierNode | ArrayAccessNode:
        line = self._current().line
        tok = self._expect(TokenType.IDENTIFIER)
        name = tok.value
        if self._check(TokenType.DELIMITER, '['):
            self._advance()   # consume '['
            index = self._parse_expression()
            self._expect(TokenType.DELIMITER, ']')
            return ArrayAccessNode(name=name, index=index, line=line)
        return IdentifierNode(name=name, line=line)

    # if -> 'if' expression 'then' statement ('else' statement)?
    def _parse_if_stmt(self) -> IfNode:
        line = self._current().line
        self._advance()   # consume 'if'
        condition = self._parse_expression()
        self._expect(TokenType.KEYWORD, 'then')
        then_stmt = self._parse_statement()

        else_stmt = None
        if self._check(TokenType.KEYWORD, 'else'):
            self._advance()   # consume 'else'
            else_stmt = self._parse_statement()

        return IfNode(condition=condition, then_stmt=then_stmt, else_stmt=else_stmt, line=line)

    # while -> 'while' expression 'do' statement
    def _parse_while_stmt(self) -> WhileNode:
        line = self._current().line
        self._advance()   # consume 'while'
        condition = self._parse_expression()
        self._expect(TokenType.KEYWORD, 'do')
        body = self._parse_statement()
        return WhileNode(condition=condition, body=body, line=line)

    # read -> 'read' '(' identifier_list ')'
    def _parse_read_stmt(self) -> ReadNode:
        line = self._current().line
        self._advance()   # consume 'read'
        self._expect(TokenType.DELIMITER, '(')
        names = self._parse_identifier_list()
        variables = [IdentifierNode(name=n, line=line) for n in names]
        self._expect(TokenType.DELIMITER, ')')
        return ReadNode(variables=variables, line=line)

    # write -> 'write' '(' output_list ')'
    # output_list -> output_item (',' output_item)*
    # output_item -> string | expression
    def _parse_write_stmt(self) -> WriteNode:
        line = self._current().line
        self._advance()   # consume 'write'
        self._expect(TokenType.DELIMITER, '(')
        items = []

        # Parse first item
        items.append(self._parse_output_item())
        while self._check(TokenType.DELIMITER, ','):
            self._advance()
            items.append(self._parse_output_item())

        self._expect(TokenType.DELIMITER, ')')
        return WriteNode(items=items, line=line)

    def _parse_output_item(self) -> Any:
        if self._check(TokenType.STRING):
            tok = self._advance()
            return StringNode(value=tok.value, line=tok.line)
        return self._parse_expression()

    # ── Expressions ──────────────────────────
    #
    # Expression grammar (handles precedence via layering):
    #
    # expression     -> simple_expr (relop simple_expr)?
    # simple_expr    -> term (('+' | '-' | 'or') term)*
    # term           -> factor (('*' | '/' | 'and') factor)*
    # factor         -> 'not' factor
    #                 | '(' expression ')'
    #                 | id '[' expression ']'
    #                 | id
    #                 | integer
    #                 | string
    # relop          -> '=' | '<>' | '<' | '<=' | '>' | '>='

    def _parse_expression(self) -> Any:
        line = self._current().line
        left = self._parse_simple_expr()

        relops = {'=', '<>', '<', '<=', '>', '>='}
        if self._current().value in relops and self._current().type == TokenType.DELIMITER:
            op = self._advance().value
            right = self._parse_simple_expr()
            return BinaryOpNode(op=op, left=left, right=right, line=line)

        return left

    def _parse_simple_expr(self) -> Any:
        line = self._current().line
        left = self._parse_term()

        while True:
            tok = self._current()
            if tok.type == TokenType.DELIMITER and tok.value in ('+', '-'):
                op = self._advance().value
                right = self._parse_term()
                left = BinaryOpNode(op=op, left=left, right=right, line=line)
            elif tok.type == TokenType.KEYWORD and tok.value == 'or':
                op = self._advance().value
                right = self._parse_term()
                left = BinaryOpNode(op=op, left=left, right=right, line=line)
            else:
                break

        return left

    def _parse_term(self) -> Any:
        line = self._current().line
        left = self._parse_factor()

        while True:
            tok = self._current()
            if tok.type == TokenType.DELIMITER and tok.value in ('*', '/'):
                op = self._advance().value
                right = self._parse_factor()
                left = BinaryOpNode(op=op, left=left, right=right, line=line)
            elif tok.type == TokenType.KEYWORD and tok.value == 'and':
                op = self._advance().value
                right = self._parse_factor()
                left = BinaryOpNode(op=op, left=left, right=right, line=line)
            else:
                break

        return left

    def _parse_factor(self) -> Any:
        tok = self._current()
        line = tok.line

        # Unary 'not'
        if tok.type == TokenType.KEYWORD and tok.value == 'not':
            self._advance()
            operand = self._parse_factor()
            return UnaryOpNode(op='not', operand=operand, line=line)

        # Unary minus
        if tok.type == TokenType.DELIMITER and tok.value == '-':
            self._advance()
            operand = self._parse_factor()
            return UnaryOpNode(op='-', operand=operand, line=line)

        # Parenthesised expression
        if tok.type == TokenType.DELIMITER and tok.value == '(':
            self._advance()
            expr = self._parse_expression()
            self._expect(TokenType.DELIMITER, ')')
            return expr

        # Integer literal
        if tok.type == TokenType.INTEGER:
            self._advance()
            return IntegerNode(value=int(tok.value), line=line)

        # String literal
        if tok.type == TokenType.STRING:
            self._advance()
            return StringNode(value=tok.value, line=line)

        # Identifier or array access
        if tok.type == TokenType.IDENTIFIER:
            self._advance()
            if self._check(TokenType.DELIMITER, '['):
                self._advance()
                index = self._parse_expression()
                self._expect(TokenType.DELIMITER, ']')
                return ArrayAccessNode(name=tok.value, index=index, line=line)
            return IdentifierNode(name=tok.value, line=line)

        # Nothing matched
        self._error(f"Unexpected token '{tok.value}' in expression", line)
        self._advance()   # skip bad token and try to continue
        return IntegerNode(value=0, line=line)   # placeholder


# ─────────────────────────────────────────────
#  AST pretty-printer
# ─────────────────────────────────────────────

def print_ast(node: Any, indent: int = 0):
    """Recursively print the AST in a readable indented form."""
    pad = "  " * indent
    if node is None:
        print(f"{pad}None")
        return

    match node:
        case ProgramNode():
            print(f"{pad}Program: {node.name}")
            for d in node.var_decls:
                print_ast(d, indent + 1)
            print_ast(node.body, indent + 1)

        case VarDeclNode():
            names = ', '.join(node.names)
            print(f"{pad}VarDecl: {names} : ", end='')
            if node.var_type.name == 'array':
                print(f"array[{node.var_type.array_size.value}] of integer")
            else:
                print(node.var_type.name)

        case CompoundStmtNode():
            print(f"{pad}Compound")
            for s in node.statements:
                print_ast(s, indent + 1)

        case AssignNode():
            print(f"{pad}Assign (line {node.line})")
            print_ast(node.target, indent + 1)
            print_ast(node.value, indent + 1)

        case IfNode():
            print(f"{pad}If (line {node.line})")
            print(f"{pad}  condition:")
            print_ast(node.condition, indent + 2)
            print(f"{pad}  then:")
            print_ast(node.then_stmt, indent + 2)
            if node.else_stmt:
                print(f"{pad}  else:")
                print_ast(node.else_stmt, indent + 2)

        case WhileNode():
            print(f"{pad}While (line {node.line})")
            print(f"{pad}  condition:")
            print_ast(node.condition, indent + 2)
            print(f"{pad}  body:")
            print_ast(node.body, indent + 2)

        case ReadNode():
            vars_ = ', '.join(v.name for v in node.variables)
            print(f"{pad}Read: ({vars_}) (line {node.line})")

        case WriteNode():
            print(f"{pad}Write (line {node.line})")
            for item in node.items:
                print_ast(item, indent + 1)

        case BinaryOpNode():
            print(f"{pad}BinaryOp: {node.op} (line {node.line})")
            print_ast(node.left, indent + 1)
            print_ast(node.right, indent + 1)

        case UnaryOpNode():
            print(f"{pad}UnaryOp: {node.op} (line {node.line})")
            print_ast(node.operand, indent + 1)

        case IdentifierNode():
            print(f"{pad}Identifier: {node.name} (line {node.line})")

        case ArrayAccessNode():
            print(f"{pad}ArrayAccess: {node.name}[...] (line {node.line})")
            print_ast(node.index, indent + 1)

        case IntegerNode():
            print(f"{pad}Integer: {node.value} (line {node.line})")

        case StringNode():
            print(f"{pad}String: '{node.value}' (line {node.line})")

        case _:
            print(f"{pad}{node}")


def save_ast(node: Any, filepath: str = "ast.txt"):
    """Save AST to a text file."""
    import io, sys
    buffer = io.StringIO()
    old_stdout = sys.stdout
    sys.stdout = buffer
    print_ast(node)
    sys.stdout = old_stdout
    with open(filepath, 'w') as f:
        f.write(buffer.getvalue())
    print(f"[✓] AST saved to: {filepath}")


# ─────────────────────────────────────────────
#  Entry point
# ─────────────────────────────────────────────

def parse_source(source: str):
    """Lex + parse a source string. Returns (ast, parser_errors, lexer_errors)."""
    lexer  = Lexer(source)
    tokens = lexer.tokenize()

    parser = Parser(tokens)
    ast    = parser.parse()

    return ast, parser.errors, lexer.errors


def parse_file(source_path: str):
    """Read a source file, parse it, print + save results."""
    with open(source_path, 'r') as f:
        source = f.read()

    ast, parse_errors, lex_errors = parse_source(source)

    print("\n─── AST ────────────────────────────────────────")
    print_ast(ast)
    print("────────────────────────────────────────────────\n")

    all_errors = lex_errors + parse_errors
    if all_errors:
        print("─── ERRORS ──────────────────────────────────────")
        for e in all_errors:
            print(f"  {e}")
        print("────────────────────────────────────────────────\n")
    else:
        print("[✓] No errors found.\n")

    save_ast(ast)
    return ast, all_errors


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

    ast, parse_errors, lex_errors = parse_source(SAMPLE)

    print("\n─── AST ────────────────────────────────────────")
    print_ast(ast)
    print("────────────────────────────────────────────────\n")

    all_errors = lex_errors + parse_errors
    if all_errors:
        print("─── ERRORS ──────────────────────────────────────")
        for e in all_errors:
            print(f"  {e}")
        print("────────────────────────────────────────────────")
    else:
        print("[✓] No syntax errors.\n")

    save_ast(ast)
