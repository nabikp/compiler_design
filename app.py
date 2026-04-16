"""
app.py — Flask Web UI (Novelty Feature)
Compiler Project (Option 1)
Python 3.12+

Run with: python app.py
Then open:  http://127.0.0.1:5000
"""

import io
import sys
from flask import Flask, render_template, request, jsonify

from lexer import Lexer, generate_listing
from parser import Parser, print_ast
from ir_gen import IRGenerator
from codegen import StructuredCodeGenerator
from semantic import SemanticAnalyzer

app = Flask(__name__)


def _capture_ast(ast) -> str:
    """Capture print_ast output as a string."""
    buf = io.StringIO()
    old = sys.stdout
    sys.stdout = buf
    print_ast(ast)
    sys.stdout = old
    return buf.getvalue()


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/compile', methods=['POST'])
def compile_source():
    source = request.json.get('source', '')

    result = {
        'tokens':   '',
        'listing':  '',
        'ast':      '',
        'semantic': '',
        'ir':       '',
        'code':     '',
        'errors':   []
    }

    # ── Phase 1: Lexer ───────────────────────
    lexer  = Lexer(source)
    tokens = lexer.tokenize()

    token_lines = []
    for tok in tokens:
        token_lines.append(
            f"{tok.type.name:<12}  {repr(tok.value):<22}  line {tok.line}"
        )
    result['tokens']  = '\n'.join(token_lines)
    result['listing'] = generate_listing(source, lexer.errors)
    result['errors']  = lexer.errors[:]

    # ── Phase 2: Parser ───────────────────────
    parser = Parser(tokens)
    ast    = parser.parse()
    result['errors'] += parser.errors

    if ast:
        result['ast'] = _capture_ast(ast)
    else:
        result['ast'] = '(no AST — fix syntax errors first)'

    # ── Phase 2.5: Semantic Analyzer ─────────
    semantic_errors = []
    if ast and not parser.errors and not lexer.errors and not semantic_errors:
        sem = SemanticAnalyzer()
        sem.analyze(ast)
        semantic_errors = sem.errors
        result['errors'] += sem.errors

        # Build symbol table output
        lines = []
        for name, sym in sem.global_scope.symbols.items():
            kind = "function" if sym.is_func else "procedure" if sym.is_proc else "variable"
            lines.append(f"{name:<20} {kind:<12} type: {sym.sym_type}")
        if sem.warnings:
            lines.append("")
            lines.append("Warnings:")
            for w in sem.warnings:
                lines.append(f"  {w}")
        result['semantic'] = '\n'.join(lines) if lines else '(no symbols declared)'

    # ── Phase 3: IR Generator ─────────────────
    if ast and not parser.errors and not semantic_errors:
        gen          = IRGenerator()
        instructions = gen.generate(ast)
        result['ir'] = '\n'.join(str(i) for i in instructions)
    else:
        result['ir'] = '(IR skipped — fix errors first)'

    # ── Phase 4: Code Generator ───────────────
    if ast and not parser.errors and not lexer.errors and not semantic_errors:
        cgen         = StructuredCodeGenerator()
        result['code'] = cgen.generate(ast)
    else:
        result['code'] = '(code generation skipped — fix errors first)'

    return jsonify(result)


if __name__ == '__main__':
    print("\n  Compiler Web UI running!")
    print("  Open your browser and go to:  http://127.0.0.1:5000\n")
    app.run(debug=True)