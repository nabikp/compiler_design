"""
lexer.py — Lexical Analyzer


Reads source code and produces a stream of Tokens.
Handles: keywords, identifiers, integers, strings,
         delimiters (including compound), comments, errors.
"""

from dataclasses import dataclass
from enum import Enum, auto




class TokenType(Enum):
    # Literals
    INTEGER     = auto()
    STRING      = auto()

    # Names
    IDENTIFIER  = auto()
    KEYWORD     = auto()

    # Punctuation / operators
    DELIMITER   = auto()

    # Special
    EOF         = auto()
    ERROR       = auto()


# All reserved words (case-insensitive — stored lowercase)
KEYWORDS: set[str] = {
    "and", "array", "begin", "integer", "do", "else", "end",
    "function", "if", "of", "or", "not", "procedure", "program",
    "read", "then", "var", "while", "write"
}

# Singledelimiters
SINGLE_DELIMITERS: set[str] = set("()[]; :.,*-+/<=>")

# Compound delimiters 
COMPOUND_DELIMITERS: set[str] = {"<>", ":=", "<=", ">="}




@dataclass
class Token:
    type:  TokenType
    value: str
    line:  int

    def __repr__(self) -> str:
        return f"Token({self.type.name:<12} | {self.value!r:<20} | line {self.line})"




class LexerError(Exception):
    """Raised internally; the lexer logs errors and continues."""
    pass


class Lexer:
    def __init__(self, source: str):
        self.source   = source
        self.pos      = 0                  
        self.line     = 1                  
        self.tokens:  list[Token] = []
        self.errors:  list[str]   = []     


    def _current(self) -> str | None:
        """Return current character, or None at end of source."""
        if self.pos < len(self.source):
            return self.source[self.pos]
        return None

    def _peek(self) -> str | None:
        """Return next character without advancing."""
        nxt = self.pos + 1
        if nxt < len(self.source):
            return self.source[nxt]
        return None

    def _advance(self) -> str | None:
        """Consume and return current character; track newlines."""
        ch = self._current()
        if ch is not None:
            if ch == '\n':
                self.line += 1
            self.pos += 1
        return ch

    def _add_token(self, ttype: TokenType, value: str, line: int):
        self.tokens.append(Token(ttype, value, line))

    def _add_error(self, msg: str, line: int):
        full = f"[Line {line}] Lexical Error: {msg}"
        self.errors.append(full)
        self._add_token(TokenType.ERROR, msg, line)

   

    def _skip_whitespace(self):
        """Skip spaces, tabs, newlines (newlines already tracked by _advance)."""
        while self._current() in (' ', '\t', '\n', '\r'):
            self._advance()

    def _skip_comment(self):
        """
        Comments start with '!' and run to end of line.
        We consume everything including the newline.
        """
        while self._current() is not None and self._current() != '\n':
            self._advance()
        # consume the newline itself (line counter incremented inside _advance)
        if self._current() == '\n':
            self._advance()

    def _scan_identifier_or_keyword(self):
        start_line = self.line
        buf = []
        while self._current() is not None and (self._current().isalnum() or self._current() == '_'):
            buf.append(self._advance())
        word = ''.join(buf)

        # Case-insensitive: normalise to lowercase for keyword check
        lower = word.lower()

        # Enforce 32-char significance rule
        significant = lower[:32]

        if significant in KEYWORDS:
            self._add_token(TokenType.KEYWORD, significant, start_line)
        else:
            self._add_token(TokenType.IDENTIFIER, significant, start_line)

    def _scan_integer(self):
        start_line = self.line
        buf = []
        while self._current() is not None and self._current().isdigit():
            buf.append(self._advance())
        self._add_token(TokenType.INTEGER, ''.join(buf), start_line)

    def _scan_string(self):
        """
        Strings are enclosed in apostrophes.
        Escape sequences: \\n → newline, \\t → tab, \\' → apostrophe,
                          \\<any> → that character.
        Strings must not span multiple lines.
        """
        start_line = self.line
        self._advance()   # consume opening apostrophe
        buf = []

        while True:
            ch = self._current()

            if ch is None or ch == '\n':
                # Unterminated string
                self._add_error("Unterminated string literal", start_line)
                return

            if ch == "'":
                self._advance()   # consume closing apostrophe
                self._add_token(TokenType.STRING, ''.join(buf), start_line)
                return

            if ch == '\\':
                self._advance()   # consume backslash
                esc = self._current()
                if esc is None or esc == '\n':
                    self._add_error("Unterminated escape sequence in string", start_line)
                    return
                self._advance()   # consume escaped char
                if esc == 'n':
                    buf.append('\n')
                elif esc == 't':
                    buf.append('\t')
                else:
                    buf.append(esc)   # \' → ', \\ → \, etc.
                continue

            buf.append(self._advance())

    def _scan_delimiter(self):
        start_line = self.line
        ch  = self._current()
        nxt = self._peek()

        # Check for compound delimiter first
        if nxt is not None:
            compound = ch + nxt
            if compound in COMPOUND_DELIMITERS:
                self._advance()
                self._advance()
                self._add_token(TokenType.DELIMITER, compound, start_line)
                return

        # Single-character delimiter
        if ch in SINGLE_DELIMITERS:
            self._advance()
            self._add_token(TokenType.DELIMITER, ch, start_line)
        else:
            self._advance()
            self._add_error(f"Unknown character: {ch!r}", start_line)

    # ── main tokenise loop ────────────────────

    def tokenize(self) -> list[Token]:
        """
        Scan the entire source and return the token list.
        Errors are collected in self.errors; an ERROR token is
        inserted in the stream at the point of failure so the
        parser can continue.
        """
        while True:
            self._skip_whitespace()
            ch = self._current()

            if ch is None:
                self._add_token(TokenType.EOF, '', self.line)
                break

            # Comment
            if ch == '!':
                self._skip_comment()

            # Identifier or keyword
            elif ch.isalpha():
                self._scan_identifier_or_keyword()

            # Integer literal
            elif ch.isdigit():
                self._scan_integer()

            # String literal
            elif ch == "'":
                self._scan_string()

            # Delimiter (single or compound)
            else:
                self._scan_delimiter()

        return self.tokens


# ─────────────────────────────────────────────
#  Listing file generator
# ─────────────────────────────────────────────

def generate_listing(source: str, errors: list[str]) -> str:
    """
    Produce a listing file: numbered source lines with any
    lexical error messages inserted immediately after the
    offending line (matching line number).
    """
    lines = source.splitlines()

    # errors by line number
    from collections import defaultdict
    err_map: dict[int, list[str]] = defaultdict(list)
    for msg in errors:
        
        try:
            ln = int(msg.split(']')[0].split('Line')[1].strip())
        except (IndexError, ValueError):
            ln = 0
        err_map[ln].append(msg)

    listing_lines = []
    for i, src_line in enumerate(lines, start=1):
        listing_lines.append(f"{i:4d}  {src_line}")
        for err in err_map.get(i, []):
            listing_lines.append(f"      *** {err}")

    return '\n'.join(listing_lines)



# print helpers


def print_tokens(tokens: list[Token]):
    print("\n─── TOKEN STREAM ───────────────────────────────")
    for tok in tokens:
        print(f"  {tok}")
    print("────────────────────────────────────────────────\n")


def save_tokens(tokens: list[Token], filepath: str = "tokens.txt"):
    with open(filepath, 'w') as f:
        f.write("TOKEN STREAM\n")
        f.write("=" * 50 + "\n")
        for tok in tokens:
            f.write(str(tok) + "\n")
    print(f"[✓] Tokens saved to: {filepath}")


def save_listing(listing: str, filepath: str = "listing.txt"):
    with open(filepath, 'w') as f:
        f.write(listing)
    print(f"[✓] Listing file saved to: {filepath}")


#  Entry point


def lex_file(source_path: str):
    """Read a source file, lex it, print + save results."""
    with open(source_path, 'r') as f:
        source = f.read()

    lexer   = Lexer(source)
    tokens  = lexer.tokenize()
    listing = generate_listing(source, lexer.errors)

    # ── Print to terminal ──
    print_tokens(tokens)

    if lexer.errors:
        print("─── LEXICAL ERRORS ──────────────────────────────")
        for err in lexer.errors:
            print(f"  {err}")
        print("────────────────────────────────────────────────\n")
    else:
        print("[✓] No lexical errors found.\n")

    print("─── LISTING FILE ────────────────────────────────")
    print(listing)
    print("────────────────────────────────────────────────\n")

    # ── Save to files ──
    save_tokens(tokens, "tokens.txt")
    save_listing(listing, "listing.txt")

    return tokens, lexer.errors




if __name__ == "__main__":
    SAMPLE = """\
program example;
var x, y : integer;
begin
    read(x);         ! read a value
    y := x * 2 + 1;
    if y > 10 then
        write('Result: ', y)
    else
        write('Small');
    while x > 0 do
    begin
        x := x - 1
    end
end.
"""

    print("Source:\n" + "─" * 48)
    print(SAMPLE)
    print("─" * 48)

    lexer   = Lexer(SAMPLE)
    tokens  = lexer.tokenize()
    listing = generate_listing(SAMPLE, lexer.errors)

    print_tokens(tokens)

    if lexer.errors:
        print("ERRORS:")
        for e in lexer.errors:
            print(" ", e)
    else:
        print("[✓] No lexical errors.\n")

    print("LISTING:")
    print(listing)

    save_tokens(tokens)
    save_listing(listing)
