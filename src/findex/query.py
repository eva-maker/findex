"""Query language: lexer, recursive-descent parser, syntax tree.

Syntax:  python AND (async OR await) NOT java "event loop"
  - adjacent words = implicit AND
  - AND / OR / NOT only in UPPERCASE (so the word "or" can still be searched)
  - parentheses change precedence, "quoted words" = phrase

Grammar (precedence grows from top to bottom):
    or_expr  -> and_expr ('OR' and_expr)*
    and_expr -> not_expr (['AND'] not_expr)*
    not_expr -> 'NOT' not_expr | atom
    atom     -> TERM | PHRASE | '(' or_expr ')'
"""

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Literal

from findex.models import Index
from findex.tokens import tokenize


class QueryError(ValueError):
    """The query could not be parsed or evaluated."""


# syntax tree nodes


class Node(ABC):
    """Base class: gives every node the &, |, ~ operators and a common interface."""

    def __and__(self, other: object) -> Node:
        if not isinstance(other, Node):
            return NotImplemented
        return And(self, other)

    def __or__(self, other: object) -> Node:
        if not isinstance(other, Node):
            return NotImplemented
        return Or(self, other)

    def __invert__(self) -> Node:
        return Not(self)

    @abstractmethod
    def evaluate(self, index: Index) -> set[int]: ...

    @abstractmethod
    def positive_terms(self) -> list[str]:
        """Terms that contribute to the score (everything except terms under NOT)."""
        ...


@dataclass(frozen=True)
class Term(Node):
    text: str

    def evaluate(self, index: Index) -> set[int]:
        return {p.doc_id for p in index.get(self.text, ())}

    def positive_terms(self) -> list[str]:
        return [self.text]


@dataclass(frozen=True)
class Phrase(Node):
    terms: tuple[str, ...]

    def evaluate(self, index: Index) -> set[int]:
        if not index.has_positions:
            raise QueryError(
                "phrase search needs an index with positions: findex index --positions"
            )

        # for every word of the phrase: doc_id -> positions in that document
        per_term: list[dict[int, tuple[int, ...]]] = []
        for term in self.terms:
            if term not in index:
                return set()
            per_term.append({p.doc_id: p.positions for p in index[term]})

        result: set[int] = set()
        common_docs = set(per_term[0]).intersection(*per_term[1:])
        for doc_id in common_docs:
            starts = set(per_term[0][doc_id])  # where the phrase may start
            for offset, postings in enumerate(per_term[1:], start=1):
                later = set(postings[doc_id])
                starts = {s for s in starts if s + offset in later}
                if not starts:
                    break
            if starts:
                result.add(doc_id)
        return result

    def positive_terms(self) -> list[str]:
        return list(self.terms)


@dataclass(frozen=True)
class And(Node):
    left: Node
    right: Node

    def evaluate(self, index: Index) -> set[int]:
        return self.left.evaluate(index) & self.right.evaluate(index)

    def positive_terms(self) -> list[str]:
        return self.left.positive_terms() + self.right.positive_terms()


@dataclass(frozen=True)
class Or(Node):
    left: Node
    right: Node

    def evaluate(self, index: Index) -> set[int]:
        return self.left.evaluate(index) | self.right.evaluate(index)

    def positive_terms(self) -> list[str]:
        return self.left.positive_terms() + self.right.positive_terms()


@dataclass(frozen=True)
class Not(Node):
    operand: Node

    def evaluate(self, index: Index) -> set[int]:
        return index.doc_ids() - self.operand.evaluate(index)

    def positive_terms(self) -> list[str]:
        return []


# lexer

_LEXEME_RE = re.compile(r'\s*(?:(?P<lpar>\()|(?P<rpar>\))|"(?P<phrase>[^"]*)"|(?P<word>[^\s()"]+))')
_OPERATORS = ("AND", "OR", "NOT")

type _Kind = Literal["LPAR", "RPAR", "TERM", "PHRASE", "AND", "OR", "NOT"]


@dataclass(frozen=True, slots=True)
class _Token:
    kind: _Kind
    text: str = ""  # for TERM
    words: tuple[str, ...] = ()  # for PHRASE


def _lex(text: str) -> list[_Token]:
    """String -> list of tokens. Words go through the same tokenize()
    as documents, so a query is normalized exactly like the texts."""
    text = text.strip()
    tokens: list[_Token] = []
    pos = 0
    while pos < len(text):
        m = _LEXEME_RE.match(text, pos)
        if m is None:
            raise QueryError(
                f"cannot parse the query near {text[pos : pos + 12]!r} (unclosed quote?)"
            )
        pos = m.end()

        if m["lpar"]:
            tokens.append(_Token("LPAR"))
        elif m["rpar"]:
            tokens.append(_Token("RPAR"))
        elif m["phrase"] is not None:
            words = tuple(tokenize(m["phrase"]))
            if not words:
                raise QueryError("empty quoted phrase")
            tokens.append(_Token("PHRASE", words=words))
        else:
            raw: str = m["word"]
            if raw == "AND":
                tokens.append(_Token("AND"))
            elif raw == "OR":
                tokens.append(_Token("OR"))
            elif raw == "NOT":
                tokens.append(_Token("NOT"))
            else:
                for word in tokenize(raw):  # "foo.bar" -> foo, bar
                    tokens.append(_Token("TERM", text=word))
    return tokens


# parser


class _Parser:
    def __init__(self, tokens: list[_Token]) -> None:
        self.tokens = tokens
        self.pos = 0

    def peek(self) -> _Kind | None:
        return self.tokens[self.pos].kind if self.pos < len(self.tokens) else None

    def advance(self) -> _Token:
        token = self.tokens[self.pos]
        self.pos += 1
        return token

    def parse(self) -> Node:
        if not self.tokens:
            raise QueryError("empty query")
        node = self.or_expr()
        if self.pos != len(self.tokens):
            raise QueryError(f"unexpected token in the query: {self.peek()}")
        return node

    def or_expr(self) -> Node:
        node = self.and_expr()
        while self.peek() == "OR":
            self.advance()
            node = Or(node, self.and_expr())
        return node

    def and_expr(self) -> Node:
        node = self.not_expr()
        while True:
            kind = self.peek()
            if kind == "AND":
                self.advance()
                node = And(node, self.not_expr())
            elif kind in ("TERM", "PHRASE", "LPAR", "NOT"):  # implicit AND
                node = And(node, self.not_expr())
            else:
                return node

    def not_expr(self) -> Node:
        if self.peek() == "NOT":
            self.advance()
            return Not(self.not_expr())
        return self.atom()

    def atom(self) -> Node:
        kind = self.peek()
        if kind is None:
            raise QueryError("the query ended unexpectedly")
        if kind == "TERM":
            return Term(self.advance().text)
        if kind == "PHRASE":
            words = self.advance().words
            return Term(words[0]) if len(words) == 1 else Phrase(words)
        if kind == "LPAR":
            self.advance()
            node = self.or_expr()
            if self.peek() != "RPAR":
                raise QueryError("unclosed parenthesis")
            self.advance()
            return node
        raise QueryError(f"unexpected token in the query: {kind}")


def parse(query: str) -> Node:
    return _Parser(_lex(query)).parse()
