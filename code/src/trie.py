"""Собственная реализация префиксного дерева (trie)."""

from __future__ import annotations

from dataclasses import dataclass, field
import sys
from typing import Iterable


@dataclass
class TrieNode:
    """Один узел дерева. Ключи children — отдельные символы."""

    children: dict[str, "TrieNode"] = field(default_factory=dict)
    is_end_of_word: bool = False


class Trie:
    """Хранит строки и позволяет получать допустимое продолжение префикса."""

    def __init__(self) -> None:
        self.root = TrieNode()
        self._node_count = 1
        self._word_count = 0

    @property
    def node_count(self) -> int:
        """Количество узлов, включая корневой."""
        return self._node_count

    @property
    def word_count(self) -> int:
        return self._word_count

    def insert(self, word: str) -> None:
        """Добавляет строку. Повторное добавление не меняет счётчики."""
        node = self.root
        for character in word:
            if character not in node.children:
                node.children[character] = TrieNode()
                self._node_count += 1
            node = node.children[character]
        if not node.is_end_of_word:
            node.is_end_of_word = True
            self._word_count += 1

    def insert_many(self, words: Iterable[str]) -> None:
        for word in words:
            self.insert(word)

    def _find_node(self, prefix: str) -> TrieNode | None:
        node = self.root
        for character in prefix:
            node = node.children.get(character)
            if node is None:
                return None
        return node

    def contains(self, word: str) -> bool:
        node = self._find_node(word)
        return node is not None and node.is_end_of_word

    def allowed_next_characters(self, prefix: str) -> set[str]:
        """Возвращает символы, которыми можно продолжить существующий префикс."""
        node = self._find_node(prefix)
        return set() if node is None else set(node.children)

    def allowed_next_tokens(self, prefix: str, end_token: str) -> set[str]:
        """Как allowed_next_characters, но добавляет end_token в конце слова."""
        node = self._find_node(prefix)
        if node is None:
            return set()
        tokens = set(node.children)
        if node.is_end_of_word:
            tokens.add(end_token)
        return tokens

    def estimated_size_bytes(self) -> int:
        """Приближённая оценка памяти дерева, занятой Python-объектами."""
        seen: set[int] = set()

        def size_of(node: TrieNode) -> int:
            if id(node) in seen:
                return 0
            seen.add(id(node))
            size = sys.getsizeof(node) + sys.getsizeof(node.children)
            for character, child in node.children.items():
                size += sys.getsizeof(character) + size_of(child)
            return size

        return size_of(self.root)
