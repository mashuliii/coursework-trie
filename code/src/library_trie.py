"""Обёртка над :mod:`marisa_trie` для сравнительного эксперимента.

Этот класс не участвует в ограниченной генерации: она использует только
собственную реализацию из ``trie.py``.
"""

from __future__ import annotations

from typing import Iterable

try:
    import marisa_trie
except ImportError as error:  # pragma: no cover - зависит от окружения
    raise ImportError(
        "Для библиотечного сравнения установите зависимости: "
        "python -m pip install -r requirements.txt"
    ) from error


class LibraryTrie:
    """Минимальный адаптер `marisa_trie.Trie` с API собственного дерева."""

    def __init__(self, strings: Iterable[str]) -> None:
        # marisa-trie ожидает уникальные ключи; сохраняем порядок для повторяемости.
        self._strings = list(dict.fromkeys(strings))
        self._trie = marisa_trie.Trie(self._strings)

    def contains(self, word: str) -> bool:
        return word in self._trie

    def allowed_next_characters(self, prefix: str) -> set[str]:
        """Символы, которыми продолжаются ключи с заданным префиксом."""
        prefix_length = len(prefix)
        return {
            key[prefix_length]
            for key in self._trie.iterkeys(prefix)
            if len(key) > prefix_length
        }

    def estimated_size_bytes(self) -> int:
        """Размер сериализованного компактного дерева в байтах.

        ``sys.getsizeof`` показал бы только маленькую Python-обёртку, поэтому
        для сравнения используется размер внутреннего сериализованного trie.
        """
        return len(self._trie.tobytes())
