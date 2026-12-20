"""Обычная и ограниченная генерация на основе trie."""

from __future__ import annotations

try:
    from .probability_model import END_TOKEN, FrequencyModel, mask_probabilities
    from .trie import Trie
except ImportError:  # Поддерживает запуск main.py напрямую из папки src.
    from probability_model import END_TOKEN, FrequencyModel, mask_probabilities
    from trie import Trie


class TextGenerator:
    def __init__(self, trie: Trie, model: FrequencyModel, max_length: int) -> None:
        if max_length < 1:
            raise ValueError("max_length должен быть положительным")
        self.trie = trie
        self.model = model
        self.max_length = max_length

    def generate_unconstrained(self) -> str:
        """Генерирует строку без сверки с деревом."""
        return self.generate_unconstrained_with_steps()[0]

    def generate_unconstrained_with_steps(self) -> tuple[str, int]:
        """Возвращает строку и число шагов выборки токена."""
        result: list[str] = []
        for step in range(1, self.max_length + 1):
            token = self.model.sample(self.model.next_probabilities("".join(result)))
            if token == END_TOKEN:
                return "".join(result), step
            result.append(token)
        return "".join(result), self.max_length

    def generate_constrained(self) -> str:
        """Генерирует только путь, оканчивающийся в терминальном узле trie."""
        return self.generate_constrained_with_steps()[0]

    def generate_constrained_with_steps(self) -> tuple[str, int]:
        """Возвращает допустимую строку и число шагов выборки токена."""
        result: list[str] = []
        for step in range(1, self.max_length + 1):
            prefix = "".join(result)
            allowed = self.trie.allowed_next_tokens(prefix, END_TOKEN)
            if not allowed:
                raise RuntimeError("Префикс не имеет допустимого продолжения")
            probabilities = self.model.next_probabilities(prefix)
            token = self.model.sample(mask_probabilities(probabilities, allowed))
            if token == END_TOKEN:
                return prefix, step
            result.append(token)

        # При достаточном max_length это возможно только для слов длины max_length.
        prefix = "".join(result)
        if self.trie.contains(prefix):
            return prefix, self.max_length
        raise ValueError("max_length меньше длины выбранного допустимого слова")
