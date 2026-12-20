"""Простая вероятностная модель следующего символа."""

from __future__ import annotations

from collections import Counter
import random
from typing import Collection, Mapping


END_TOKEN = "<EOS>"


class FrequencyModel:
    """Модель, использующая частоты символов словаря как вероятности.

    В алфавит добавлены несколько посторонних символов: это делает обычный
    генератор действительно неограниченным и позволяет измерить эффект маски.
    """

    def __init__(
        self,
        strings: Collection[str],
        seed: int | None = None,
        extra_tokens: Collection[str] = ("#", "@", "1"),
        extra_token_weight: int = 1,
    ) -> None:
        if not strings:
            raise ValueError("Словарь не должен быть пустым")
        if any(END_TOKEN in string for string in strings):
            raise ValueError(f"Строки словаря не могут содержать {END_TOKEN!r}")

        if extra_token_weight < 1:
            raise ValueError("Вес посторонних токенов должен быть положительным")

        counts = Counter(character for string in strings for character in string)
        counts[END_TOKEN] = len(strings)
        for token in extra_tokens:
            if token == END_TOKEN or len(token) != 1:
                raise ValueError("Дополнительные токены должны быть одиночными символами")
            counts.setdefault(token, extra_token_weight)
        self._weights = dict(counts)
        self._rng = random.Random(seed)

    @property
    def vocabulary(self) -> set[str]:
        return set(self._weights)

    def next_probabilities(self, prefix: str = "") -> dict[str, float]:
        """Выдаёт распределение следующего токена; prefix оставлен для API LM."""
        del prefix
        total = sum(self._weights.values())
        return {token: weight / total for token, weight in self._weights.items()}

    def sample(self, probabilities: Mapping[str, float]) -> str:
        """Выбирает один токен пропорционально его вероятности."""
        positive = [(token, probability) for token, probability in probabilities.items() if probability > 0]
        if not positive:
            raise ValueError("Нельзя выбрать токен из нулевого распределения")
        tokens, weights = zip(*positive)
        return self._rng.choices(tokens, weights=weights, k=1)[0]


def mask_probabilities(
    probabilities: Mapping[str, float], allowed_tokens: Collection[str]
) -> dict[str, float]:
    """Обнуляет недопустимые токены и нормализует оставшееся распределение."""
    allowed = set(allowed_tokens)
    masked = {
        token: probability if token in allowed else 0.0
        for token, probability in probabilities.items()
    }
    total = sum(masked.values())
    if total <= 0:
        raise ValueError("У разрешённых токенов нет положительной вероятности")
    return {token: probability / total for token, probability in masked.items()}
