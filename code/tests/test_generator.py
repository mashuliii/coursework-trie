from src.generator import TextGenerator
from src.probability_model import END_TOKEN, FrequencyModel, mask_probabilities
from src.trie import Trie


def make_generator(seed: int = 7) -> tuple[Trie, TextGenerator]:
    strings = ["полить", "удобрить", "проветрить"]
    trie = Trie()
    trie.insert_many(strings)
    return trie, TextGenerator(trie, FrequencyModel(strings, seed=seed), max_length=30)


def test_masking_zeros_forbidden_tokens_and_normalizes() -> None:
    masked = mask_probabilities({"a": 0.2, "b": 0.3, END_TOKEN: 0.5}, {"a", END_TOKEN})

    assert masked["b"] == 0
    assert sum(masked.values()) == 1
    assert masked["a"] == 0.2 / 0.7


def test_constrained_generation_is_always_in_dictionary() -> None:
    trie, generator = make_generator()

    assert all(trie.contains(generator.generate_constrained()) for _ in range(200))


def test_unconstrained_generation_sometimes_is_not_in_dictionary() -> None:
    trie, generator = make_generator()

    values = [generator.generate_unconstrained() for _ in range(200)]
    assert any(not trie.contains(value) for value in values)
