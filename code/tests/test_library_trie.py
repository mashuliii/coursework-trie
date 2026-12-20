import pytest

from src.library_trie import LibraryTrie
from src.trie import Trie


@pytest.fixture
def trees() -> tuple[Trie, LibraryTrie]:
    words = ["полить", "удобрить", "проветрить", "включить свет", "выключить свет"]
    custom = Trie()
    custom.insert_many(words)
    return custom, LibraryTrie(words)


def test_both_tries_find_only_added_words(trees: tuple[Trie, LibraryTrie]) -> None:
    custom, library = trees
    for word in ("полить", "удобрить", "включить свет"):
        assert custom.contains(word)
        assert library.contains(word)
    assert not custom.contains("поливать")
    assert not library.contains("поливать")


def test_both_tries_return_equal_next_characters(trees: tuple[Trie, LibraryTrie]) -> None:
    custom, library = trees
    for prefix in ("", "п", "про", "в", "вк", "выключить "):
        assert custom.allowed_next_characters(prefix) == library.allowed_next_characters(prefix)
    assert custom.allowed_next_characters("несуществующий") == set()
    assert library.allowed_next_characters("несуществующий") == set()
