from src.trie import Trie


def test_inserted_words_are_found() -> None:
    trie = Trie()
    trie.insert_many(["полить", "удобрить", "проветрить"])

    assert trie.contains("полить")
    assert trie.contains("удобрить")
    assert trie.contains("проветрить")
    assert not trie.contains("пол")
    assert not trie.contains("неизвестно")
    assert trie.node_count > 1


def test_only_correct_continuations_are_returned() -> None:
    trie = Trie()
    trie.insert_many(["cat", "car", "dog"])

    assert trie.allowed_next_characters("") == {"c", "d"}
    assert trie.allowed_next_characters("ca") == {"t", "r"}
    assert trie.allowed_next_characters("cat") == set()
    assert trie.allowed_next_characters("unknown") == set()
