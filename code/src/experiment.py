"""Серии запусков, метрики, CSV и график."""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
from pathlib import Path
import random
import string
from time import perf_counter_ns
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    from .generator import TextGenerator
    from .library_trie import LibraryTrie
    from .probability_model import FrequencyModel
    from .trie import Trie
except ImportError:  # Поддерживает запуск main.py напрямую из папки src.
    from generator import TextGenerator
    from library_trie import LibraryTrie
    from probability_model import FrequencyModel
    from trie import Trie


@dataclass
class ExperimentResult:
    dictionary_size: int
    mode: str
    runs: int
    valid_results: int
    valid_percent: float
    average_time_us: float
    trie_nodes: int
    trie_memory_bytes: int


@dataclass
class TrieComparisonResult:
    """Метрики одной реализации на одном размере синтетического словаря."""

    dictionary_size: int
    implementation: str
    build_time_ms: float
    lookup_time_us: float
    next_tokens_time_us: float
    memory_bytes: int
    node_count: int | None = None


@dataclass
class NoiseExperimentResult:
    noise_weight: int
    mode: str
    runs: int
    valid_results: int
    valid_percent: float
    average_time_us: float
    average_steps: float


@dataclass
class StructureExperimentResult:
    dictionary_type: str
    dictionary_size: int
    node_count: int
    memory_bytes: int
    lookup_time_us: float
    next_tokens_time_us: float


DEFAULT_COMPARISON_SIZES = (10, 50, 100, 500, 1_000, 5_000)


def build_trie(strings: Iterable[str]) -> Trie:
    trie = Trie()
    trie.insert_many(strings)
    return trie


def run_mode(generator: TextGenerator, mode: str, runs: int) -> tuple[int, float, list[str]]:
    if runs < 1:
        raise ValueError("runs должен быть не меньше 1")
    generate = generator.generate_constrained if mode == "constrained" else generator.generate_unconstrained
    valid = 0
    samples: list[str] = []
    total_ns = 0
    for index in range(runs):
        started = perf_counter_ns()
        value = generate()
        total_ns += perf_counter_ns() - started
        valid += generator.trie.contains(value)
        if index < 5:
            samples.append(value)
    return valid, total_ns / runs / 1_000, samples


def run_experiments(
    strings: list[str], runs: int, max_length: int, seed: int | None
) -> tuple[list[ExperimentResult], dict[str, list[str]]]:
    """Сравнивает режимы при размерах словаря 1..N (до 10 точек)."""
    if not strings:
        raise ValueError("Файл словаря не содержит строк")
    sizes = sorted({max(1, round(len(strings) * fraction / min(len(strings), 10))) for fraction in range(1, min(len(strings), 10) + 1)})
    if sizes[-1] != len(strings):
        sizes.append(len(strings))

    results: list[ExperimentResult] = []
    samples_by_mode: dict[str, list[str]] = {}
    for size in sizes:
        subset = strings[:size]
        trie = build_trie(subset)
        # Одинаковый seed в двух режимах позволяет воспроизводить каждый замер.
        for mode, offset in (("unconstrained", 0), ("constrained", 1)):
            model_seed = None if seed is None else seed + size * 10 + offset
            generator = TextGenerator(trie, FrequencyModel(subset, model_seed), max_length)
            valid, average_time_us, samples = run_mode(generator, mode, runs)
            result = ExperimentResult(
                dictionary_size=size,
                mode=mode,
                runs=runs,
                valid_results=valid,
                valid_percent=100 * valid / runs,
                average_time_us=average_time_us,
                trie_nodes=trie.node_count,
                trie_memory_bytes=trie.estimated_size_bytes(),
            )
            results.append(result)
            if size == len(strings):
                samples_by_mode[mode] = samples
    return results, samples_by_mode


def write_results_csv(results: list[ExperimentResult], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(asdict(results[0])))
        writer.writeheader()
        writer.writerows(asdict(result) for result in results)


def run_noise_experiment(
    strings: list[str], runs: int, max_length: int, seed: int | None
) -> list[NoiseExperimentResult]:
    """Показывает, как рост веса посторонних токенов влияет на два режима."""
    trie = build_trie(strings)
    results: list[NoiseExperimentResult] = []
    for noise_weight in (1, 5, 10):
        for mode, offset in (("unconstrained", 0), ("constrained", 1)):
            model_seed = None if seed is None else seed + noise_weight * 100 + offset
            generator = TextGenerator(
                trie,
                FrequencyModel(strings, model_seed, extra_token_weight=noise_weight),
                max_length,
            )
            generate = (
                generator.generate_constrained_with_steps
                if mode == "constrained"
                else generator.generate_unconstrained_with_steps
            )
            valid = 0
            total_ns = 0
            total_steps = 0
            for _ in range(runs):
                started = perf_counter_ns()
                value, steps = generate()
                total_ns += perf_counter_ns() - started
                total_steps += steps
                valid += trie.contains(value)
            results.append(
                NoiseExperimentResult(
                    noise_weight=noise_weight,
                    mode=mode,
                    runs=runs,
                    valid_results=valid,
                    valid_percent=100 * valid / runs,
                    average_time_us=total_ns / runs / 1_000,
                    average_steps=total_steps / runs,
                )
            )
    return results


def write_noise_csv(results: list[NoiseExperimentResult], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(asdict(results[0])))
        writer.writeheader()
        writer.writerows(asdict(result) for result in results)


def save_noise_chart(results: list[NoiseExperimentResult], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    labels = {"unconstrained": "Без ограничений", "constrained": "С ограничениями"}
    for mode, label in labels.items():
        items = [item for item in results if item.mode == mode]
        axes[0].plot([item.noise_weight for item in items], [item.valid_percent for item in items], marker="o", label=label)
        axes[1].plot([item.noise_weight for item in items], [item.average_steps for item in items], marker="o", label=label)
    axes[0].set(title="Допустимость", xlabel="Вес шума", ylabel="Допустимые результаты, %", ylim=(-2, 102))
    axes[1].set(title="Длина генерации", xlabel="Вес шума", ylabel="Среднее число шагов")
    for axis in axes:
        axis.grid(alpha=0.3)
        axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def make_structure_dictionary(kind: str, size: int = 500, seed: int = 42) -> list[str]:
    """Создаёт словари с контролируемой длиной слов и общими префиксами."""
    rng = random.Random(seed)
    alphabet = string.ascii_lowercase
    words: set[str] = set()
    while len(words) < size:
        index = len(words)
        if kind == "short":
            word = "".join(rng.choices(alphabet, k=4))
        elif kind == "long":
            word = "".join(rng.choices(alphabet, k=18))
        elif kind == "shared_prefix":
            word = "prefix" + "".join(rng.choices(alphabet, k=8))
        elif kind == "distinct_prefix":
            first = alphabet[index % len(alphabet)] + alphabet[(index // len(alphabet)) % len(alphabet)]
            word = first + "".join(rng.choices(alphabet, k=10))
        else:
            raise ValueError(f"Неизвестный тип словаря: {kind}")
        words.add(word)
    return sorted(words)


def run_structure_experiment(repeats: int = 1_000, seed: int = 42) -> list[StructureExperimentResult]:
    if repeats < 1_000:
        raise ValueError("Для эксперимента структуры требуется не менее 1000 повторов")
    results: list[StructureExperimentResult] = []
    for index, kind in enumerate(("short", "long", "shared_prefix", "distinct_prefix")):
        words = make_structure_dictionary(kind, seed=seed + index)
        tree = build_trie(words)
        probes = words[: min(len(words), repeats)]
        prefixes = [word[: len(word) // 2] for word in probes]
        lookup_index = 0
        prefix_index = 0

        def lookup() -> None:
            nonlocal lookup_index
            tree.contains(probes[lookup_index % len(probes)])
            lookup_index += 1

        def next_tokens() -> None:
            nonlocal prefix_index
            tree.allowed_next_characters(prefixes[prefix_index % len(prefixes)])
            prefix_index += 1

        results.append(StructureExperimentResult(kind, len(words), tree.node_count, tree.estimated_size_bytes(), _average_time_us(lookup, repeats), _average_time_us(next_tokens, repeats)))
    return results


def write_structure_csv(results: list[StructureExperimentResult], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(asdict(results[0])))
        writer.writeheader()
        writer.writerows(asdict(result) for result in results)


def save_structure_chart(results: list[StructureExperimentResult], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    labels = {"short": "Короткие", "long": "Длинные", "shared_prefix": "Общие префиксы", "distinct_prefix": "Разные префиксы"}
    names = [labels[item.dictionary_type] for item in results]
    axes[0].bar(names, [item.node_count for item in results])
    axes[0].set(title="Число узлов", ylabel="Узлы")
    axes[1].bar(names, [item.memory_bytes / 1024 for item in results])
    axes[1].set(title="Оценка памяти", ylabel="КиБ")
    for axis in axes:
        axis.tick_params(axis="x", rotation=20)
        axis.grid(axis="y", alpha=0.3)
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def save_chart(results: list[ExperimentResult], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(8, 4.5))
    for mode, label in (("unconstrained", "Без ограничений"), ("constrained", "С ограничениями (trie)")):
        mode_results = [result for result in results if result.mode == mode]
        axis.plot(
            [result.dictionary_size for result in mode_results],
            [result.valid_percent for result in mode_results],
            marker="o",
            label=label,
        )
    axis.set_xlabel("Размер словаря")
    axis.set_ylabel("Допустимые результаты, %")
    axis.set_title("Влияние размера словаря на допустимость генерации")
    axis.set_ylim(-2, 102)
    axis.grid(alpha=0.3)
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def make_benchmark_dictionary(size: int, seed: int) -> list[str]:
    """Создаёт уникальные псевдослова; один seed даёт один и тот же словарь."""
    if size < 1:
        raise ValueError("Размер словаря должен быть положительным")
    rng = random.Random(seed)
    alphabet = string.ascii_lowercase
    words: set[str] = set()
    while len(words) < size:
        length = rng.randint(8, 16)
        words.add("".join(rng.choices(alphabet, k=length)))
    return sorted(words)


def _average_time_us(operation, repeats: int) -> float:
    started = perf_counter_ns()
    for _ in range(repeats):
        operation()
    return (perf_counter_ns() - started) / repeats / 1_000


def _benchmark_implementation(
    implementation_name: str,
    factory,
    words: list[str],
    repeats: int,
) -> TrieComparisonResult:
    """Измеряет построение, поиск и допустимые продолжения одной реализации."""
    started = perf_counter_ns()
    tree = None
    for _ in range(repeats):
        tree = factory(words)
    build_time_ms = (perf_counter_ns() - started) / repeats / 1_000_000
    assert tree is not None

    query_words = words[: min(repeats, len(words))]
    prefixes = [word[: max(1, len(word) // 2)] for word in query_words]
    query_index = 0

    def lookup() -> None:
        nonlocal query_index
        tree.contains(query_words[query_index % len(query_words)])
        query_index += 1

    prefix_index = 0

    def next_tokens() -> None:
        nonlocal prefix_index
        tree.allowed_next_characters(prefixes[prefix_index % len(prefixes)])
        prefix_index += 1

    node_count = tree.node_count if isinstance(tree, Trie) else None
    return TrieComparisonResult(
        dictionary_size=len(words),
        implementation=implementation_name,
        build_time_ms=build_time_ms,
        lookup_time_us=_average_time_us(lookup, repeats),
        next_tokens_time_us=_average_time_us(next_tokens, repeats),
        memory_bytes=tree.estimated_size_bytes(),
        node_count=node_count,
    )


def run_trie_comparison(
    sizes: Iterable[int] = DEFAULT_COMPARISON_SIZES,
    repeats: int = 1_000,
    seed: int = 42,
) -> list[TrieComparisonResult]:
    """Сравнивает собственный и библиотечный trie на одинаковых словарях.

    ``repeats`` намеренно не может быть меньше 1000: это условие ТЗ и защита
    от слишком шумных результатов коротких замеров.
    """
    if repeats < 1_000:
        raise ValueError("Для сравнительного эксперимента требуется не менее 1000 повторов")

    results: list[TrieComparisonResult] = []
    for size in sorted(set(sizes)):
        words = make_benchmark_dictionary(size, seed)
        results.append(_benchmark_implementation("custom_trie", build_trie, words, repeats))
        results.append(_benchmark_implementation("marisa_trie", LibraryTrie, words, repeats))
    return results


def write_trie_comparison_csv(results: list[TrieComparisonResult], path: Path) -> None:
    """Записывает ровно набор столбцов, требуемый ТЗ."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "dictionary_size",
        "implementation",
        "build_time_ms",
        "lookup_time_us",
        "next_tokens_time_us",
        "memory_bytes",
    ]
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        for result in results:
            row = asdict(result)
            row.pop("node_count")
            writer.writerow(row)


def save_comparison_chart(
    results: list[TrieComparisonResult], path: Path, metric: str, ylabel: str, title: str
) -> None:
    """Строит общий график для custom_trie и marisa_trie."""
    path.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(8, 4.5))
    labels = {"custom_trie": "Собственный Trie", "marisa_trie": "marisa-trie"}
    for implementation, label in labels.items():
        implementation_results = [item for item in results if item.implementation == implementation]
        axis.plot(
            [item.dictionary_size for item in implementation_results],
            [getattr(item, metric) for item in implementation_results],
            marker="o",
            label=label,
        )
    axis.set_xlabel("Размер словаря")
    axis.set_ylabel(ylabel)
    axis.set_title(title)
    if metric == "memory_bytes":
        # Иначе компактная линия marisa-trie визуально сливается с нулём.
        axis.set_yscale("log")
    axis.grid(alpha=0.3)
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)
