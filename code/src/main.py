"""Точка входа: python -m src.main --dictionary data/allowed_strings.txt."""

from __future__ import annotations

import argparse
from pathlib import Path

try:
    from .experiment import (
        run_experiments,
        run_noise_experiment,
        run_structure_experiment,
        run_trie_comparison,
        save_chart,
        save_comparison_chart,
        save_noise_chart,
        save_structure_chart,
        write_noise_csv,
        write_results_csv,
        write_structure_csv,
        write_trie_comparison_csv,
    )
except ImportError:  # Поддерживает также запуск: python src/main.py
    from experiment import (
        run_experiments,
        run_noise_experiment,
        run_structure_experiment,
        run_trie_comparison,
        save_chart,
        save_comparison_chart,
        save_noise_chart,
        save_structure_chart,
        write_noise_csv,
        write_results_csv,
        write_structure_csv,
        write_trie_comparison_csv,
    )


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ограниченная генерация строк с trie")
    parser.add_argument("--dictionary", type=Path, default=Path("data/allowed_strings.txt"))
    parser.add_argument("--runs", type=int, default=1_000)
    parser.add_argument("--max-length", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--results", type=Path, default=Path("results/results.csv"))
    parser.add_argument("--chart", type=Path, default=Path("results/chart.png"))
    parser.add_argument("--comparison-results", type=Path, default=Path("results/trie_comparison.csv"))
    parser.add_argument("--build-time-chart", type=Path, default=Path("results/build_time_chart.png"))
    parser.add_argument("--memory-chart", type=Path, default=Path("results/memory_chart.png"))
    parser.add_argument("--noise-results", type=Path, default=Path("results/noise_experiment.csv"))
    parser.add_argument("--noise-chart", type=Path, default=Path("results/noise_chart.png"))
    parser.add_argument("--structure-results", type=Path, default=Path("results/structure_experiment.csv"))
    parser.add_argument("--structure-chart", type=Path, default=Path("results/structure_chart.png"))
    parser.add_argument("--comparison-runs", type=int, default=1_000)
    return parser.parse_args()


def load_dictionary(path: Path) -> list[str]:
    with path.open(encoding="utf-8") as source:
        strings = [line.rstrip("\r\n") for line in source if line.strip()]
    # dict.fromkeys сохраняет порядок и удаляет повторы.
    return list(dict.fromkeys(strings))


def main() -> None:
    args = parse_arguments()
    strings = load_dictionary(args.dictionary)
    if not strings:
        raise SystemExit("Словарь пуст")
    if max(map(len, strings)) > args.max_length:
        raise SystemExit("--max-length должен быть не меньше длины самого длинного слова")

    results, samples = run_experiments(strings, args.runs, args.max_length, args.seed)
    write_results_csv(results, args.results)
    save_chart(results, args.chart)
    noise_results = run_noise_experiment(strings, args.runs, args.max_length, args.seed)
    write_noise_csv(noise_results, args.noise_results)
    save_noise_chart(noise_results, args.noise_chart)
    structure_results = run_structure_experiment(repeats=args.comparison_runs, seed=args.seed)
    write_structure_csv(structure_results, args.structure_results)
    save_structure_chart(structure_results, args.structure_chart)
    comparison = run_trie_comparison(repeats=args.comparison_runs, seed=args.seed)
    write_trie_comparison_csv(comparison, args.comparison_results)
    save_comparison_chart(
        comparison,
        args.build_time_chart,
        "build_time_ms",
        "Среднее время построения, мс",
        "Время построения trie",
    )
    save_comparison_chart(
        comparison,
        args.memory_chart,
        "memory_bytes",
        "Память, байт",
        "Память trie",
    )

    print("Примеры без ограничений:")
    print(*[repr(value) for value in samples["unconstrained"]], sep="\n")
    print("\nПримеры с ограничениями:")
    print(*[repr(value) for value in samples["constrained"]], sep="\n")
    print("\nИтоги для полного словаря:")
    for result in results:
        if result.dictionary_size == len(strings):
            print(
                f"{result.mode}: {result.valid_results}/{result.runs} "
                f"({result.valid_percent:.1f}%), {result.average_time_us:.2f} мкс/строку; "
                f"узлов trie: {result.trie_nodes}, оценка памяти: {result.trie_memory_bytes} байт"
            )
    print(f"CSV: {args.results}")
    print(f"График: {args.chart}")
    print(f"Эксперимент шума: {args.noise_results}, {args.noise_chart}")
    print(f"Эксперимент структуры: {args.structure_results}, {args.structure_chart}")
    print(f"Сравнение trie (CSV): {args.comparison_results}")
    print(f"Графики сравнения: {args.build_time_chart}, {args.memory_chart}")
    for item in comparison:
        if item.implementation == "custom_trie":
            print(f"custom_trie, размер {item.dictionary_size}: узлов {item.node_count}")


if __name__ == "__main__":
    main()
