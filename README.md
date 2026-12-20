# Курсовая работа Беловой Марии

Репозиторий содержит исходный код программы, исходники отчёта XeLaTeX и итоговый PDF.

## Состав

- `code/` — проверенная программа, тесты и результаты экспериментов;
- `report/` — исходники отчёта XeLaTeX и иллюстрации;
- `coursework.pdf` — итоговый отчёт;
- `presentation.pptx` — презентация к защите курсовой работы;
- `README.md` — данная инструкция.

## Запуск программы

```powershell
cd code
python -m pip install -r requirements.txt
python -m pytest -q
python -m src.main --dictionary data/allowed_strings.txt --runs 1000 --max-length 30 --seed 42 --comparison-runs 1000
```

После выполнения команды в `code/results/` находятся четыре CSV-файла
(`results.csv`, `trie_comparison.csv`, `noise_experiment.csv`,
`structure_experiment.csv`) и пять графиков: допустимость генерации,
сравнение времени построения, памяти, влияния шума и строения словаря.

## Сборка отчёта

Откройте `report/main.tex` в TeXstudio и дважды соберите документ компилятором XeLaTeX. Для онлайн-сборки можно загрузить содержимое папки `report/` в Overleaf и выбрать XeLaTeX.
