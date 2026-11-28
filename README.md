# Confidence and Stability of Global and Pairwise Scores in NLP Evaluation

**Georgii Levtsov and Dmitry Ustalov** · ACL 2025 Student Research Workshop · Vienna, Austria · pp. 40–52.

[Paper](https://aclanthology.org/2025.acl-srw.3/) · [BibTeX](https://aclanthology.org/2025.acl-srw.3.bib) · [Poster (PDF)](materials/poster.pdf) · [Slides (PPTX)](materials/slides.pptx)

This repository contains the model predictions, experimental code and results accompanying the paper. We compare rankings based on global metrics with Bradley–Terry rankings derived from pairwise comparisons. The experiments use toxicity classification (Jigsaw), sentiment classification (SST-5) and counterfactual text generation (CEval).

## Abstract

With the advent of highly capable instruction-tuned neural language models, benchmarking in natural language processing (NLP) is increasingly shifting towards pairwise comparison leaderboards, such as LMSYS Arena, from traditional global pointwise scores (e.g., GLUE, BIG-bench, SWE-bench). This paper empirically investigates the strengths and weaknesses of both global scores and pairwise comparisons to aid decision-making in selecting appropriate model evaluation strategies. Through computational experiments on synthetic and real-world datasets using standard global metrics and the popular Bradley–Terry model for pairwise comparisons, we found that while global scores provide more reliable overall rankings, they can underestimate strong models with rare, significant errors or low confidence. Conversely, pairwise comparisons are particularly effective for identifying strong contenders among models with lower global scores, especially where quality metrics are hard to define (e.g., text generation), though they require more comparisons to converge if ties are frequent. Our code and data are available at <https://github.com/HSPyroblast/srw-ranking> under a permissive license.

## Licensing

The authors’ analysis and reproduction code is available under the [MIT License](LICENSE). The abstract (© 2025 Association for Computational Linguistics) and the authors’ tables, plots and synthetic example in `data/reproduction/` are available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

For the input datasets and third-party predictions, see [Data sources and licenses](DATA_LICENSES.md).

## Reproducing the experiments

From the repository root, run the following commands with Python 3.11.

```sh
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python reproduce.py
```

The script reads the predictions and reference labels in `datasets/`. By default it writes the tables, figures and binary-response example to `data/reproduction/`, with per-example scores, pairwise counts and rankings in `data/reproduction/data/`. Use `--output PATH` to change the output directory, `--data-dir PATH` to set a separate directory for intermediate results, or `--datasets PATH` to select another input directory.

| Paper result | Ready-to-use files in `data/reproduction/` |
|---|---|
| Tables 1–7 | [table1.csv](data/reproduction/table1.csv), [table2.csv](data/reproduction/table2.csv), [table3.csv](data/reproduction/table3.csv), [table4.csv](data/reproduction/table4.csv), [table5.csv](data/reproduction/table5.csv), [table6.csv](data/reproduction/table6.csv), [table7.csv](data/reproduction/table7.csv) |
| Appendix tables for Jigsaw, SST-5 and CEval | [A1.csv](data/reproduction/A1.csv), [A2.csv](data/reproduction/A2.csv), [A3.csv](data/reproduction/A3.csv), [B1.csv](data/reproduction/B1.csv), [B2.csv](data/reproduction/B2.csv), [C1.csv](data/reproduction/C1.csv), [C2.csv](data/reproduction/C2.csv) |
| Figures 1–3 | Figure 1 ([CSV](data/reproduction/figure1.csv), [PNG](data/reproduction/figure1.png)) · Figure 2 ([CSV](data/reproduction/figure2.csv), [PNG](data/reproduction/figure2.png)) · Figure 3 ([CSV](data/reproduction/figure3.csv), [PNG](data/reproduction/figure3.png)) |
| Synthetic binary-response example | [binary_responses.csv](data/reproduction/binary_responses.csv) |
