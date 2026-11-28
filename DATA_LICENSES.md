# Data sources and licenses

The paper experiments use Jigsaw Multilingual, SST-5 and CEval. All paths below are relative to `datasets/`.

| Files | Source | License or terms |
|---|---|---|
| `Jigsaw/test_labels.csv` | Binary toxicity labels for multilingual Wikipedia comments from the [Jigsaw Multilingual competition](https://www.kaggle.com/c/jigsaw-multilingual-toxic-comment-classification/data). | [Competition rules](https://www.kaggle.com/competitions/jigsaw-multilingual-toxic-comment-classification/rules) |
| `Jigsaw/models/` | Toxicity scores from nine submissions by Kaggle participants. [Paper, §4](https://aclanthology.org/2025.acl-srw.3.pdf#page=3) | — |
| `SST/sst_test.txt` | Stanford Sentiment Treebank (Socher et al., 2013), in the format distributed by Prashanth Rao. [Treebank](https://nlp.stanford.edu/sentiment/) · [Test file](https://github.com/prrao87/fine-grained-sentiment/blob/a4401669eecbe9dda494faf36afe1e6a0b065a38/data/sst/sst_test.txt) | [Stanford dataset card](https://huggingface.co/datasets/stanfordnlp/sst#licensing-information) |
| `SST/models/` | Predictions and scores from the authors’ runs of eight baselines on SST-5. [Rao’s baseline models](https://github.com/prrao87/fine-grained-sentiment) · [Paper, §4](https://aclanthology.org/2025.acl-srw.3.pdf#page=3) | [MIT for Rao’s software](LICENSES/fine-grained-sentiment-MIT.txt) |
| `CEval/results.csv`, `CEval/models/` | IMDb reviews and counterfactual rewrites from the CEval benchmark (Nguyen, Seifert and Schlötterer, 2024). [Paper](https://aclanthology.org/2024.inlg-main.6/) · [Experiment files](https://github.com/aix-group/CEval-Counterfactual-Generation-Benchmark/tree/500215aa57aa0483068f5d8c74361f455f3dd060/results/imdb) | [Apache 2.0 for the CEval repository](LICENSES/CEval-Apache-2.0.txt) |
| `abalone/abalone.data` | *Abalone*, W. Nash, T. Sellers, S. Talbot, A. Cawthorn and W. Ford (1994). [UCI Machine Learning Repository](https://doi.org/10.24432/C55C7W) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| `toxic/test_labels.csv` | Six toxicity annotations per comment from the original [Jigsaw Toxic Comment Classification Challenge](https://www.kaggle.com/c/jigsaw-toxic-comment-classification-challenge/data). | [CC0 for the annotations](https://creativecommons.org/publicdomain/zero/1.0/) |
| `toxic/models/` | Predictions from seven models on the original Jigsaw challenge. | — |
| `Science_exam/test_labels.csv` (local input) | Questions, answer choices and keys from the Kaggle LLM Science Exam. [Download instructions](datasets/Science_exam/README.md) | The rules specify CC BY-SA 2.0 and restrict sharing competition data with nonparticipants. [Rules](https://www.kaggle.com/competitions/kaggle-llm-science-exam/rules) · [License](https://creativecommons.org/licenses/by-sa/2.0/) |
| `Science_exam/models/` | Ranked answer choices from five models on the Kaggle LLM Science Exam. | — |
