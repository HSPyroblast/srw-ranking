# Kaggle LLM Science Exam

`models/` contains ranked predictions from five models for this supplementary experiment. The competition rules restrict redistribution of the questions and answer keys, so participants obtain them directly from Kaggle. [Competition rules](https://www.kaggle.com/competitions/kaggle-llm-science-exam/rules)

To run the experiment, download `train.csv` (the 200 questions with answers) and save it as `datasets/Science_exam/test_labels.csv`. Then run `python data_processing/Exam.py` from the repository root. [Download the data from Kaggle](https://www.kaggle.com/competitions/kaggle-llm-science-exam/data)

The paper reproduction (`reproduce.py`) uses Jigsaw, SST-5 and CEval and can run without this file.
