from pathlib import Path
from data_processing import Analysis
from data_processing.Jigsaw import generate, model_names, read_inputs, score_copies


def binary_models(model_output):
    model_to_binary = []
    for model in model_output:
        model_to_binary.append({key: 1 if value >= 0.5 else 0 for key, value in model.items()})
    return model_to_binary


def evaluate(answer, model_output, binary, folder):
    names = model_names + [name + '_binary' for name in model_names]
    scores, ap = score_copies(answer, model_output + binary, names, folder)
    Analysis.spearman_correlation(
        [folder / 'Results_Acc.csv', folder / 'Results_Auc.csv',
         folder / 'Results_Fmeasure.csv', folder / 'Ranking_Bradley_Terry_Evalica.csv'],
        ['Accuracy', 'ROC-AUC', 'Fmeasure', 'Bradley Terry'], folder / 'Spearman_Correlation.csv')
    return scores, ap


if __name__ == '__main__':
    answer, model_output = read_inputs(Path('datasets/Jigsaw'))
    outputs = model_output + binary_models(model_output)
    names = model_names + [name + "_binary" for name in model_names]
    generate(answer, outputs, names, Path("data/Confidence/WTL_Confidence.csv"))
