from pathlib import Path
from data_processing.Jigsaw import generate, model_names, read_inputs, score_copies


def penalized_models(answer, model_output):
    model_to_mistake = []
    for model in model_output:
        model_to_mistake.append({key: 1-answer[key] if abs(value-answer[key]) >= 0.5 else value for key, value in model.items()})
    return model_to_mistake


def evaluate(answer, model_output, folder):
    names = model_names + [name + '_mistake' for name in model_names]
    return score_copies(answer, model_output + penalized_models(answer, model_output), names, folder)


if __name__ == '__main__':
    answer, model_output = read_inputs(Path('datasets/Jigsaw'))
    outputs = model_output + penalized_models(answer, model_output)
    names = model_names + [name + "_mistake" for name in model_names]
    generate(answer, outputs, names, Path("data/Mistake/WTL_Mistake.csv"))
