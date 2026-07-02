import json
from pathlib import Path
from trainer import train_model
from inference import load_model, predict
from evaluate import evaluate_model


def main() -> None:
    dataset_path = Path('data/dataset.json')
    model_path = Path('artifacts/model.json')
    report_path = Path('artifacts/evaluation_report.json')

    train_summary = train_model(dataset_path, model_path)
    model = load_model(model_path)
    sample = predict(model, 'Given a sorted array, return the index of a target value using Python')
    evaluation = evaluate_model(dataset_path, model_path, report_path)

    output = {
        'train_summary': train_summary,
        'sample_prediction': sample,
        'evaluation': evaluation,
    }
    print(json.dumps(output, indent=2))


if __name__ == '__main__':
    main()
