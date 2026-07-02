from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))
from trainer import train_model
from evaluate import evaluate_model
from inference import load_model, predict


def main() -> None:
    dataset = Path('data/dataset.json')
    model = Path('artifacts/test_model.json')
    report = Path('artifacts/test_report.json')

    summary = train_model(dataset, model)
    assert summary['train_size'] == 36
    assert summary['label_count'] == 8

    model_data = load_model(model)
    sample = predict(model_data, 'Find the shortest path in an unweighted graph using a queue')
    assert sample['label'] == 'graph_bfs'

    evaluation = evaluate_model(dataset, model, report)
    assert evaluation['test_size'] == 12
    assert evaluation['syntax_validity'] == 1.0
    assert evaluation['accuracy'] >= 0.9
    print('Finetunning verification passed')


if __name__ == '__main__':
    main()
