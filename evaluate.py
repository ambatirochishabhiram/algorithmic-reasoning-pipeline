import ast
import json
from pathlib import Path
from typing import Dict
from inference import load_model, predict


def evaluate_model(dataset_path: Path, model_path: Path, report_path: Path) -> Dict:
    dataset = json.loads(dataset_path.read_text())
    model = load_model(model_path)
    test_rows = [row for index, row in enumerate(dataset) if index % 4 == 0]

    correct = 0
    syntax_valid = 0
    details = []
    for row in test_rows:
        prediction = predict(model, row['prompt'])
        if prediction['label'] == row['label']:
            correct += 1
        try:
            ast.parse(prediction['code'])
            syntax_valid += 1
            syntax_ok = True
        except SyntaxError:
            syntax_ok = False
        details.append({
            'id': row['id'],
            'expected': row['label'],
            'predicted': prediction['label'],
            'syntax_ok': syntax_ok,
        })

    report = {
        'test_size': len(test_rows),
        'accuracy': round(correct / len(test_rows), 4),
        'syntax_validity': round(syntax_valid / len(test_rows), 4),
        'details': details,
    }
    report_path.write_text(json.dumps(report, indent=2))
    return report
