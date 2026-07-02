import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List

TOKEN_RE = re.compile(r"[A-Za-z']+")


def tokenize(text: str) -> List[str]:
    return [token.lower() for token in TOKEN_RE.findall(text)]


def vectorize(counter: Counter, vocab: List[str]) -> List[float]:
    values = [float(counter.get(token, 0.0)) for token in vocab]
    norm = math.sqrt(sum(value * value for value in values)) or 1.0
    return [value / norm for value in values]


def train_model(dataset_path: Path, model_path: Path) -> Dict:
    dataset = json.loads(dataset_path.read_text())
    train_rows = [row for index, row in enumerate(dataset) if index % 4 != 0]
    label_counters = defaultdict(Counter)
    vocab = set()

    for row in train_rows:
        tokens = tokenize(row['prompt'])
        label_counters[row['label']].update(tokens)
        vocab.update(tokens)

    vocab = sorted(vocab)
    centroids = {label: vectorize(counter, vocab) for label, counter in label_counters.items()}

    model = {
        'vocab': vocab,
        'centroids': centroids,
        'train_size': len(train_rows),
        'labels': sorted(label_counters.keys()),
    }
    model_path.write_text(json.dumps(model, indent=2))
    return {'train_size': len(train_rows), 'label_count': len(label_counters), 'vocab_size': len(vocab)}
