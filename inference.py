import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List

TOKEN_RE = re.compile(r"[A-Za-z']+")

LABEL_TEMPLATES = {
    "binary_search": {
        "reasoning": "Exploit sorted order to discard half of the search space on every iteration",
        "code": '''def solve(nums, target):
    lo, hi = 0, len(nums) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        if nums[mid] == target:
            return mid
        if nums[mid] < target:
            lo = mid + 1
        else:
            hi = mid - 1
    return -1
''',
    },
    "two_pointers": {
        "reasoning": "Move one pointer from each side and update the side that improves the objective",
        "code": '''def solve(nums, target):
    left, right = 0, len(nums) - 1
    while left < right:
        total = nums[left] + nums[right]
        if total == target:
            return [left, right]
        if total < target:
            left += 1
        else:
            right -= 1
    return []
''',
    },
    "sliding_window": {
        "reasoning": "Maintain a contiguous range, expand for new candidates, and shrink only when constraints break",
        "code": '''def solve(nums, k):
    left = 0
    current = 0
    best = 0
    for right, value in enumerate(nums):
        current += value
        while current > k and left <= right:
            current -= nums[left]
            left += 1
        best = max(best, right - left + 1)
    return best
''',
    },
    "stack": {
        "reasoning": "Use LIFO ordering so the most recent unresolved token is matched first",
        "code": '''def solve(items):
    stack = []
    for item in items:
        if item in '([{':
            stack.append(item)
        else:
            if not stack:
                return False
            top = stack.pop()
            if (top, item) not in {('(', ')'), ('[', ']'), ('{', '}')}:
                return False
    return not stack
''',
    },
    "graph_bfs": {
        "reasoning": "Process nodes level by level with a queue to obtain shortest unweighted distances",
        "code": '''from collections import deque

def solve(graph, start):
    queue = deque([start])
    distance = {start: 0}
    while queue:
        node = queue.popleft()
        for neighbour in graph.get(node, []):
            if neighbour not in distance:
                distance[neighbour] = distance[node] + 1
                queue.append(neighbour)
    return distance
''',
    },
    "dynamic_programming": {
        "reasoning": "Reuse stored subproblem answers and build the solution from smaller optimal states",
        "code": '''def solve(n):
    if n <= 1:
        return n
    dp = [0, 1] + [0] * (n - 1)
    for i in range(2, n + 1):
        dp[i] = dp[i - 1] + dp[i - 2]
    return dp[n]
''',
    },
    "greedy": {
        "reasoning": "Sort by the decision criterion and lock the locally optimal choice that preserves future options",
        "code": '''def solve(intervals):
    intervals.sort(key=lambda interval: interval[1])
    selected = 0
    current_end = float('-inf')
    for start, end in intervals:
        if start >= current_end:
            selected += 1
            current_end = end
    return selected
''',
    },
    "heap": {
        "reasoning": "Use a priority queue to maintain the current best k elements with efficient insert and remove operations",
        "code": '''import heapq

def solve(nums, k):
    heap = []
    for value in nums:
        heapq.heappush(heap, value)
        if len(heap) > k:
            heapq.heappop(heap)
    return heap[0] if heap else None
''',
    },
}


def tokenize(text: str) -> List[str]:
    return [token.lower() for token in TOKEN_RE.findall(text)]


def to_vector(tokens: List[str], vocab: List[str]) -> List[float]:
    counter = Counter(tokens)
    values = [float(counter.get(token, 0.0)) for token in vocab]
    norm = math.sqrt(sum(value * value for value in values)) or 1.0
    return [value / norm for value in values]


def cosine(vec_a: List[float], vec_b: List[float]) -> float:
    return sum(a * b for a, b in zip(vec_a, vec_b))


def load_model(model_path: Path) -> Dict:
    return json.loads(model_path.read_text())


def predict(model: Dict, prompt: str) -> Dict:
    vector = to_vector(tokenize(prompt), model["vocab"])
    scores = {label: cosine(vector, centroid) for label, centroid in model["centroids"].items()}
    label = max(scores, key=scores.get)
    template = LABEL_TEMPLATES[label]
    return {
        "label": label,
        "score": round(scores[label], 4),
        "reasoning": template["reasoning"],
        "code": template["code"],
    }
