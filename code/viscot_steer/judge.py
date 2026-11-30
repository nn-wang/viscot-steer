"""DeepEyes V* rule scoring with an optional OpenAI-compatible judge."""

import argparse
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .data import CATEGORIES, read_jsonl

DEEP_EYES_JUDGE_SYSTEM_PROMPT = "You are a helpful assistant."
DEEP_EYES_JUDGE_TEMPLATE = """
Below are two answers to a question. Question is [Question], [Standard Answer] is the standard answer to the question, and [Model_answer] is the answer extracted from a model's output to this question.  Determine whether these two answers are consistent.
Note that [Model Answer] is consistent with [Standard Answer] whenever they are essentially the same. If the meaning is expressed in the same way, it is considered consistent, for example, 'pink' and 'it is pink'.
If they are consistent, Judement is 1; if they are different, Judement is 0. Just output Judement and don't output anything else.\n\n
"""
DEEP_EYES_JUDGE_EXAMPLES = [
    """
[Question]: Is the countertop tan or blue?
[Standard Answer]: A. The countertop is tan.
[Model_answer] : tan
Judgement: 1
""",
    """
[Question]: On which side of the picture is the barrier?
[Standard Answer]: A. The barrier is on the left side of the picture.
[Model_answer] : A
Judgement: 1
""",
    """
[Question]: Is the kite brown and large?
[Standard Answer]: A. Yes, the kite is brown and large.
[Model_answer] : Yes
Judgement: 1
""",
    """
[Question]: Are the spots on a giraffe?
[Standard Answer]: A. No, the spots are on a banana.
[Model_answer] : no
Judgement: 1
""",
    """
[Question]: Who is wearing pants?
[Standard Answer]: A. The boy is wearing pants.
[Model_answer] : C. The girl in the picture is wearing pants.
Judgement: 0
""",
    """
[Question]: Is the man phone both blue and closed?
[Standard Answer]: A. Yes, the man phone is both blue and closed.
[Model_answer] : No.
Judgement: 0
""",
    """
[Question]: What color is the towel in the center of the picture?
[Standard Answer]: A. The towel in the center of the picture is blue.
[Model_answer] : The towel in the center of the picture is pink.
Judgement: 0
""",
]


def answer_from_response(response):
    if "<answer>" in response and "</answer>" in response:
        return response.split("<answer>", 1)[1].split("</answer>", 1)[0].strip()
    return response


def rule(response, answer):
    prediction = answer_from_response(response)
    if "\\boxed{" in prediction:
        prediction = prediction.split("\\boxed{", 1)[1].split("}", 1)[0]
    if len(prediction) == 1:
        return prediction == "A", prediction
    if len(prediction) == 2 and "." in prediction:
        return "A" in prediction, prediction
    return f"A. {answer}" in prediction, prediction


def judge_prompt(question, answer, prediction):
    examples = "".join(example + "\n\n" for example in DEEP_EYES_JUDGE_EXAMPLES)
    return (DEEP_EYES_JUDGE_TEMPLATE + examples + f"\n[Question]: {question}\n"
            f"[Standard Answer]: {answer}\n[Model_answer] : {prediction}\nJudgement:")


def accuracy(rows):
    correct = sum(row["is_correct"] for row in rows)
    return dict(num_samples=len(rows), num_correct=correct, accuracy=correct / len(rows) if rows else None)


def score_directory(directory, client=None, judge_model=None, workers=8):
    rows = read_jsonl(directory / "predictions.jsonl")
    if not rows or len({row["sample_id"] for row in rows}) != len(rows):
        raise ValueError(f"Missing or duplicate predictions in {directory}")
    cache_path = directory / "judgments.jsonl"
    cache = {(item["model"], item["key"]): item for item in read_jsonl(cache_path)} if cache_path.exists() else {}
    requests = {}
    for row in rows:
        correct, prediction = rule(row["prediction_raw"], row["answer_text"])
        row["is_correct"] = row["rule_correct"] = correct
        if not correct and client is not None:
            prompt = judge_prompt(row["question"], f'A. {row["answer_text"]}', prediction)
            key = (judge_model, hashlib.sha256(prompt.encode()).hexdigest())
            row["judge_key"] = key
            if key not in cache:
                requests[key] = prompt

    def judge(item):
        key, prompt = item
        result = client.chat.completions.create(
            model=judge_model, temperature=0.0,
            messages=[{"role": "system", "content": DEEP_EYES_JUDGE_SYSTEM_PROMPT},
                      {"role": "user", "content": prompt}],
        )
        response = (result.choices[0].message.content or "").strip()
        verdict = response.rsplit("Judgement:", 1)[-1].strip()
        correct = "1" in verdict if "Judgement:" in response else verdict == "1"
        return key, dict(model=judge_model, key=key[1], response=response, correct=correct)

    if requests:
        with ThreadPoolExecutor(max_workers=workers) as pool, cache_path.open("a", encoding="utf-8", buffering=1) as handle:
            for key, result in pool.map(judge, requests.items()):
                cache[key] = result
                handle.write(json.dumps(result, ensure_ascii=False) + "\n")
    for row in rows:
        if "judge_key" in row:
            row["is_correct"] = cache[row["judge_key"]]["correct"]

    summary = accuracy(rows)
    bbox_scores = [row["bbox_iou"] for row in rows if row["bbox_iou"] is not None]
    summary.update(
        subsets={category: accuracy([row for row in rows if row["category"] == category])
                 for category in CATEGORIES},
        rule_accuracy=sum(row["rule_correct"] for row in rows) / len(rows),
        judge_model=judge_model,
        scoring="rule+llm" if client is not None else "rule",
        tool_call_rate=sum(row["has_tool_call"] for row in rows) / len(rows),
        mean_first_tool_bbox_iou=sum(bbox_scores) / len(bbox_scores) if bbox_scores else None,
        num_bbox_samples=len(bbox_scores),
    )
    path = directory / ("metrics.judged.json" if client is not None else "metrics.json")
    path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f'{path}: {summary["num_correct"]}/{summary["num_samples"]} = {summary["accuracy"]:.2%}', flush=True)
    return summary


def main():
    from openai import OpenAI

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", type=Path, nargs="+")
    parser.add_argument("--api-url", default=os.environ.get("JUDGE_API_URL", "http://127.0.0.1:8000/v1"))
    parser.add_argument("--model", default="Qwen/Qwen2.5-32B-Instruct")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    client = OpenAI(api_key=os.environ.get("JUDGE_API_KEY", "EMPTY"), base_url=args.api_url, timeout=120.0)
    for directory in args.directories:
        score_directory(directory, client, args.model, args.workers)


if __name__ == "__main__":
    main()
