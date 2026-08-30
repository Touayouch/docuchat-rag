import json
from unittest.mock import patch, MagicMock

import requests

from src.evaluator import Evaluator


@patch("src.evaluator.requests.post")
def test_judge_parses_valid_json(mock_post):
    response = MagicMock()
    response.raise_for_status.return_value = None
    response.json.return_value = {"response": json.dumps({"score": 0.8, "reason": "well grounded"})}
    mock_post.return_value = response

    evaluator = Evaluator()
    score = evaluator._judge("some prompt")

    assert score == 0.8


@patch("src.evaluator.requests.post")
def test_judge_falls_back_to_zero_on_invalid_json(mock_post):
    response = MagicMock()
    response.raise_for_status.return_value = None
    response.json.return_value = {"response": "not valid json at all"}
    mock_post.return_value = response

    evaluator = Evaluator()
    score = evaluator._judge("some prompt")

    assert score == 0.0


@patch("src.evaluator.requests.post")
def test_judge_falls_back_to_zero_on_connection_error(mock_post):
    mock_post.side_effect = requests.exceptions.ConnectionError("no server")

    evaluator = Evaluator()
    score = evaluator._judge("some prompt")

    assert score == 0.0


@patch("src.evaluator.requests.post")
def test_evaluate_llm_judge_returns_three_scores(mock_post):
    response = MagicMock()
    response.raise_for_status.return_value = None
    response.json.return_value = {"response": json.dumps({"score": 0.5, "reason": "ok"})}
    mock_post.return_value = response

    evaluator = Evaluator()
    result = evaluator.evaluate_llm_judge("question?", "answer", "reference", ["context chunk"])

    assert result == {"faithfulness": 0.5, "answer_relevancy": 0.5, "context_precision": 0.5}
