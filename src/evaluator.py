import json
import logging
import time
from pathlib import Path
from typing import List

import requests
from bert_score import score as bert_score

from src.config import EVAL_RESULTS_PATH

logger = logging.getLogger(__name__)

FAITHFULNESS_PROMPT = """Given the following context and answer, rate the faithfulness
of the answer (how well it is grounded in the context).
Score from 0 to 1 (0=hallucination, 1=fully grounded).
Respond ONLY with a JSON: {{"score": float, "reason": str}}

CONTEXT: {context}
ANSWER: {answer}"""

ANSWER_RELEVANCY_PROMPT = """Given the question and answer, rate how relevant the answer
is to the question. Score from 0 to 1.
Respond ONLY with a JSON: {{"score": float, "reason": str}}

QUESTION: {question}
ANSWER: {answer}"""

CONTEXT_PRECISION_PROMPT = """Given the question and retrieved context, rate how relevant
the context is to answer the question. Score from 0 to 1.
Respond ONLY with a JSON: {{"score": float, "reason": str}}

QUESTION: {question}
CONTEXT: {context}"""


class Evaluator:
    """Evalue les reponses generees via BERTScore et un LLM Judge (Ollama)."""

    def __init__(
        self,
        llm_base_url: str = "http://localhost:11434",
        llm_model: str = "mistral",
        bertscore_model: str = "distilbert-base-uncased",
    ):
        self.llm_base_url = llm_base_url.rstrip("/")
        self.llm_model = llm_model
        self.bertscore_model = bertscore_model

    def evaluate_bertscore(self, predictions: List[str], references: List[str]) -> dict:
        """Retourne les scores BERTScore moyens {"precision", "recall", "f1"}."""
        precision, recall, f1 = bert_score(
            predictions, references, model_type=self.bertscore_model, verbose=False
        )
        return {
            "precision": precision.mean().item(),
            "recall": recall.mean().item(),
            "f1": f1.mean().item(),
        }

    def evaluate_llm_judge(self, query: str, prediction: str, reference: str, context: List[str]) -> dict:
        """Retourne les scores LLM Judge {"faithfulness", "answer_relevancy", "context_precision"}."""
        context_text = "\n\n".join(context)

        return {
            "faithfulness": self._judge(FAITHFULNESS_PROMPT.format(context=context_text, answer=prediction)),
            "answer_relevancy": self._judge(ANSWER_RELEVANCY_PROMPT.format(question=query, answer=prediction)),
            "context_precision": self._judge(CONTEXT_PRECISION_PROMPT.format(question=query, context=context_text)),
        }

    def evaluate_batch(
        self,
        queries: List[str],
        predictions: List[str],
        references: List[str],
        contexts: List[List[str]],
    ) -> dict:
        """Combine BERTScore et LLM Judge sur N exemples. Sauvegarde les resultats sur disque."""
        bertscore = self.evaluate_bertscore(predictions, references)

        judge_scores = [
            self.evaluate_llm_judge(query, prediction, reference, context)
            for query, prediction, reference, context in zip(queries, predictions, references, contexts)
        ]

        n = len(judge_scores)
        judge_average = {
            metric: (sum(s[metric] for s in judge_scores) / n if n else 0.0)
            for metric in ("faithfulness", "answer_relevancy", "context_precision")
        }

        results = {
            "n_queries": n,
            "bertscore": bertscore,
            "llm_judge_individual": judge_scores,
            "llm_judge_average": judge_average,
            "timestamp": time.time(),
        }

        self._save_results(results)
        return results

    def _judge(self, prompt: str) -> float:
        try:
            response = requests.post(
                f"{self.llm_base_url}/api/generate",
                json={"model": self.llm_model, "prompt": prompt, "stream": False, "options": {"temperature": 0.1}},
                timeout=60,
            )
            response.raise_for_status()
            parsed = json.loads(response.json().get("response", ""))
            return float(parsed["score"])
        except (requests.exceptions.RequestException, json.JSONDecodeError, KeyError, ValueError) as exc:
            logger.warning("echec du parsing LLM judge: %s", exc)
            return 0.0

    def _save_results(self, results: dict) -> None:
        path = Path(EVAL_RESULTS_PATH)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
