"""Golden-dataset evaluation harness for retrieval, faithfulness, latency, and cost."""

from eval.dataset import load_golden_dataset
from eval.run_eval import main, run_evaluation

__all__ = ["load_golden_dataset", "main", "run_evaluation"]
