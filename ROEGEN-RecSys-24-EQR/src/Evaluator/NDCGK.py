import math
from src.Evaluator.BaseEvaluator import Evaluator


class NDCGK(Evaluator):
    def __init__(self, ground_truth_path: str, ranked_result_path: str, output_path: str, k: int):
        super().__init__(ground_truth_path, ranked_result_path, output_path)
        self.k = k

    def evaluate(self, ground_truth: list[str], ranked_list: list[str]) -> float:
        if not ground_truth:
            return 0.0

        k = min(self.k, len(ranked_list))
        if k == 0:
            return 0.0

        gt_set = set(ground_truth)

        dcg = 0.0
        for idx, item in enumerate(ranked_list[:k]):
            rel = 1.0 if item in gt_set else 0.0
            dcg += rel / math.log2(idx + 2)

        ideal_hits = min(k, len(gt_set))
        idcg = 0.0
        for idx in range(ideal_hits):
            idcg += 1.0 / math.log2(idx + 2)

        if idcg == 0.0:
            return 0.0
        return dcg / idcg
