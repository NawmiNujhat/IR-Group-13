import os
import pickle
import numpy as np
from typing import TYPE_CHECKING
from sklearn.metrics.pairwise import cosine_similarity
from rank_bm25 import BM25Okapi

from src.Retriever.abstractRetriever import AbstractRetriever
from src.Entity.query import AbstractQuery

if TYPE_CHECKING:
    from src.Embedder.LMEmbedder import LMEmbedder


class HybridRetriever(AbstractRetriever):
    """
    Hybrid retriever that linearly fuses dense and BM25 sparse signals.
    """

    cls_type = "hybrid"

    def __init__(
        self,
        model: "LMEmbedder",
        query_path: str,
        embedding_dir: str,
        chunks_dir: str,
        output_dir: str,
        num_chunks: int = 10,
        alpha: float = 0.5,
    ):
        super().__init__(model=model, query_path=query_path, output_dir=output_dir, chunks_dir=chunks_dir, num_chunks=num_chunks)
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha must be in [0, 1].")
        self.alpha = alpha
        self.dense_embedding_dir = embedding_dir

    def load_dest_embeddings(self) -> dict[str, np.ndarray]:
        dests_embs = dict()
        pkls = [f for f in os.listdir(self.dense_embedding_dir)]

        for i in range(0, len(pkls)):
            if pkls[i].endswith(".pkl"):
                city_name = pkls[i].rsplit("_emb", 1)[0]
                dests_embs[city_name] = pickle.load(open(f"{self.dense_embedding_dir}/{pkls[i]}", "rb"))

        return dests_embs

    def load_data(self) -> tuple[dict[str, list[str]], dict[str, np.ndarray]]:
        dest_chunks, _ = super().load_data()
        dest_embs = self.load_dest_embeddings()
        return dest_chunks, dest_embs

    @staticmethod
    def _minmax_normalize(scores: np.ndarray) -> np.ndarray:
        min_s = np.min(scores)
        max_s = np.max(scores)
        if max_s - min_s == 0:
            return np.zeros_like(scores)
        return (scores - min_s) / (max_s - min_s)

    def retrieval_for_dest(self, query: AbstractQuery | dict, dest_emb: np.ndarray, dest_chunks: list[str]) -> tuple[float, list[str]]:
        if isinstance(query, dict):
            query_text = query["text"]
            query_emb = query["emb"]
        else:
            query_text = query.get_reformulation()
            query_emb = self.model.encode(query_text)

        # Dense signal
        dense_scores = cosine_similarity(dest_emb, query_emb).flatten()

        # Sparse BM25 signal
        tokenized_corpus = [doc.split(" ") for doc in dest_chunks]
        bm25 = BM25Okapi(tokenized_corpus)
        sparse_scores = bm25.get_scores(query_text.split(" "))

        # Score fusion
        dense_norm = self._minmax_normalize(dense_scores)
        sparse_norm = self._minmax_normalize(sparse_scores)
        hybrid_scores = self.alpha * dense_norm + (1.0 - self.alpha) * sparse_norm

        top_idx = np.argsort(hybrid_scores)[-self.num_chunks:]
        top_score = hybrid_scores[top_idx]
        avg_score = self.calculate_city_score(top_score)

        chunks = np.array(dest_chunks)
        top_chunks = chunks[top_idx].tolist()

        return avg_score, top_chunks
