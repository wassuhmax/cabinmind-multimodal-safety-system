from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .config import settings
from .schemas import KnowledgeSource


@dataclass
class Document:
    title: str
    text: str


def load_knowledge() -> list[Document]:
    docs: list[Document] = []
    knowledge_dir = settings.project_root / "data" / "knowledge"
    for path in sorted(knowledge_dir.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        blocks = [b.strip() for b in re.split(r"\n(?=## )", text) if b.strip()]
        for index, block in enumerate(blocks, start=1):
            first_line = block.splitlines()[0].lstrip("# ")
            docs.append(Document(title=f"{path.stem}/{first_line or index}", text=block))
    if not docs:
        raise RuntimeError(f"知识库为空：{knowledge_dir}")
    return docs


class KnowledgeRetriever:
    def __init__(self) -> None:
        self.docs = load_knowledge()
        self.texts = [doc.text for doc in self.docs]
        self.mode = settings.retriever_mode
        self.vectorizer = None
        self.doc_vectors = None
        self.embedding_model = None

        if self.mode == "bge":
            from sentence_transformers import SentenceTransformer

            self.embedding_model = SentenceTransformer(settings.embedding_model_path)
            self.doc_vectors = self.embedding_model.encode(
                self.texts, normalize_embeddings=True, show_progress_bar=False
            )
        else:
            self.vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(2, 4))
            self.doc_vectors = self.vectorizer.fit_transform(self.texts)

    def search(
        self,
        query: str,
        top_k: int | None = None,
        *,
        min_score: float = 0.0,
        diversity_lambda: float = 0.0,
    ) -> list[KnowledgeSource]:
        k = min(top_k or settings.top_k, len(self.docs))
        if self.mode == "bge":
            query_vector = self.embedding_model.encode([query], normalize_embeddings=True)
            scores = np.asarray(query_vector @ self.doc_vectors.T)[0]
        else:
            query_vector = self.vectorizer.transform([query])
            scores = cosine_similarity(query_vector, self.doc_vectors)[0]

        candidates = [int(index) for index in np.argsort(scores)[::-1] if float(scores[index]) >= min_score]
        if diversity_lambda > 0 and candidates:
            # MMR balances query relevance and redundancy among selected chunks.
            lam = max(0.0, min(1.0, diversity_lambda))
            selected: list[int] = []
            while candidates and len(selected) < k:
                best_index = None
                best_value = float("-inf")
                for index in candidates:
                    if selected:
                        pairwise = cosine_similarity(
                            self.doc_vectors[index:index + 1], self.doc_vectors[selected]
                        )[0]
                        redundancy = float(np.max(pairwise))
                    else:
                        redundancy = 0.0
                    value = lam * float(scores[index]) - (1.0 - lam) * redundancy
                    if value > best_value:
                        best_value, best_index = value, index
                selected.append(best_index)
                candidates.remove(best_index)
            indices = selected
        else:
            indices = candidates[:k]
        return [
            KnowledgeSource(
                title=self.docs[i].title,
                text=self.docs[i].text,
                score=float(scores[i]),
            )
            for i in indices
        ]

