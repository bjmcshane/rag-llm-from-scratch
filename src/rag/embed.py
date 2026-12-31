"""Turn text into unit-length vectors, so a dot product is cosine similarity.

The default encoder is BAAI/bge-small-en-v1.5 (33M params, 384 dims), a pretrained retrieval
model: https://huggingface.co/BAAI/bge-small-en-v1.5. It is downloaded once (~130 MB) into the
Hugging Face cache (~/.cache/huggingface) the first time it is used. With a corpus this small,
an embedding model trained from scratch would be far worse than one trained on millions of
question/passage pairs, so this is the one part of the system that is not built from scratch.

bge was trained with an instruction prefix on short queries and none on passages, and CLS
pooling. Both are reproduced here; skipping them costs retrieval quality.
"""

from typing import Protocol

import numpy as np
import torch

DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class Embedder(Protocol):
    name: str

    def encode(self, texts: list[str], is_query: bool = False) -> np.ndarray:
        """Return a float32 array of shape (len(texts), dim) with unit-length rows."""
        ...


def normalize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


class HFEmbedder:
    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        device: str = "auto",
        batch_size: int = 32,
        max_length: int = 512,
    ):
        from transformers import AutoModel, AutoTokenizer  # slow import; only when used

        from training.train import pick_device

        self.name = model_name
        self.device = torch.device(pick_device(device))
        self.batch_size = batch_size
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device).eval()

    @torch.no_grad()
    def encode(self, texts: list[str], is_query: bool = False) -> np.ndarray:
        if is_query:
            texts = [QUERY_PREFIX + t for t in texts]
        out = []
        for i in range(0, len(texts), self.batch_size):
            batch = self.tokenizer(
                texts[i : i + self.batch_size],
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            ).to(self.device)
            cls = self.model(**batch).last_hidden_state[:, 0]  # CLS pooling
            out.append(cls.float().cpu().numpy())
        dim = self.model.config.hidden_size
        return normalize(np.concatenate(out) if out else np.zeros((0, dim)))
