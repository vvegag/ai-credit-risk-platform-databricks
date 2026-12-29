"""Módulo de geração de embeddings."""
import os
from typing import List, Optional, Union

import numpy as np
from sentence_transformers import SentenceTransformer

from .config import CONFIG


class EmbeddingModel:
    """Gerenciador de modelo de embeddings."""

    def __init__(
        self, model_name: Optional[str] = None, hf_token: Optional[str] = None
    ) -> None:
        """Inicializa o modelo de embeddings.

        Args:
            model_name: Nome do modelo sentence-transformers
            hf_token: Token Hugging Face (opcional)
        """
        assert CONFIG.embedding is not None
        self.model_name: str = model_name or CONFIG.embedding.model_name
        self.hf_token: Optional[str] = hf_token or CONFIG.embedding.hf_token

        if self.hf_token:
            os.environ["HF_TOKEN"] = self.hf_token

        self.model: SentenceTransformer = SentenceTransformer(self.model_name)
        self.dimension: int = (
            self.model.get_sentence_embedding_dimension() or CONFIG.embedding.dimension
        )

    def encode(
        self, text: Union[str, List[str]], show_progress: bool = False
    ) -> np.ndarray:
        """Gera embeddings para texto(s).

        Args:
            text: Texto único ou lista de textos
            show_progress: Mostrar barra de progresso

        Returns:
            Array numpy com embeddings
        """
        return self.model.encode(
            text,
            show_progress_bar=show_progress,
            convert_to_numpy=True,
        )

    def encode_batch(
        self, texts: List[str], batch_size: int = 32
    ) -> np.ndarray:
        """Gera embeddings em lote.

        Args:
            texts: Lista de textos
            batch_size: Tamanho do lote

        Returns:
            Array numpy com embeddings
        """
        return self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=True,
            convert_to_numpy=True,
        )