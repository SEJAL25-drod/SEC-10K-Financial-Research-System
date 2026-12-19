from __future__ import annotations

from typing import Final

import numpy as np
import torch
from numpy.typing import NDArray
from sentence_transformers import SentenceTransformer

from config.logger import get_logger
from exceptions.base import EmbeddingError


class EmbeddingValidationError(EmbeddingError):
    """Raised when embedding input validation fails."""


class EmbeddingModel:
    """Provide deterministic text embeddings through SentenceTransformer.

    The model is loaded once per EmbeddingModel instance and remains loaded
    for the lifetime of that instance.
    """

    def __init__(
        self,
        model_name: str = "BAAI/bge-base-en-v1.5",
        batch_size: int = 32,
    ) -> None:
        """Initialize and load the configured embedding model.

        Raises:
            EmbeddingError: If the model cannot be loaded or its embedding
                dimension cannot be determined.
        """
        self._logger = get_logger(__name__)
        self._model_name = model_name
        self._batch_size = batch_size
        if self._batch_size <= 0:
            raise EmbeddingValidationError(
                "Batch size must be positive."
            )
        self._device: str = "cuda" if torch.cuda.is_available() else "cpu"
        self._model: SentenceTransformer
        self._dimension: int

        self._logger.info(
            "Loading embedding model '%s'.",
            self._model_name,
        )
        self._logger.info(
            "Embedding model device: %s.",
            self._device,
        )

        if self._device == "cuda":
            self._logger.info(
                "GPU: %s",
                torch.cuda.get_device_name(0),
            )

            self._logger.info(
                "CUDA Version: %s",
                torch.version.cuda,
            )

        try:
            self._model = SentenceTransformer(
                self._model_name,
                device=self._device,
            )

            embedding_dimension = (
                self._model.get_sentence_embedding_dimension()
            )

            if embedding_dimension is None or embedding_dimension <= 0:
                raise RuntimeError(
                    "The embedding model returned an invalid dimension."
                )

            self._dimension = int(embedding_dimension)

            self._logger.info(
                "Running embedding model warm-up."
            )

            with torch.inference_mode():
                self._model.encode(
                    "warmup",
                    batch_size=1,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                )

            self._logger.info(
                "Embedding model warm-up completed."
            )

        except Exception as exc:
            self._logger.exception(
                "Failed to load embedding model '%s' on device '%s'.",
                self._model_name,
                self._device,
            )
            raise EmbeddingError(
                "Failed to load embedding model "
                f"'{self._model_name}' on device '{self._device}'."
            ) from exc

        self._logger.info(
            "Embedding model '%s' loaded successfully.",
            self._model_name,
        )
        self._logger.info(
            "Embedding dimension: %d.",
            self._dimension,
        )
        self._logger.info(
            "Embedding batch size: %d.",
            self._batch_size,
        )

    def encode(self, text: str) -> NDArray[np.float32]:
        """Encode one text value into a normalized embedding.

        Args:
            text: Non-blank text to encode.

        Returns:
            A one-dimensional NumPy array with shape ``(dimension,)``.

        Raises:
            EmbeddingValidationError: If the text is None, is not a string,
                or is blank.
            EmbeddingError: If encoding fails or the model returns an
                unexpected result.
        """
        self._validate_text(text)

        try:
            with torch.inference_mode():
                embedding = self._model.encode(
                    text,
                    normalize_embeddings=True,
                    convert_to_numpy=True,
                    show_progress_bar=False,
                )
            result = np.asarray(embedding, dtype=np.float32)

            if not np.isfinite(result).all():
                raise EmbeddingError(
                    "Embedding contains NaN or infinite values."
                )

            norm = np.linalg.norm(result)

            if not np.isclose(
                norm,
                1.0,
                atol=1e-3,
            ):
                raise EmbeddingError(
                    f"Embedding vector is not normalized (norm={norm})."
                )

            if result.shape != (self._dimension,):
                raise RuntimeError(
                    "Embedding model returned an unexpected shape: "
                    f"{result.shape}; expected ({self._dimension},)."
                )

            return result
        except EmbeddingError:
            raise
        except Exception as exc:
            self._logger.exception(
                "Failed to encode text with embedding model '%s'.",
                self._model_name,
            )
            raise EmbeddingError(
                "Failed to encode text with embedding model "
                f"'{self._model_name}'."
            ) from exc

    def encode_batch(
        self,
        texts: list[str],
    ) -> NDArray[np.float32]:
        """Encode texts into normalized embeddings while preserving order.

        Args:
            texts: Ordered, non-empty list of non-blank text values.

        Returns:
            A two-dimensional NumPy array with shape
            ``(number_of_texts, dimension)``.

        Raises:
            EmbeddingValidationError: If texts is None, is not a list, is
                empty, or contains an invalid text value.
            EmbeddingError: If batch encoding fails or the model returns an
                unexpected result.
        """
        self._validate_texts(texts)

        batch_size = len(texts)
        self._logger.info(
            "Encoding embedding batch with size %d.",
            batch_size,
        )

        try:
            with torch.inference_mode():
                embeddings = self._model.encode(
                    texts,
                    batch_size=self._batch_size,
                    normalize_embeddings=True,
                    convert_to_numpy=True,
                    show_progress_bar=False,
                )
            result = np.asarray(embeddings, dtype=np.float32)

            if not np.isfinite(result).all():
                raise EmbeddingError(
                    "Batch embeddings contain NaN or infinite values."
                )

            norms = np.linalg.norm(
                result,
                axis=1,
            )

            if not np.allclose(
                norms,
                1.0,
                atol=1e-3,
            ):
                raise EmbeddingError(
                    "One or more embedding vectors are not normalized."
                )

            expected_shape = (batch_size, self._dimension)

            if result.shape != expected_shape:
                raise RuntimeError(
                    "Embedding model returned an unexpected batch shape: "
                    f"{result.shape}; expected {expected_shape}."
                )

            return result
        except EmbeddingError:
            raise
        except Exception as exc:
            self._logger.exception(
                "Failed to encode batch of size %d with embedding model '%s'.",
                batch_size,
                self._model_name,
            )
            raise EmbeddingError(
                "Failed to encode batch of "
                f"{batch_size} texts with embedding model "
                f"'{self._model_name}'."
            ) from exc

    @property
    def batch_size(self) -> int:
        """
        Return configured embedding batch size.
        """
        return self._batch_size

    @property
    def dimension(self) -> int:
        """Return the embedding vector dimension.

        Returns:
            The embedding vector dimension.
        """
        return self._dimension

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def device(self) -> str:
        """Return the model execution device.

        Returns:
            ``"cuda"`` when CUDA is available; otherwise ``"cpu"``.
        """
        return self._device

    @staticmethod
    def _validate_text(text: str) -> None:
        """Validate a single text value.

        Args:
            text: Text value to validate.

        Raises:
            EmbeddingValidationError: If the text is None, is not a string,
                or is blank.
        """
        if text is None:
            raise EmbeddingValidationError(
                "Embedding text cannot be None."
            )

        if not isinstance(text, str):
            raise EmbeddingValidationError(
                "Embedding text must be a string."
            )

        if not text.strip():
            raise EmbeddingValidationError(
                "Embedding text cannot be blank."
            )

    @classmethod
    def _validate_texts(cls, texts: list[str]) -> None:
        """Validate a batch of text values.

        Args:
            texts: Batch of text values to validate.

        Raises:
            EmbeddingValidationError: If texts is None, is not a list, is
                empty, or contains an invalid text value.
        """
        if texts is None:
            raise EmbeddingValidationError(
                "Embedding text batch cannot be None."
            )

        if not isinstance(texts, list):
            raise EmbeddingValidationError(
                "Embedding text batch must be a list."
            )

        if not texts:
            raise EmbeddingValidationError(
                "Embedding text batch cannot be empty."
            )

        for index, text in enumerate(texts):
            try:
                cls._validate_text(text)
            except EmbeddingValidationError as exc:
                raise EmbeddingValidationError(
                    f"Invalid embedding text at index {index}: {exc}"
                ) from exc
