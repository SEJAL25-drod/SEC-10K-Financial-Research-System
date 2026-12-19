"""
Tokenization service.

Provides a centralized interface for token counting,
chunk sizing, and token-aware splitting.

Every chunker should use this service instead of
calling tiktoken directly.
"""

from __future__ import annotations

import tiktoken

from config.logger import get_logger

logger = get_logger(__name__)


class TokenService:
    """
    Shared tokenizer service.
    """

    DEFAULT_MODEL = "cl100k_base"

    def __init__(

        self,

        model_name: str = DEFAULT_MODEL,

    ):

        self.encoding = tiktoken.get_encoding(

            model_name

        )

        logger.info(

            "Tokenizer initialized: %s",

            model_name,

        )

    # ---------------------------------------------------------
    # Public API
    # ---------------------------------------------------------

    def count_tokens(

        self,

        text: str,

    ) -> int:
        """
        Count tokens in text.
        """

        if not text:

            return 0

        return len(

            self.encoding.encode(text)

        )

    def count_words(

        self,

        text: str,

    ) -> int:
        """
        Count words.
        """

        if not text:

            return 0

        return len(

            text.split()

        )

    def exceeds_limit(

        self,

        text: str,

        max_tokens: int,

    ) -> bool:
        """
        Check whether text exceeds the token limit.
        """

        return (

            self.count_tokens(text)

            > max_tokens

        )

    def estimate_characters(

        self,

        tokens: int,

    ) -> int:
        """
        Approximate number of characters.

        Useful for UI estimates.
        """

        return tokens * 4

    def estimate_tokens(

        self,

        characters: int,

    ) -> int:
        """
        Approximate number of tokens.
        """

        return characters // 4