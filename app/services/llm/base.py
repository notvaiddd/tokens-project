"""
Base LLM Provider
-----------------
Abstract interface that every concrete LLM provider must implement.

Usage
-----
1. Subclass `BaseLLMProvider`.
2. Implement all abstract methods.
3. Pass your provider instance wherever an LLM is needed.

Example
-------
    from app.services.llm.gemini import GeminiProvider

    provider = GeminiProvider()
    response = await provider.chat("Hello!")
"""

import logging
from abc import ABC, abstractmethod
from typing import Any, AsyncGenerator, Dict, List, Optional

logger = logging.getLogger("agentloop_breaker")


class BaseLLMProvider(ABC):
    """
    Generic, provider-agnostic interface for a Large Language Model.

    Subclass this and implement:
      - `chat`           – single-turn, non-streaming completion
      - `stream_chat`    – single-turn, streaming completion
      - `count_tokens`   – estimate token usage for a list of messages

    All three must be implemented; the rest of the codebase relies only on
    this interface so swapping providers requires zero changes elsewhere.
    """

    # ------------------------------------------------------------------
    # Abstract API – every provider MUST implement these
    # ------------------------------------------------------------------

    @abstractmethod
    async def chat(
        self,
        messages: List[Dict[str, Any]],
        *,
        model: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        **kwargs: Any,
    ) -> str:
        """
        Send a list of messages and return the assistant reply as a plain string.

        Parameters
        ----------
        messages:
            OpenAI-style list of {"role": ..., "content": ...} dicts.
        model:
            Provider model name override.  Falls back to the provider's default.
        temperature:
            Sampling temperature (0 = deterministic, 1 = creative).
        max_tokens:
            Hard cap on generated tokens.  None means provider default.
        **kwargs:
            Any additional provider-specific parameters.

        Returns
        -------
        str
            The assistant's response text.
        """
        ...

    @abstractmethod
    async def stream_chat(
        self,
        messages: List[Dict[str, Any]],
        *,
        model: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        **kwargs: Any,
    ) -> AsyncGenerator[str, None]:
        """
        Stream a chat completion, yielding text chunks as they arrive.

        Parameters
        ----------
        messages:
            OpenAI-style list of {"role": ..., "content": ...} dicts.
        model:
            Provider model name override.
        temperature:
            Sampling temperature.
        max_tokens:
            Hard cap on generated tokens.
        **kwargs:
            Any additional provider-specific parameters.

        Yields
        ------
        str
            Successive text delta chunks from the model.
        """
        # This annotation satisfies the return-type checker; the body is
        # implemented by the subclass.
        yield  # pragma: no cover

    @abstractmethod
    def count_tokens(self, messages: List[Dict[str, Any]]) -> int:
        """
        Estimate the number of tokens consumed by the given messages.

        This is used for pre-flight budget checks and loop-detection
        heuristics.  An approximation is acceptable when an exact count
        is not available via the provider's API.

        Parameters
        ----------
        messages:
            OpenAI-style list of {"role": ..., "content": ...} dicts.

        Returns
        -------
        int
            Estimated token count.
        """
        ...

    # ------------------------------------------------------------------
    # Optional hooks – override if your provider needs them
    # ------------------------------------------------------------------

    async def on_startup(self) -> None:
        """
        Called once at application startup (e.g., to warm up a connection pool).
        Override if your provider needs initialisation beyond __init__.
        """
        logger.debug("%s.on_startup() – no-op (override to customise)", self.__class__.__name__)

    async def on_shutdown(self) -> None:
        """
        Called once at application shutdown (e.g., to close a client session).
        Override to clean up provider-specific resources.
        """
        logger.debug("%s.on_shutdown() – no-op (override to customise)", self.__class__.__name__)

    # ------------------------------------------------------------------
    # Helpers shared by all providers
    # ------------------------------------------------------------------

    @staticmethod
    def _simple_token_estimate(messages: List[Dict[str, Any]]) -> int:
        """
        Fallback word-split token estimator for providers without a native
        tokenizer SDK.  Uses the common ~4 chars / token heuristic plus the
        standard 4-token per-message overhead used by OpenAI.
        """
        total = 0
        for msg in messages:
            content = msg.get("content", "") or ""
            role = msg.get("role", "") or ""
            # 4-token overhead per message (role, separator, etc.)
            total += len(content.split()) + len(role.split()) + 4
        return total

    def __repr__(self) -> str:  # pragma: no cover
        return f"<{self.__class__.__name__}>"
