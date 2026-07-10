"""
Gemini LLM Provider
-------------------
Concrete implementation of BaseLLMProvider using Google's Gemini API
via the `google-genai` SDK (the current, actively maintained package).

Setup
-----
1. Install the SDK:
       pip install google-genai

2. Set the environment variable in your .env file:
       GEMINI_API_KEY=your-gemini-api-key-here
       GEMINI_MODEL=gemini-2.0-flash        # optional, defaults below

3. Use it:
       from app.services.llm.gemini import GeminiProvider

       provider = GeminiProvider()
       reply = await provider.chat([{"role": "user", "content": "Hello!"}])
"""

import logging
import os
from typing import Any, AsyncGenerator, Dict, List, Optional

from app.services.llm.base import BaseLLMProvider

logger = logging.getLogger("agentloop_breaker")

# --------------------------------------------------------------------------
# Optional import – the SDK is only required at runtime, not at import time,
# so the rest of the app still starts even if the package is not installed.
# --------------------------------------------------------------------------
try:
    from google import genai                        # type: ignore[import]
    from google.genai import types as genai_types   # type: ignore[import]
    _GENAI_AVAILABLE = True
except ImportError:  # pragma: no cover
    genai = None            # type: ignore[assignment]
    genai_types = None      # type: ignore[assignment]
    _GENAI_AVAILABLE = False


class GeminiProvider(BaseLLMProvider):
    """
    LLM provider backed by Google Gemini (google-genai SDK).

    Parameters
    ----------
    api_key:
        Gemini API key.  If not supplied, read from the ``GEMINI_API_KEY``
        environment variable.
    model:
        Default model to use (e.g. ``"gemini-2.0-flash"``).  Can be overridden
        per-call via the ``model`` keyword argument of ``chat`` / ``stream_chat``.
    """

    DEFAULT_MODEL = "gemini-2.0-flash"

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
    ) -> None:
        if not _GENAI_AVAILABLE:
            raise ImportError(
                "The 'google-genai' package is required for GeminiProvider. "
                "Install it with:  pip install google-genai"
            )

        self._api_key: str = api_key or os.environ.get("GEMINI_API_KEY", "")
        if not self._api_key:
            raise ValueError(
                "No Gemini API key found.  Set GEMINI_API_KEY in your .env file "
                "or pass `api_key` to GeminiProvider()."
            )

        self._default_model: str = (
            model
            or os.environ.get("GEMINI_MODEL", "")
            or self.DEFAULT_MODEL
        )

        # Create a single async-capable client reused across all calls
        self._client = genai.Client(api_key=self._api_key)
        logger.info("GeminiProvider initialised with model=%s", self._default_model)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _to_gemini_contents(
        messages: List[Dict[str, Any]],
    ) -> tuple[Optional[str], List["genai_types.ContentDict"]]:
        """
        Convert OpenAI-style messages into the google-genai Content format.

        Returns
        -------
        system_instruction:
            Extracted system prompt (or None if absent).
        contents:
            Remaining turns as a list of Content dicts for the API call.
        """
        system_instruction: Optional[str] = None
        contents: List[genai_types.ContentDict] = []

        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")

            if role == "system":
                # google-genai surfaces this as a separate system_instruction field
                system_instruction = content
                continue

            # google-genai uses "user" and "model" roles
            genai_role = "model" if role == "assistant" else "user"
            contents.append(
                genai_types.Content(
                    role=genai_role,
                    parts=[genai_types.Part(text=content)],
                )
            )

        return system_instruction, contents

    def _build_config(
        self,
        temperature: float,
        max_tokens: Optional[int],
        system_instruction: Optional[str] = None,
        **kwargs: Any,
    ) -> "genai_types.GenerateContentConfig":
        cfg: Dict[str, Any] = {"temperature": temperature}
        if max_tokens is not None:
            cfg["max_output_tokens"] = max_tokens
        if system_instruction:
            cfg["system_instruction"] = system_instruction
        cfg.update(kwargs)
        return genai_types.GenerateContentConfig(**cfg)

    # ------------------------------------------------------------------
    # BaseLLMProvider implementation
    # ------------------------------------------------------------------

    async def chat(
        self,
        messages: List[Dict[str, Any]],
        *,
        model: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        **kwargs: Any,
    ) -> str:
        """Non-streaming single-turn chat completion via Gemini."""
        system_instruction, contents = self._to_gemini_contents(messages)
        config = self._build_config(temperature, max_tokens, system_instruction, **kwargs)

        response = await self._client.aio.models.generate_content(
            model=model or self._default_model,
            contents=contents,
            config=config,
        )

        text: str = response.text or ""
        logger.info(
            "GeminiProvider.chat completed. model=%s, usage=%s",
            model or self._default_model,
            getattr(response, "usage_metadata", "?"),
        )
        return text

    async def stream_chat(
        self,
        messages: List[Dict[str, Any]],
        *,
        model: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        **kwargs: Any,
    ) -> AsyncGenerator[str, None]:
        """Streaming single-turn chat completion via Gemini."""
        system_instruction, contents = self._to_gemini_contents(messages)
        config = self._build_config(temperature, max_tokens, system_instruction, **kwargs)

        async for chunk in await self._client.aio.models.generate_content_stream(
            model=model or self._default_model,
            contents=contents,
            config=config,
        ):
            if chunk.text:
                yield chunk.text

        logger.info(
            "GeminiProvider.stream_chat completed. model=%s",
            model or self._default_model,
        )

    def count_tokens(self, messages: List[Dict[str, Any]]) -> int:
        """
        Estimate token count using Gemini's count_tokens API when available,
        falling back to the shared word-split estimator.
        """
        try:
            _, contents = self._to_gemini_contents(messages)
            # count_tokens is synchronous in the google-genai SDK
            result = self._client.models.count_tokens(
                model=self._default_model,
                contents=contents,
            )
            return result.total_tokens
        except Exception as exc:
            logger.warning(
                "GeminiProvider.count_tokens fell back to estimator: %s", exc
            )
            return self._simple_token_estimate(messages)
