"""
Gemini LLM Provider
-------------------
Concrete implementation of BaseLLMProvider using Google's Gemini API
via the `google-generativeai` SDK.

Setup
-----
1. Install the SDK:
       pip install google-generativeai

2. Set the environment variable in your .env file:
       GEMINI_API_KEY=your-gemini-api-key-here
       GEMINI_MODEL=gemini-1.5-pro        # optional, defaults below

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
    import google.generativeai as genai  # type: ignore[import]
    _GENAI_AVAILABLE = True
except ImportError:  # pragma: no cover
    genai = None  # type: ignore[assignment]
    _GENAI_AVAILABLE = False


class GeminiProvider(BaseLLMProvider):
    """
    LLM provider backed by Google Gemini.

    Parameters
    ----------
    api_key:
        Gemini API key.  If not supplied, read from the ``GEMINI_API_KEY``
        environment variable.
    model:
        Default model to use (e.g. ``"gemini-1.5-pro"``).  Can be overridden
        per-call via the ``model`` keyword argument of ``chat`` / ``stream_chat``.
    """

    DEFAULT_MODEL = "gemini-1.5-pro"

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
    ) -> None:
        if not _GENAI_AVAILABLE:
            raise ImportError(
                "The 'google-generativeai' package is required for GeminiProvider. "
                "Install it with:  pip install google-generativeai"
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

        # Configure the SDK once
        genai.configure(api_key=self._api_key)
        logger.info("GeminiProvider initialised with model=%s", self._default_model)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _build_model(self, model: Optional[str] = None) -> "genai.GenerativeModel":
        """Return a GenerativeModel for the requested (or default) model name."""
        return genai.GenerativeModel(model or self._default_model)

    @staticmethod
    def _to_gemini_history(
        messages: List[Dict[str, Any]],
    ) -> tuple[List[Dict[str, Any]], str]:
        """
        Convert OpenAI-style messages into Gemini's format.

        Returns
        -------
        history:
            All messages except the final user turn, in Gemini format.
        last_user_message:
            The content of the last user message to send as the new prompt.
        """
        gemini_messages: List[Dict[str, Any]] = []
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")

            # Gemini uses "user" and "model" roles
            if role == "assistant":
                role = "model"
            elif role == "system":
                # Prepend system prompts as a user turn so Gemini sees them
                role = "user"

            gemini_messages.append({"role": role, "parts": [content]})

        # The last message must be the user's prompt
        if gemini_messages and gemini_messages[-1]["role"] == "user":
            last_prompt = gemini_messages[-1]["parts"][0]
            history = gemini_messages[:-1]
        else:
            # Fallback: treat everything as history and send an empty prompt
            last_prompt = ""
            history = gemini_messages

        return history, last_prompt

    def _generation_config(
        self,
        temperature: float,
        max_tokens: Optional[int],
        **kwargs: Any,
    ) -> "genai.types.GenerationConfig":
        cfg: Dict[str, Any] = {"temperature": temperature}
        if max_tokens is not None:
            cfg["max_output_tokens"] = max_tokens
        cfg.update(kwargs)
        return genai.types.GenerationConfig(**cfg)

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
        gen_model = self._build_model(model)
        history, last_prompt = self._to_gemini_history(messages)
        config = self._generation_config(temperature, max_tokens)

        chat_session = gen_model.start_chat(history=history)
        response = await chat_session.send_message_async(last_prompt, generation_config=config)
        text: str = response.text
        logger.info(
            "GeminiProvider.chat completed. model=%s, prompt_tokens=%s, candidates_tokens=%s",
            model or self._default_model,
            getattr(response.usage_metadata, "prompt_token_count", "?"),
            getattr(response.usage_metadata, "candidates_token_count", "?"),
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
        gen_model = self._build_model(model)
        history, last_prompt = self._to_gemini_history(messages)
        config = self._generation_config(temperature, max_tokens)

        chat_session = gen_model.start_chat(history=history)
        response_stream = await chat_session.send_message_async(
            last_prompt,
            generation_config=config,
            stream=True,
        )

        async for chunk in response_stream:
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
            gen_model = self._build_model()
            _, last_prompt = self._to_gemini_history(messages)
            # count_tokens accepts a plain string
            result = gen_model.count_tokens(last_prompt)
            return result.total_tokens
        except Exception as exc:
            logger.warning(
                "GeminiProvider.count_tokens fell back to estimator: %s", exc
            )
            return self._simple_token_estimate(messages)
