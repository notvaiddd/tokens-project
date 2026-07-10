"""
LLM Provider Dependency
-----------------------
Manages a single, application-wide LLM provider instance (singleton).

How it works
------------
1.  On startup, `main.py` calls `set_llm_provider(GeminiProvider())` once.
2.  Any route or service that needs the provider declares it as a FastAPI
    dependency:

        from fastapi import Depends
        from app.config.dependencies import get_llm_provider
        from app.services.llm.base import BaseLLMProvider

        @router.post("/chat")
        async def chat(provider: BaseLLMProvider = Depends(get_llm_provider)):
            reply = await provider.chat(messages)

3.  Swapping providers requires only changing the one `set_llm_provider()`
    call in `main.py` — no other file needs to change.

Adding a new provider
---------------------
    # main.py  (lifespan)
    from app.services.llm.gemini import GeminiProvider   # ← swap this line
    set_llm_provider(GeminiProvider())
"""

import logging
from typing import Optional

from app.services.llm.base import BaseLLMProvider

logger = logging.getLogger("agentloop_breaker")

# ---------------------------------------------------------------------------
# Module-level singleton – set exactly once at startup
# ---------------------------------------------------------------------------
_llm_provider: Optional[BaseLLMProvider] = None


def set_llm_provider(provider: BaseLLMProvider) -> None:
    """
    Store the application-wide LLM provider.
    Call this once inside the FastAPI lifespan startup block.
    """
    global _llm_provider
    _llm_provider = provider
    logger.info("LLM provider registered: %s", provider)


def get_llm_provider() -> BaseLLMProvider:
    """
    FastAPI dependency – returns the singleton provider.

    Raises
    ------
    RuntimeError
        If called before `set_llm_provider()` has been invoked (i.e., before
        the application has fully started up).
    """
    if _llm_provider is None:
        raise RuntimeError(
            "LLM provider has not been initialised. "
            "Ensure set_llm_provider() is called inside the FastAPI lifespan startup block."
        )
    return _llm_provider
