import json
import logging
from typing import AsyncGenerator, Dict, Any, Optional
import httpx
import tiktoken

logger = logging.getLogger("agentloop_breaker")

class LLMClient:
    def __init__(self, upstream_url: str = "https://api.openai.com/v1", default_api_key: Optional[str] = None):
        """
        Initializes the upstream LLM streaming client.
        """
        self.upstream_url = upstream_url.rstrip("/")
        self.default_api_key = default_api_key
        try:
            self.encoder = tiktoken.get_encoding("cl100k_base")
            logger.info("Tiktoken encoder cl100k_base initialized for token counting.")
        except Exception as e:
            logger.warning(f"Failed to load tiktoken encoder: {e}. Falling back to simple word count.")
            self.encoder = None

    def _count_tokens(self, text: str) -> int:
        if not text:
            return 0
        if self.encoder:
            try:
                return len(self.encoder.encode(text))
            except Exception:
                pass
        return len(text.split())

    def _count_messages_tokens(self, messages: list) -> int:
        count = 0
        for msg in messages:
            content = msg.get("content", "")
            role = msg.get("role", "")
            count += self._count_tokens(content) + self._count_tokens(role) + 4
        return count

    async def stream_chat_completion(
        self, 
        payload: Dict[str, Any], 
        api_key: Optional[str] = None
    ) -> AsyncGenerator[str, None]:
        """
        Forwards the chat completion payload to upstream provider in streaming mode.
        Tracks input and generated tokens in real time.
        """
        url = f"{self.upstream_url}/chat/completions"
        
        # Use provided key, default key, or empty
        key = api_key or self.default_api_key or ""
        headers = {
            "Content-Type": "application/json",
        }
        if key:
            headers["Authorization"] = f"Bearer {key}"

        # Estimate input tokens
        input_tokens = self._count_messages_tokens(payload.get("messages", []))
        logger.info(f"Forwarding payload to upstream. Estimated input tokens: {input_tokens}")
        
        output_tokens = 0
        accumulated_text = ""

        # Enforce stream = True if not present to ensure streaming compatibility
        # If client wanted non-streaming, they would hit another endpoint or handle it.
        # But we assume the proxy route is designed for streaming.
        if "stream" not in payload:
            payload["stream"] = True

        timeout = httpx.Timeout(60.0, connect=10.0)
        async with httpx.AsyncClient(timeout=timeout) as client:
            try:
                async with client.stream("POST", url, json=payload, headers=headers) as response:
                    if response.status_code != 200:
                        error_body = await response.aread()
                        err_msg = error_body.decode('utf-8', errors='ignore')
                        logger.error(f"Upstream returned error {response.status_code}: {err_msg}")
                        # Return OpenAI-like error event
                        error_event = {
                            "error": {
                                "message": f"Upstream provider returned status {response.status_code}",
                                "type": "upstream_error",
                                "detail": err_msg
                            }
                        }
                        yield f"data: {json.dumps(error_event)}\n\n"
                        yield "data: [DONE]\n\n"
                        return

                    async for line in response.aiter_lines():
                        if not line.strip():
                            continue
                        
                        yield line + "\n"
                        
                        # Check for token estimation
                        if line.startswith("data: "):
                            data_str = line[6:].strip()
                            if data_str == "[DONE]":
                                continue
                            try:
                                data_json = json.loads(data_str)
                                choices = data_json.get("choices", [])
                                if choices:
                                    delta = choices[0].get("delta", {})
                                    content = delta.get("content", "")
                                    if content:
                                        accumulated_text += content
                                        output_tokens += self._count_tokens(content)
                            except Exception:
                                # Safe ignore if json structure is different
                                pass

            except Exception as e:
                logger.error(f"HTTP connection to upstream failed: {e}")
                error_event = {
                    "error": {
                        "message": "Connection to upstream failed",
                        "type": "connection_error",
                        "detail": str(e)
                    }
                }
                yield f"data: {json.dumps(error_event)}\n\n"
                yield "data: [DONE]\n\n"
                return

        total_tokens = input_tokens + output_tokens
        logger.info(
            f"Streaming complete. Token usage - Input: {input_tokens}, "
            f"Output: {output_tokens}, Total: {total_tokens}."
        )
