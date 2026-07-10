import uuid
import logging
from typing import AsyncGenerator, Optional
from fastapi import APIRouter, Depends, Header, Request, HTTPException
from fastapi.responses import StreamingResponse

from app.schemas.proxy import ChatCompletionRequest
from app.services.context_pruner import ContextPruner
from app.services.llm.base import BaseLLMProvider
from app.config.dependencies import get_llm_provider

router = APIRouter()
logger = logging.getLogger("agentloop_breaker")

@router.post("/chat/completions")
async def proxy_chat_completions(
    request: Request,
    payload: ChatCompletionRequest,
    llm_provider: BaseLLMProvider = Depends(get_llm_provider),
    x_agent_session_id: Optional[str] = Header(None, alias="X-Agent-Session-ID"),
    authorization: Optional[str] = Header(None)
):
    """
    Intercepted streaming completions endpoint.
    Performs loop detection using embeddings, prunes context if flagged, and proxies outbound request.
    """
    # 1. Resolve X-Agent-Session-ID
    session_id = x_agent_session_id
    if not session_id:
        session_id = f"session-gen-{uuid.uuid4().hex[:8]}"
        logger.info(f"No X-Agent-Session-ID header provided. Generated runtime session ID: {session_id}")
    else:
        logger.info(f"Processing request for session ID: {session_id}")

    # 2. Extract loop detector from application state
    loop_detector = getattr(request.app.state, "loop_detector", None)

    if not loop_detector:
        raise HTTPException(
            status_code=500,
            detail="Internal service (Loop Detector) not fully initialized on server start."
        )

    # 3. Read messages
    messages = payload.messages
    if not messages:
        raise HTTPException(status_code=400, detail="Chat completion request messages list is empty.")

    # Find the last content sent in the context
    last_message_content = messages[-1].content
    
    # 4. Run Loop Detection (using run_in_threadpool for CPU-bound sentence similarity)
    from fastapi.concurrency import run_in_threadpool
    loop_detected, similarity_score, matched_text = await run_in_threadpool(
        loop_detector.detect_loop, session_id, last_message_content
    )
    
    # Convert Pydantic request to dictionary payload
    outbound_payload = payload.model_dump(exclude_none=True)
    
    # Track extra variables to pass metadata downstream if needed (like loop diagnostics headers)
    response_headers = {
        "X-Agent-Session-ID": session_id,
        "X-Loop-Detected": "true" if loop_detected else "false",
        "X-Loop-Similarity": f"{similarity_score:.4f}"
    }

    if loop_detected:
        logger.warning(
            f"🚨 LOOP DETECTED on session '{session_id}'! Cosine Similarity = {similarity_score:.4f} (threshold: 0.92).\n"
            f"-> Matched Text: '{matched_text}'\n"
            f"-> Triggering context pruning (middle 70% removal)."
        )
        # Apply pruning logic
        pruned_messages = ContextPruner.prune_messages(messages)
        outbound_payload["messages"] = pruned_messages
    else:
        logger.info(f"✅ Session '{session_id}': No loop detected. Cosine Similarity = {similarity_score:.4f}")
        # Just convert model instances to dicts
        outbound_payload["messages"] = [msg.model_dump() for msg in messages]

    # 5. Extract Upstream Bearer Token from Request Authorization Header
    upstream_key = None
    if authorization and authorization.startswith("Bearer "):
        upstream_key = authorization[len("Bearer "):].strip()

    # 6. Stream from the LLM provider
    # Convert messages to the plain-dict format the provider expects
    outbound_messages = outbound_payload["messages"]

    async def response_streamer() -> AsyncGenerator[str, None]:
        async for chunk in llm_provider.stream_chat(outbound_messages):
            # Wrap each text chunk in SSE format so clients receive a
            # standard text/event-stream response.
            import json as _json
            sse_event = _json.dumps({"choices": [{"delta": {"content": chunk}}]})
            yield f"data: {sse_event}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        response_streamer(), 
        media_type="text/event-stream",
        headers=response_headers
    )
