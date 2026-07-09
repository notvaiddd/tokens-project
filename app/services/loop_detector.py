import logging
from typing import List, Optional, Tuple
import numpy as np
from sentence_transformers import SentenceTransformer, util

logger = logging.getLogger("agentloop_breaker")

class LoopDetector:
    def __init__(self, redis_client = None, model_name: str = "all-MiniLM-L6-v2"):
        """
        Initializes the Loop Detector.
        If redis_client is provided, it uses Redis to persist/fetch history.
        Otherwise, it falls back to in-memory dictionary storage.
        """
        logger.info(f"Loading sentence-transformer model: {model_name}...")
        self.model = SentenceTransformer(model_name)
        logger.info("Model loaded successfully.")
        self.redis = redis_client
        # In-memory backup store if Redis is not configured or fails
        self._memory_store = {}

    def set_redis_client(self, redis_client):
        self.redis = redis_client

    def _get_history(self, session_id: str) -> List[str]:
        if self.redis:
            try:
                # Retrieve from Redis list
                key = f"session:{session_id}:history"
                messages = self.redis.lrange(key, 0, -1)
                if messages:
                    return [msg.decode('utf-8') for msg in messages]
            except Exception as e:
                logger.error(f"Redis get history failed for session {session_id}: {e}. Falling back to in-memory.")
        
        return self._memory_store.get(session_id, [])

    def _add_history(self, session_id: str, message: str):
        if self.redis:
            try:
                key = f"session:{session_id}:history"
                self.redis.rpush(key, message)
                # Keep only the last 10 messages to manage context size and memory
                self.redis.ltrim(key, -10, -1)
                return
            except Exception as e:
                logger.error(f"Redis save history failed for session {session_id}: {e}. Falling back to in-memory.")
        
        if session_id not in self._memory_store:
            self._memory_store[session_id] = []
        self._memory_store[session_id].append(message)
        if len(self._memory_store[session_id]) > 10:
            self._memory_store[session_id] = self._memory_store[session_id][-10:]

    def detect_loop(self, session_id: str, new_message: str) -> Tuple[bool, float, Optional[str]]:
        """
        Checks if the new message is semantically similar to any of the last 3 turns.
        Returns:
            - loop_detected: bool
            - similarity_score: float
            - matched_message: Optional[str]
        """
        history = self._get_history(session_id)
        
        # If there are no previous messages in this session, save it and return no loop
        if not history:
            self._add_history(session_id, new_message)
            return False, 0.0, None
        
        # Extract the last 3 turns
        turns_to_compare = history[-3:]
        
        # Calculate embeddings
        new_embedding = self.model.encode(new_message, convert_to_tensor=True)
        history_embeddings = self.model.encode(turns_to_compare, convert_to_tensor=True)
        
        # Calculate cosine similarity
        similarities = util.cos_sim(new_embedding, history_embeddings)[0].tolist()
        
        max_similarity = 0.0
        matched_turn = None
        
        for sim, turn in zip(similarities, turns_to_compare):
            if sim > max_similarity:
                max_similarity = sim
                matched_turn = turn
        
        loop_detected = max_similarity > 0.92
        
        # Persist the new message into history
        self._add_history(session_id, new_message)
        
        return loop_detected, max_similarity, matched_turn
