import sys
import json
from unittest import TestCase, main
from unittest.mock import patch, AsyncMock
from fastapi.testclient import TestClient

from app.main import app

class TestAgentLoopBreaker(TestCase):
    def setUp(self):
        # Reset the loop detector store before each test
        if hasattr(app.state.loop_detector, "_memory_store"):
            app.state.loop_detector._memory_store = {}

    def test_health(self):
        """
        Test the health check diagnostics endpoint.
        """
        client = TestClient(app)
        response = client.get("/health")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["status"], "healthy")
        self.assertIn("redis_connection", data)
        self.assertEqual(data["embedding_model"], "all-MiniLM-L6-v2")

    def test_proxy_no_loop(self):
        """
        Test a standard proxy request with no loop triggers.
        """
        client = TestClient(app)
        
        async def mock_stream(payload, api_key=None):
            yield "data: " + json.dumps({
                "choices": [{"delta": {"content": "The capital of France is Paris."}}]
            }) + "\n\n"
            yield "data: [DONE]\n\n"

        with patch("app.services.llm_client.LLMClient.stream_chat_completion", side_effect=mock_stream):
            headers = {"X-Agent-Session-ID": "session-unique-1"}
            payload = {
                "model": "gpt-4",
                "messages": [
                    {"role": "user", "content": "What is the capital of France?"}
                ],
                "stream": True
            }
            
            response = client.post("/v1/chat/completions", json=payload, headers=headers)
            self.assertEqual(response.status_code, 200)
            self.assertIn("The capital of France is Paris.", response.text)
            self.assertEqual(response.headers.get("X-Loop-Detected"), "false")
            self.assertEqual(float(response.headers.get("X-Loop-Similarity")), 0.0)

    def test_proxy_loop_detected(self):
        """
        Test that sending semantically similar messages flags a loop and prunes context.
        """
        client = TestClient(app)
        
        async def mock_stream(payload, api_key=None):
            # Verify the context was pruned and warning message is present
            messages = payload["messages"]
            system_warning_appended = any(
                "SYSTEM INTERVENTION" in msg.get("content", "") 
                for msg in messages
            )
            self.assertTrue(system_warning_appended)
            
            yield "data: " + json.dumps({
                "choices": [{"delta": {"content": "Warning: Loop mitigated."}}]
            }) + "\n\n"
            yield "data: [DONE]\n\n"

        with patch("app.services.llm_client.LLMClient.stream_chat_completion", side_effect=mock_stream):
            headers = {"X-Agent-Session-ID": "session-unique-2"}
            
            # 1st call: Initial request
            payload = {
                "model": "gpt-4",
                "messages": [
                    {"role": "user", "content": "Tell me a joke about robots."}
                ],
                "stream": True
            }
            res1 = client.post("/v1/chat/completions", json=payload, headers=headers)
            self.assertEqual(res1.status_code, 200)
            self.assertEqual(res1.headers.get("X-Loop-Detected"), "false")

            # 2nd call: Different message
            payload = {
                "model": "gpt-4",
                "messages": [
                    {"role": "user", "content": "Tell me a joke about robots."},
                    {"role": "assistant", "content": "Why did the robot cross the road? Because it was programmed to do so."},
                    {"role": "user", "content": "What is the weather today?"}
                ],
                "stream": True
            }
            res2 = client.post("/v1/chat/completions", json=payload, headers=headers)
            self.assertEqual(res2.status_code, 200)
            self.assertEqual(res2.headers.get("X-Loop-Detected"), "false")

            # 3rd call: Semantically similar message to the last turn ("What is the weather today?" -> "How is the weather today?")
            payload = {
                "model": "gpt-4",
                "messages": [
                    {"role": "user", "content": "Tell me a joke about robots."},
                    {"role": "assistant", "content": "Why did the robot cross the road? Because it was programmed to do so."},
                    {"role": "user", "content": "What is the weather today?"},
                    {"role": "assistant", "content": "It is sunny today."},
                    {"role": "user", "content": "How is the weather today?"}  # Semantic similarity > 0.92
                ],
                "stream": True
            }
            res3 = client.post("/v1/chat/completions", json=payload, headers=headers)
            self.assertEqual(res3.status_code, 200)
            self.assertEqual(res3.headers.get("X-Loop-Detected"), "true")
            self.assertGreater(float(res3.headers.get("X-Loop-Similarity")), 0.92)
            self.assertIn("Warning: Loop mitigated.", res3.text)

if __name__ == "__main__":
    main()
