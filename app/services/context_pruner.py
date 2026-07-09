import logging
from typing import List, Dict, Any, Union
from app.schemas.proxy import ChatMessage

logger = logging.getLogger("agentloop_breaker")

class ContextPruner:
    @staticmethod
    def prune_messages(messages: List[Union[ChatMessage, Dict[str, Any]]]) -> List[Dict[str, Any]]:
        """
        Strips the middle 70% of messages and appends a system intervention warning.
        Maintains system messages at the beginning if present.
        """
        # Convert all to dict for uniform handling
        raw_messages = []
        for msg in messages:
            if isinstance(msg, ChatMessage):
                raw_messages.append(msg.model_dump())
            else:
                raw_messages.append(dict(msg))

        n = len(raw_messages)
        if n < 4:
            # Not enough messages to prune 70% safely without losing crucial prompt context,
            # but we still append the intervention warning if called.
            pruned_list = list(raw_messages)
        else:
            # Separate system messages to ensure they are preserved
            system_messages = [msg for msg in raw_messages if msg.get("role") == "system"]
            non_system_messages = [msg for msg in raw_messages if msg.get("role") != "system"]
            
            num_non_sys = len(non_system_messages)
            if num_non_sys >= 3:
                # Calculate middle 70% of non-system messages
                r = int(num_non_sys * 0.70)
                if r > 0:
                    start_remove = (num_non_sys - r) // 2
                    end_remove = start_remove + r
                    
                    logger.info(f"Pruning {r} messages from index {start_remove} to {end_remove} (out of {num_non_sys} non-system messages)")
                    
                    kept_start = non_system_messages[:start_remove]
                    kept_end = non_system_messages[end_remove:]
                    non_system_messages = kept_start + kept_end
            
            # Combine back
            pruned_list = system_messages + non_system_messages

        # Append system intervention warning
        warning_msg = {
            "role": "system",
            "content": (
                "⚠️ SYSTEM INTERVENTION: A potential multi-agent execution loop was detected. "
                "To prevent infinite recursion and contain API token costs, the proxy has automatically "
                "pruned the middle 70% of repetitive conversational history. Please adjust the loop logic."
            )
        }
        pruned_list.append(warning_msg)
        
        logger.info(f"Context pruned. Message count reduced from {n} to {len(pruned_list)}.")
        return pruned_list
