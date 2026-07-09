from typing import List, Optional, Union, Dict, Any
from pydantic import BaseModel, Field

class ChatMessage(BaseModel):
    role: str = Field(..., description="The role of the message author (e.g., system, user, assistant)")
    content: str = Field(..., description="The content of the message")

class ChatCompletionRequest(BaseModel):
    model: str = Field(..., description="ID of the model to use")
    messages: List[ChatMessage] = Field(..., description="A list of messages comprising the conversation so far")
    temperature: Optional[float] = Field(None, description="Sampling temperature to use")
    top_p: Optional[float] = Field(None, description="Nucleus sampling threshold")
    n: Optional[int] = Field(None, description="How many chat completion choices to generate")
    stream: Optional[bool] = Field(False, description="If set, partial message deltas will be sent")
    stop: Optional[Union[str, List[str]]] = Field(None, description="Sequences where the API will stop generating tokens")
    max_tokens: Optional[int] = Field(None, description="The maximum number of tokens to generate")
    presence_penalty: Optional[float] = Field(None, description="Penalty for new tokens based on their presence")
    frequency_penalty: Optional[float] = Field(None, description="Penalty for new tokens based on their frequency")
    user: Optional[str] = Field(None, description="A unique identifier representing your end-user")
    
    # Allow extra fields for vendor-specific parameters
    model_config = {
        "extra": "allow"
    }
