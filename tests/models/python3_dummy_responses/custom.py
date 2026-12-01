from typing import Any
from typing import AsyncIterator


async def load_model(*args, **kwargs) -> Any:
    return b"no binary model"


async def responses(response_create_params: dict, model, **kwargs) -> dict | AsyncIterator[dict]:
    text = f"my.responses with input: {response_create_params.get('input')}"
    response = {
        "id": "resp_1",
        "object": "response",
        "status": "completed",
        "model": response_create_params.get("model"),
        "output": [
            {
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": text, "annotations": []}],
            }
        ],
    }
    if not response_create_params.get("stream"):
        return response

    async def _stream() -> AsyncIterator[dict]:
        yield {"type": "response.created", "response": {**response, "output": []}}
        yield {"type": "response.output_text.delta", "delta": text}
        yield {"type": "response.completed", "response": response}

    return _stream()
