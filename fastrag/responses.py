"""OpenAI Responses API support: prompt extraction, prompt guards and the blocked answer."""

import json
import time
import uuid
from typing import Any

import pandas as pd


def responses_prompt_text(response_create_params: dict[str, Any]) -> str | None:
    """Return the text of a Responses request that prompt guards and prediction data see.

    That is the last user message followed by every tool output in the request, so content
    an agent read with a tool is checked before it reaches the LLM.
    """
    items = response_create_params.get("input")
    if isinstance(items, str):
        return items
    user_text = None
    tool_outputs = []
    for item in items or []:
        if not isinstance(item, dict):
            continue
        if str(item.get("type", "")).endswith("_output"):
            output = item.get("output")
            tool_outputs.append(
                output if isinstance(output, str) else json.dumps(output, ensure_ascii=False)
            )
        elif item.get("role") == "user":
            user_text = _content_text(item.get("content"))
    parts = ([user_text] if user_text else []) + tool_outputs
    return "\n".join(parts) if parts else None


def _content_text(content: Any) -> str | None:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return None
    texts = [part["text"] for part in content if isinstance(part, dict) and "text" in part]
    return "\n".join(str(text) for text in texts)


async def run_prompt_guards(
    mod_pipeline: Any, prompt: str, association_id: str | None
) -> str | None:
    """Run the moderation pipeline's prompt guards; return the block message if blocked.

    datarobot-moderations has no Responses API entry point, so this drives its prompt
    stage directly. Response-stage guards are not run.
    """
    pipeline = mod_pipeline._pipeline
    pipeline.get_new_metrics_payload()
    column = pipeline.get_input_column("prompt")
    data = pd.DataFrame({column: [prompt]})
    association_id_column = pipeline.get_association_id_column_name()
    if association_id_column and association_id:
        data[association_id_column] = [association_id]
    prescore_df, _, _ = await mod_pipeline._async_run_prescore_guards(data)
    pipeline.report_custom_metrics(prescore_df)
    if prescore_df.loc[0, f"blocked_{column}"]:
        return str(prescore_df.loc[0, f"blocked_message_{column}"])
    return None


def blocked_response(response_create_params: dict[str, Any], message: str) -> Any:
    """Return a completed Responses answer whose text is the guard's block message.

    A response object for a non-streaming request, the stream's events for a streaming one.
    """
    item = {
        "id": f"msg_{uuid.uuid4().hex}",
        "type": "message",
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": message, "annotations": []}],
    }
    response = {
        "id": f"resp_{uuid.uuid4().hex}",
        "object": "response",
        "created_at": int(time.time()),
        "status": "completed",
        "model": response_create_params.get("model"),
        "output": [item],
        "usage": {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0},
    }
    if not response_create_params.get("stream"):
        return response
    return [
        {
            "type": "response.created",
            "response": {**response, "status": "in_progress", "output": []},
        },
        {"type": "response.output_item.done", "output_index": 0, "item": item},
        {"type": "response.completed", "response": response},
    ]
