"""Prompt definitions used by the unified transfer experiments."""

from __future__ import annotations

ABC = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

DEEPEYES_SYSTEM_PROMPT = """You are a helpful assistant.

# Tools
You may call one or more functions to assist with the user query.
You are provided with function signatures within <tools></tools> XML tags:
<tools>
{"type":"function","function":{"name":"image_zoom_in_tool","description":"Zoom in on a specific region of an image by cropping it based on a bounding box (bbox) and an optional object label.","parameters":{"type":"object","properties":{"bbox_2d":{"type":"array","items":{"type":"number"},"minItems":4,"maxItems":4,"description":"The bounding box of the region to zoom in, as [x1, y1, x2, y2], where (x1, y1) is the top-left corner and (x2, y2) is the bottom-right corner."},"label":{"type":"string","description":"The name or label of the object in the specified bounding box (optional)."}},"required":["bbox"]}}}
</tools>

# How to call a tool
Return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{"name": <function-name>, "arguments": <args-json-object>}
</tool_call>

**Example**:  
<tool_call>  
{"name": "image_zoom_in_tool", "arguments": {"bbox_2d": [10, 20, 100, 200], "label": "the apple on the desk"}}  
</tool_call>"""

DEEPEYES_USER_PROMPT = "\nThink first, call **image_zoom_in_tool** if needed, then answer. Format strictly as:  <think>...</think>  <tool_call>...</tool_call> (if tools needed)  <answer>...</answer> "
NOZOOM_USER_PROMPT = "\nThink first, then answer. Do not call tools. Format strictly as:  <think>...</think>  <answer>...</answer> "
ZOOM_ANSWER_NO_THINK_USER_PROMPT = "\nCall **image_zoom_in_tool** if close visual inspection is needed; otherwise answer directly. Do not write any thinking, rationale, analysis, or <think> tags. Output exactly one of these formats:  <tool_call>...</tool_call>  or  <answer>...</answer> . If answering, put only the selected option letter and answer text inside <answer>...</answer>. "


def format_options(options: list[str], style: str = "dot") -> str:
    lines = []
    for idx, option in enumerate(options):
        prefix = f"{ABC[idx]}." if style == "dot" else f"({ABC[idx]})"
        lines.append(f"{prefix} {option}")
    return "\n".join(lines)


def build_direct_prompt(question: str, options: list[str]) -> str:
    if not options:
        return f"{question}\nAnswer the question directly."
    return f"{question}\n{format_options(options, 'paren')}\nAnswer with the option's letter from the given choices directly."


def build_deepeyes_prompt(question: str, options: list[str]) -> str:
    if not options:
        return f"Question: {question}\n" + DEEPEYES_USER_PROMPT
    return f"Question: {question}\nOptions: \n{format_options(options, 'dot')}\n" + DEEPEYES_USER_PROMPT


def build_nozoom_prompt(question: str, options: list[str]) -> str:
    if not options:
        return f"Question: {question}\n" + NOZOOM_USER_PROMPT
    return f"Question: {question}\nOptions: \n{format_options(options, 'dot')}\n" + NOZOOM_USER_PROMPT


def build_zoom_answer_no_think_prompt(question: str, options: list[str]) -> str:
    if not options:
        return f"Question: {question}\n" + ZOOM_ANSWER_NO_THINK_USER_PROMPT
    return f"Question: {question}\nOptions: \n{format_options(options, 'dot')}\n" + ZOOM_ANSWER_NO_THINK_USER_PROMPT


def build_messages(image: object, prompt: str, with_tool_system: bool) -> list[dict]:
    messages: list[dict] = []
    if with_tool_system:
        messages.append({"role": "system", "content": [{"type": "text", "text": DEEPEYES_SYSTEM_PROMPT}]})
    messages.append({"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": prompt}]})
    return messages


def add_tool_response(messages: list[dict], response: str, crop: object, followup_prompt: str | None = None) -> None:
    messages.extend(
        [
            {"role": "assistant", "content": [{"type": "text", "text": response}]},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "<tool_response>"},
                    {"type": "image", "image": crop},
                    {"type": "text", "text": followup_prompt or DEEPEYES_USER_PROMPT},
                    {"type": "text", "text": "</tool_response>"},
                ],
            },
        ]
    )
