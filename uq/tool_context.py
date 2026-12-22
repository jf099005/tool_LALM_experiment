"""Prompt contexts for the tool-use UQ benchmark (`qwen3_uq_benchmark.py --context`).

What the model is shown on the *tool side* of an (original, tool-applied) pair:

  tool_only     only the tool-applied audio, in the plain MCQ prompt (the original experiment;
                byte-identical to `qwen3_with_tool_chain_evaluation.build_standard_prompt`).
  before_after  the original audio and the tool-applied audio, linked by one line of text:
                "Original audio: <a>\nAfter applying the tool `pitch_shift` (<what it does>) with
                parameters {...} to the original audio, the audio is: <a>".
  agent         the same two audios inside this project's tool-calling agent transcript: the
                stage-1/3 system turn (empty Qwen3-Omni persona + `# Tools` catalogue), a user
                turn with the MCQ and `Input audio: <audio_0><a>`, the assistant's `<tool_call>`
                and the tool turn `Output of step 1: <audio_1><a>`, rendered with the project's
                own helpers (`official_system_prompt`, `interface.protocol`), so the model sees
                what it would see had it called the tool itself; then one more user turn,
                "Now answer the question with ...", since otherwise the model calls another tool.
                (P(True) follows the tool turn directly with its own question.)

The original side is always `tool_only` with the original audio, so it is shared by all three.

Every context keeps the question block and answer request of `build_standard_prompt` ("Choose
from the following options ... Please answer with the best choice letter and the full choice
text."), so accuracy, the discrete semantic entropy and P(True) stay comparable across
contexts; only the audio context differs. P(True) is asked in the same context too (for
tool_only it is the unchanged `build_self_verification_prompt`).

Prompts are built with `audio_token` (vLLM: QWEN3_OMNI_AUDIO_TOKEN) as the audio placeholder,
in the order of the returned audio paths; the llama.cpp backend swaps in its media marker.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

CONTEXTS = ("tool_only", "before_after", "agent")

ANSWER_REQUEST = "Please answer with the best choice letter and the full choice text.\n"
VERIFY_REQUEST = ("Considering the audio, is the proposed answer correct? "
                  "Respond with exactly one word: True or False.\n")

# Adapted from stage-3's mcq_protocol.TASK_INSTRUCTION, with this benchmark's answer format
# instead of <answer>X</answer>, and one tool call (the one the dataset applied).
AGENT_TASK_INSTRUCTION = (
    "Answer the multiple-choice question about the input audio. You may call one of the audio "
    "tools first if processing the audio (e.g. isolating a source, removing noise, zooming into "
    "a segment, changing speed/pitch) would help you hear the relevant details; the tool output "
    "is shown to you before your next turn. Then answer with the best choice letter and the "
    "full choice text."
)

AGENT_ANSWER_NOW = "Now answer the question with the best choice letter and the full choice text.\n"

VerifyFn = Callable[[str], str]


def _chatml(role: str, content: str) -> str:
    return f"<|im_start|>{role}\n{content}<|im_end|>\n"


def _choices(choices: Sequence[str]) -> str:
    return "\n".join(choices) if choices else ""


def _question_block(question: str, choices: Sequence[str]) -> str:
    return f"Question: {question}\nChoose from the following options:\n{_choices(choices)}\n{ANSWER_REQUEST}"


def _verify_block(question: str, choices: Sequence[str], candidate: str) -> str:
    return (f"Question: {question}\nChoices:\n{_choices(choices)}\n"
            f"Proposed answer: {candidate}\n{VERIFY_REQUEST}")


def tool_summary(tool: str) -> str:
    """First sentence of the tool's own description (tools/), e.g. 'Shift the pitch of ...'."""
    from tools import TOOL_NAME_TO_CLASS

    desc = TOOL_NAME_TO_CLASS[tool].description().strip()
    return re.split(r"(?<=\.)\s", desc, maxsplit=1)[0]


def describe_step(step: dict) -> str:
    params = step.get("parameters") or {}
    text = f"the tool `{step['tool']}` ({tool_summary(step['tool'])})"
    if params:
        text += f" with parameters {json.dumps(params, ensure_ascii=False)}"
    return text


# ---------------------------------------------------------------------------
# Contexts
# ---------------------------------------------------------------------------

def tool_only(item: dict, audio_path: str, system_prompt: str, audio_token: str) -> Tuple[str, List[str], None]:
    """Plain MCQ prompt with one audio; P(True) via the default builder (verify=None)."""
    q, c = item.get("question", ""), item.get("choice", [])
    prompt = (_chatml("system", system_prompt)
              + "<|im_start|>user\nFocus on the audio clip and answer the question."
              + f"{audio_token}\n{_question_block(q, c)}<|im_end|>\n<|im_start|>assistant\n")
    return prompt, [audio_path], None


def before_after(item: dict, original: str, tool_applied: str, chain: List[dict], system_prompt: str,
                 audio_token: str) -> Tuple[str, List[str], VerifyFn]:
    q, c = item.get("question", ""), item.get("choice", [])
    steps = ", then ".join(describe_step(s) for s in chain)
    context = (f"Original audio: {audio_token}\n"
               f"After applying {steps} to the original audio, the audio is: {audio_token}\n")
    prompt = (_chatml("system", system_prompt)
              + _chatml("user", context + "Focus on the audio clips and answer the question.\n"
                        + _question_block(q, c))
              + "<|im_start|>assistant\n")

    def verify(candidate: str) -> str:
        return (_chatml("system", system_prompt)
                + _chatml("user", context + _verify_block(q, c, candidate))
                + "<|im_start|>assistant\n")

    return prompt, [original, tool_applied], verify


_AGENT_SYSTEM: Dict[Tuple[str, ...], str] = {}


def agent_system_prompt(tool_names: Sequence[str]) -> str:
    """Stage-1's system turn (official_system_prompt.compose_system_prompt, empty Qwen3-Omni
    persona) with a `# Tools` catalogue of `tool_names` -- every tool the dataset uses, fixed
    for the whole run so the prompt prefix is shared (and cached) across items."""
    key = tuple(tool_names)
    if key not in _AGENT_SYSTEM:
        from official_system_prompt import compose_system_prompt
        from tool_call_formats import get_tool_call_format
        from tools import TOOL_NAME_TO_CLASS, tool_function_schemas

        block = get_tool_call_format("qwen").render_tools_preamble(
            tool_function_schemas([TOOL_NAME_TO_CLASS[n] for n in key]))
        _AGENT_SYSTEM[key] = compose_system_prompt(tools_block=block, model_type="qwen3_omni")
    return _AGENT_SYSTEM[key]


def agent(item: dict, original: str, tool_applied: str, chain: List[dict], tool_names: Sequence[str],
          audio_token: str) -> Tuple[str, List[str], VerifyFn]:
    from interface import protocol

    if len(chain) != 1:  # only the final output of a chain is stored, not the intermediate ones
        raise ValueError(f"{item['id']}: agent context needs a one-step tool chain, got {len(chain)}")
    step = chain[0]
    q, c = item.get("question", ""), item.get("choice", [])
    tag = lambda audio_id: protocol.audio_tag(audio_id).replace(protocol.AUDIO_TOKEN, audio_token)
    # Stage-1 puts the input id last in the arguments (gen_1st_stage_data/build_dataset.py).
    call = protocol.render_tool_call(step["tool"], {**(step.get("parameters") or {}), "audio_id": "audio_0"})
    result = protocol.render_tool_result_message(1, step["tool"], [tag("audio_1")])
    prefix = (_chatml("system", agent_system_prompt(tool_names))
              + _chatml("user", f"{AGENT_TASK_INSTRUCTION}\n\nInput audio: {tag('audio_0')}\n\n"
                        + _question_block(q, c))
              + _chatml("assistant", call)
              # Qwen3's chat template: a tool turn is a user turn wrapped in <tool_response>.
              + _chatml("user", f"<tool_response>\n{result}\n</tool_response>"))
    # Without this turn the base model keeps calling tools (16/16 in a 2026-12-10 pilot) instead
    # of answering; the transcript above stays unchanged.
    prompt = prefix + _chatml("user", AGENT_ANSWER_NOW) + "<|im_start|>assistant\n"

    def verify(candidate: str) -> str:
        return prefix + _chatml("user", f"Proposed answer: {candidate}\n{VERIFY_REQUEST}") + "<|im_start|>assistant\n"

    return prompt, [original, tool_applied], verify


def build(context: str, side: str, item: dict, audio_path: str, original_path: Optional[str],
          chain: Optional[List[dict]], *, system_prompt: str, tool_names: Sequence[str],
          audio_token: str) -> Tuple[str, List[str], Optional[VerifyFn]]:
    """(prompt, audio paths in prompt order, verify) for one item on one side.
    verify(candidate) -> the P(True) prompt; None = the default single-audio P(True) prompt."""
    if side == "original" or context == "tool_only":
        return tool_only(item, audio_path, system_prompt, audio_token)
    if not chain:
        raise ValueError(f"{item['id']}: no tool chain in manifest.json (needed for --context {context})")
    if context == "before_after":
        return before_after(item, original_path, audio_path, chain, system_prompt, audio_token)
    if context == "agent":
        return agent(item, original_path, audio_path, chain, tool_names, audio_token)
    raise ValueError(context)
