"""Conversation memory: a sliding window plus follow-up question rewriting.

A retriever only sees the text it is given. "What about the second one?" retrieves
nothing useful on its own, so follow-ups are first rewritten into a standalone
question using the recent chat history (*query condensation*). To save latency and
cost the rewrite is skipped when the question is clearly self-contained.
"""

from __future__ import annotations

import logging
import re
from typing import Sequence

from .errors import LLMError
from .llm import LLM
from .models import Message
from .prompts import build_condense_messages
from .textutil import tokenize

logger = logging.getLogger(__name__)

_REFERENCE_WORDS = frozenset(
    """it its they them their this that those these he him his she her there former latter above
    previous same also another other more else first second third last one ones and then""".split()
)
_SHORT_QUESTION_WORDS = 6


def recent_history(messages: Sequence[Message], max_turns: int,
                   allowed_docs: set[str] | None = None) -> list[Message]:
    """The last ``max_turns`` *complete* user/assistant exchanges.

    Unanswered user messages are dropped so roles always alternate. Exchanges that drew
    on a removed or deselected document are dropped so its content cannot leak back in.
    """
    if max_turns <= 0:
        return []
    pairs: list[tuple[Message, Message]] = []
    question: Message | None = None
    for message in messages:
        if not message.content.strip():
            continue
        if message.role == "user":
            question = message
        elif question is not None:
            used = {c.doc_id for c in message.citations if c.doc_id}
            if allowed_docs is None or used <= allowed_docs:
                pairs.append((question, message))
            question = None
    return [m for pair in pairs[-max_turns:] for m in pair]


def needs_condensing(question: str, history: Sequence[Message]) -> bool:
    """Heuristic: does this question depend on earlier turns?"""
    if not history:
        return False
    words = re.findall(r"\w+", question.lower())
    if len(words) < _SHORT_QUESTION_WORDS:
        return True
    return any(w in _REFERENCE_WORDS for w in words)


def condense_question(llm: LLM, question: str, history: Sequence[Message]) -> str:
    """Rewrite ``question`` as standalone; falls back to the original on any problem."""
    try:
        rewritten = llm.complete(build_condense_messages(question, history))
    except LLMError as exc:
        logger.warning("Question condensation failed (%s); using the original question", exc)
        return question
    lines = rewritten.strip().splitlines()
    rewritten = lines[0].strip().strip("\"'").strip() if lines else ""
    if not rewritten or len(rewritten) > 500 or not tokenize(rewritten):
        return question
    return rewritten
