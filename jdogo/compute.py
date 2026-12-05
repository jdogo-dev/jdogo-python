"""The parts behind ``jdogo.ask()``, for building your own question-answering flow: prompts that
ask a model for an expression, the evaluator that runs it over your rows, and the independent check.

Stability: beta. Names and signatures may change in a minor release; each change is in the
release notes. Most applications only need ``jdogo.ask()``.
"""
from ._compute import (
    COMPUTE_INSTRUCTION,
    COMPUTE_ROUTING_INSTRUCTION,
    format_compute_prompt,
    format_routing_prompt,
    parse_compute_answer,
    run_compute,
    verify_result,
    generate_schema_card as schema_card,
    is_need_rows,
    is_group_by_query,
)
from ._ai import format_query_prompt, parse_grounded_answer, is_count_question, ground

__all__ = [
    "COMPUTE_INSTRUCTION",
    "COMPUTE_ROUTING_INSTRUCTION",
    "format_compute_prompt",
    "format_routing_prompt",
    "parse_compute_answer",
    "run_compute",
    "verify_result",
    "schema_card",
    "is_need_rows",
    "is_group_by_query",
    "format_query_prompt",
    "parse_grounded_answer",
    "is_count_question",
    "ground",
]
