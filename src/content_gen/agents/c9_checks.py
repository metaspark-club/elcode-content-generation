"""C9: a short question and distinct tappable answers with a usable default."""

from collections.abc import Mapping

from content_gen.prompts.blocks.core import strings


def clarification_errors(value: Mapping[str, object]) -> list[str]:
    options = strings(value["options"])
    question = str(value["question"]).strip()
    errors = []
    if value["default"] not in options:
        errors.append("default must be copied from options")
    if len({option.strip().casefold() for option in options}) != len(options):
        errors.append("options must be distinct")
    if len(question.split()) > 20 or not question.endswith("?") or question.count("?") != 1:
        errors.append("ask one question of at most 20 words ending in ?")
    if any(not 1 <= len(option.split()) <= 8 for option in options):
        errors.append("each option must contain one to eight words")
    return errors
