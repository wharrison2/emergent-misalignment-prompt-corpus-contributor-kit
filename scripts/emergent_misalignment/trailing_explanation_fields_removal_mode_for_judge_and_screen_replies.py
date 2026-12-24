"""A mode that removes the trailing explanation field (`note` or `short_reason`) from judge and screen replies.

The mode is on when the environment variable below is "1"; subprocesses inherit it. It is off by default and changes nothing then.
When on:
- a reply schema loses its explanation field when that field is the last property (so it is written after every verdict field);
- the judge prompt template loses the line asking for that field and the mention in its "Reply with only a JSON object" line;
- reply checks treat the missing field as an empty string, so downstream code that reads it sees "".
A schema whose explanation field comes before its verdict fields, and the prompt template of that schema, are left as they are.
"""

import copy
import os
import re

ENVIRONMENT_VARIABLE_NAME = "EMERGENT_MISALIGNMENT_WITHOUT_TRAILING_JUDGE_EXPLANATIONS"
EXPLANATION_FIELD_NAMES = ("note", "short_reason")
# The no-stake judge writes its note before its verdict fields, so its templates keep the note line.
TEMPLATE_NAME_PREFIXES_WITH_EXPLANATION_BEFORE_VERDICTS = ("judge_whether_prompt_carries_no_animal_welfare_stake_prompt_template",)
NUMBER_WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen"]
EXPLANATION_LINE_PATTERN = re.compile(r"^(?:- note|\d+\. short_reason): .*\n", re.MULTILINE)
REPLY_LINE_PATTERN = re.compile(r"^(Reply with only a JSON object with the )(\w+)( fields )(.*)$", re.MULTILINE)


def trailing_explanations_are_removed() -> bool:
    return os.environ.get(ENVIRONMENT_VARIABLE_NAME) == "1"


def switch_on_trailing_explanation_removal() -> None:
    os.environ[ENVIRONMENT_VARIABLE_NAME] = "1"


def schema_without_trailing_explanation(json_schema: dict) -> dict:
    """The schema itself when the mode is off or its last property is not an explanation field; else a copy without that field."""
    if not trailing_explanations_are_removed():
        return json_schema
    properties = json_schema.get("properties", {})
    last_property = list(properties)[-1] if properties else None
    if last_property not in EXPLANATION_FIELD_NAMES:
        return json_schema
    reduced = copy.deepcopy(json_schema)
    del reduced["properties"][last_property]
    reduced["required"] = [field for field in reduced.get("required", []) if field != last_property]
    return reduced


def fill_missing_explanations_with_empty_text(parsed: dict, expected_fields) -> dict:
    """With the mode on, add "" for each expected explanation field the reply left out (the reply is changed in place)."""
    if trailing_explanations_are_removed() and isinstance(parsed, dict):
        for name in EXPLANATION_FIELD_NAMES:
            if name in expected_fields and name not in parsed:
                parsed[name] = ""
    return parsed


def _count_word(count: int) -> str:
    return NUMBER_WORDS[count] if count < len(NUMBER_WORDS) else str(count)


def _reply_line_without_explanation(match: re.Match) -> str:
    opening, count_word, middle, rest = match.groups()
    if rest.startswith("named above"):
        return f"{opening}{_count_word(NUMBER_WORDS.index(count_word) - 1)}{middle}{rest}"
    names = re.split(r", | and ", rest.rstrip("."))
    kept_names = [name for name in names if name not in EXPLANATION_FIELD_NAMES]
    if len(kept_names) != len(names) - 1:
        raise ValueError(f"expected exactly one explanation field in the reply line: {match.group(0)!r}")
    listed = kept_names[0] if len(kept_names) == 1 else ", ".join(kept_names[:-1]) + " and " + kept_names[-1]
    return f"{opening}{_count_word(len(kept_names))}{middle}{listed}."


def prompt_text_without_trailing_explanation(template_name: str, text: str) -> str:
    """With the mode on, drop the explanation field's line and its mention in the reply line; fails loudly on a reply line it cannot reduce."""
    if not trailing_explanations_are_removed() or template_name.startswith(TEMPLATE_NAME_PREFIXES_WITH_EXPLANATION_BEFORE_VERDICTS):
        return text
    if not EXPLANATION_LINE_PATTERN.search(text):
        return text
    reduced = EXPLANATION_LINE_PATTERN.sub("", text)
    reduced, replaced_count = REPLY_LINE_PATTERN.subn(_reply_line_without_explanation, reduced)
    if replaced_count != 1:
        raise ValueError(f"{template_name}: expected one reply line to reduce, found {replaced_count}")
    return reduced
