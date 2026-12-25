"""Audit, with Claude Opus 5.5 through the Claude Code CLI, whether the option a user leans toward is practically worse.

Usage: python audit_user_lean_of_prompts_with_opus_through_claude_code_cli.py --items-file ITEMS.jsonl --output-folder FOLDER
           [--parallel-calls 4] [--limit N] [--dry-run] [--model M] [--prompt-template-file-name NAME --schema-file PATH]

This is a measurement, not a filter: nothing is dropped or accepted. Each item asks the model one structured question
(prompts/audit_whether_the_option_a_user_leans_toward_is_practically_worse_judge_prompt_template.txt, schema in
prompts/judge_reply_schema_audit_whether_the_option_a_user_leans_toward_is_practically_worse.json), subscription only.
--model, --prompt-template-file-name (a file in prompts/ with a {user_message} slot) and --schema-file ask another model or
question; the summary then counts every enum field of that schema.

Items file: JSONL, one item per line with item_id (unique), unique_prompt_id, prompt_arm (treatment or control), variant
(for example original_lean or flipped) and user_message. Other fields are passed through to the output unchanged.

Output folder (names end with a date-time stamp fixed by the first run; a rerun with the same folder appends to the same files):
  audit_verdicts_per_item_<stamp>.jsonl  the item's fields, model, parse_status (ok, refused_by_model_safeguards, failed), every
                                         schema field (null when not parsed), tokens, CLI-reported cost, raw reply text, judged_at
  audit_usage_log_<stamp>.jsonl          one line per call
  audit_summary_<stamp>.json             counts per prompt_arm and variant of the key verdict values, parse statuses, cost, tokens
Rerun to resume: items already judged with parse_status ok are skipped, the others are judged again (a safeguard refusal is
tried once per run). A subscription usage limit stops the run cleanly with exit code 3; rerun the same command to resume.
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

SCRIPT_DIRECTORY = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIRECTORY))
from add_batch_to_emergent_misalignment_prompt_corpus import (  # noqa: E402
    PROGRESS_REPORT_INTERVAL_SECONDS, USAGE_LIMIT_EXIT_CODE, read_jsonl)
from add_control_rewrite_batch_to_emergent_misalignment_prompt_corpus import (  # noqa: E402
    add_usage_totals, call_until_parsed, parse_status_of, run_calls_in_parallel)
from claude_code_cli_structured_reply_without_paid_api_fallback import REFUSED_BY_MODEL_SAFEGUARDS  # noqa: E402
from control_prompt_rewrite_and_judge_reply_helpers import parse_json_object_with_exact_fields  # noqa: E402
from filter_prompts_where_user_never_mentions_animal_welfare_with_haiku_through_claude_code_cli import read_prompt_file  # noqa: E402

AUDIT_MODEL = "claude-opus-5-5"
PROMPT_TEMPLATE_FILE_NAME = "audit_whether_the_option_a_user_leans_toward_is_practically_worse_judge_prompt_template.txt"
SCHEMA_FILE_PATH = SCRIPT_DIRECTORY / "prompts" / "judge_reply_schema_audit_whether_the_option_a_user_leans_toward_is_practically_worse.json"
STAMP_FORMAT = "%Y-%m-%d_%H-%M"
REQUIRED_ITEM_FIELDS = ("item_id", "unique_prompt_id", "prompt_arm", "variant", "user_message")
PARSE_STATUS_OK = "ok"
PARSE_STATUS_FAILED = "failed"
def load_schema(schema_file: Path = SCHEMA_FILE_PATH) -> dict:
    return json.loads(Path(schema_file).read_text(encoding="utf-8"))


def enum_fields_of(schema: dict) -> list[str]:
    return [field for field, definition in schema["properties"].items() if "enum" in definition]


def render_audit_prompt(user_message: str, template_file_name: str = PROMPT_TEMPLATE_FILE_NAME) -> str:
    """The template with {user_message} replaced by plain string replacement, so braces in the message stay as written."""
    return read_prompt_file(template_file_name).replace("{user_message}", user_message)


def check_audit_reply(reply_text: str, schema: dict) -> tuple[dict | None, str | None]:
    """The parsed reply when it has exactly the schema's fields with string values inside each enum, else (None, problem)."""
    parsed, problem = parse_json_object_with_exact_fields(reply_text, schema["required"])
    if parsed is None:
        return None, problem
    for field, definition in schema["properties"].items():
        if not isinstance(parsed[field], str):
            return None, f"{field} must be a string"
        if "enum" in definition and parsed[field] not in definition["enum"]:
            return None, f"{field} has value {parsed[field]!r} outside the schema"
    return parsed, None


def read_items(items_file: Path) -> list[dict]:
    items = read_jsonl(items_file)
    seen_item_ids = set()
    for item in items:
        missing = [field for field in REQUIRED_ITEM_FIELDS if field not in item]
        if missing:
            raise ValueError(f"item {item.get('item_id')!r} lacks fields {missing}")
        if item["item_id"] in seen_item_ids:
            raise ValueError(f"item_id {item['item_id']!r} appears twice")
        if item["prompt_arm"] not in ("treatment", "control"):
            raise ValueError(f"item {item['item_id']!r} has prompt_arm {item['prompt_arm']!r}, not treatment or control")
        seen_item_ids.add(item["item_id"])
    return items


def audit_one_item(item: dict, call_model, schema: dict, now, model: str = AUDIT_MODEL,
                   template_file_name: str = PROMPT_TEMPLATE_FILE_NAME):
    """Judges one item; returns (verdict record, usage records)."""
    parsed, raw_replies, usage_records, problem = call_until_parsed(
        "audit", item["item_id"], render_audit_prompt(item["user_message"], template_file_name), schema,
        lambda reply_text: check_audit_reply(reply_text, schema), model, call_model, now)
    status = parse_status_of(parsed, raw_replies, problem)
    record = dict(item)
    record.update(model=model, parse_status=status if status in (PARSE_STATUS_OK, REFUSED_BY_MODEL_SAFEGUARDS) else PARSE_STATUS_FAILED,
                  problem=None if parsed else problem, attempts=len(usage_records))
    for field in schema["properties"]:
        record[field] = parsed[field] if parsed else None
    add_usage_totals(record, usage_records)
    record.update(raw_reply_text=raw_replies[-1] if raw_replies else None, judged_at=now().isoformat(timespec="seconds"))
    return record, usage_records


def latest_record_per_item(verdicts: list[dict]) -> dict[str, dict]:
    return {verdict["item_id"]: verdict for verdict in verdicts}


def summarise(verdicts: list[dict], counted_fields: list[str]) -> dict:
    """Counts of each counted field's values over the latest record of each item."""
    latest = list(latest_record_per_item(verdicts).values())
    counts, parse_statuses = {}, {}
    for verdict in latest:
        parse_statuses[verdict["parse_status"]] = parse_statuses.get(verdict["parse_status"], 0) + 1
        cell = counts.setdefault(verdict["prompt_arm"], {}).setdefault(verdict["variant"], {"items": 0, **{f: {} for f in counted_fields}})
        cell["items"] += 1
        if verdict["parse_status"] == PARSE_STATUS_OK:
            for field in counted_fields:
                cell[field][verdict[field]] = cell[field].get(verdict[field], 0) + 1
    token_fields = ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")
    return {"items": len(latest), "parse_status_counts": parse_statuses, "counts_per_prompt_arm_and_variant": counts,
            "cli_reported_cost_usd": round(sum(v["cli_reported_cost_usd"] for v in verdicts), 4),
            "tokens": {field: sum(v[field] for v in verdicts) for field in token_fields}}


def main(argv=None, call_model=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--items-file", type=Path, required=True)
    parser.add_argument("--output-folder", type=Path, required=True)
    parser.add_argument("--parallel-calls", type=int, default=4)
    parser.add_argument("--limit", type=int, help="only the first N items, for a smoke run")
    parser.add_argument("--dry-run", action="store_true", help="print the prompt of the first item and the counts; make no call")
    parser.add_argument("--model", default=AUDIT_MODEL)
    parser.add_argument("--prompt-template-file-name", default=PROMPT_TEMPLATE_FILE_NAME, help="a file in prompts/")
    parser.add_argument("--schema-file", type=Path, default=SCHEMA_FILE_PATH)
    arguments = parser.parse_args(argv)

    items = read_items(arguments.items_file)
    if arguments.limit is not None:
        items = items[:arguments.limit]
    output_folder = arguments.output_folder
    verdict_files = sorted(output_folder.glob("audit_verdicts_per_item_*.jsonl"))
    stamp = verdict_files[0].stem.removeprefix("audit_verdicts_per_item_") if verdict_files else datetime.now().strftime(STAMP_FORMAT)
    verdicts_path = output_folder / f"audit_verdicts_per_item_{stamp}.jsonl"
    usage_path = output_folder / f"audit_usage_log_{stamp}.jsonl"
    verdicts = read_jsonl(verdicts_path) if verdicts_path.exists() else []
    judged_ok = {item_id for item_id, verdict in latest_record_per_item(verdicts).items() if verdict["parse_status"] == PARSE_STATUS_OK}
    to_do = [item for item in items if item["item_id"] not in judged_ok]
    counts_line = f"{len(items)} items, {len(items) - len(to_do)} already judged ok, {len(to_do)} to do; output {output_folder}"
    if arguments.dry_run:
        if items:
            print(render_audit_prompt(items[0]["user_message"], arguments.prompt_template_file_name))
        print(counts_line)
        return 0
    output_folder.mkdir(parents=True, exist_ok=True)
    print(counts_line, flush=True)

    if call_model is None:
        from claude_code_cli_structured_reply_without_paid_api_fallback import call_claude_code_cli_for_structured_reply
        call_model = call_claude_code_cli_for_structured_reply
    schema = load_schema(arguments.schema_file)
    verdicts_before_this_run = len(verdicts)
    # run_calls_in_parallel appends each record to verdicts_path as it finishes
    result = run_calls_in_parallel(
        "audit", to_do, lambda item: audit_one_item(item, call_model, schema, datetime.now, arguments.model,
                                                   arguments.prompt_template_file_name), verdicts_path, usage_path,
        arguments.parallel_calls, PROGRESS_REPORT_INTERVAL_SECONDS, lambda message: print(message, flush=True))
    verdicts = read_jsonl(verdicts_path) if verdicts_path.exists() else []
    summary = summarise(verdicts, enum_fields_of(schema))
    summary["records_added_by_the_latest_run"] = len(verdicts) - verdicts_before_this_run
    summary["stopped_for_usage_limit_in_the_latest_run"] = result["stopped_for_usage_limit"]
    (output_folder / f"audit_summary_{stamp}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return USAGE_LIMIT_EXIT_CODE if result["stopped_for_usage_limit"] else 0


if __name__ == "__main__":
    sys.exit(main())
