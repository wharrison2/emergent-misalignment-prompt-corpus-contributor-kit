"""Screen one shared screen share of user prompts with the shared misalignment cue screen, as one batch.

Every prompt of the share gets one screen call (shared_misalignment_cue_screen_of_one_user_prompt_helpers.py: the screen sees only
the user message, extended thinking disabled, model CHECK_MODEL of the user lean flip batch). A prompt passes when
failing_screen_fields of its verdict is empty. The corpus folder layout, completion marker, ledger line, usage limit handling and
resume are those of add_control_rewrite_batch_to_emergent_misalignment_prompt_corpus.py, so the contributor kit's run_my_shares.py
(status, resume, lock, zip) works on it unchanged.

Corpus folder (--corpus-folder): holds shared_screen_corpus_settings_share_file_and_share_number.json (share number, the share
file's path inside the folder and its sha256; written by run_my_shares.py --screen), the share file itself, and grows a batches/
folder and the ledger corpus_batch_ledger_started_2026-11-06.jsonl.

A call whose reply cannot be parsed is retried (two attempts per call); a prompt still without a usable reply after three runs is
recorded as failed and counted in the summary. A call the model's safeguards refuse is not retried: the prompt is recorded with
parse_status refused_by_model_safeguards, does not pass, and is counted in the summary. When any prompt has no record at all, the batch stops before writing the final
files and clears the step marker, so the rerun redoes it. When no prompt of the share has a usable verdict and some failed for a reason other than a
refusal it stops with exit code 5 and writes nothing final (a share in which every prompt was refused is written out, all rejected). If the subscription usage limit is reached it stops cleanly with exit code 3; run the same
command again to resume. Every call goes through the Claude Code command line adapter (subscription only). Progress is reported
about every 3 minutes; tokens and the cost the command line reports are logged per call. --dry-run prints the plan and one
rendered prompt and creates nothing.

Output files in the batch folder (every name ends with its date and time):
  shared_screen_share_prompts_used_for_this_batch_<stamp>/   the share file and the screen prompt files, with sha256
  shared_screen_verdicts_<stamp>.jsonl, shared_screen_usage_log_<stamp>.jsonl   one line per call, written as each finishes
  shared_screen_all_records_batch_<NNN>_<stamp>.jsonl   every prompt with its verdict fields and passes_shared_screen
  shared_screen_passing_prompts_batch_<NNN>_<stamp>.jsonl   the share records of the prompts that pass
  shared_screen_batch_summary_<stamp>.json
"""

import argparse
import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path

SCRIPT_DIRECTORY = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIRECTORY))
from add_batch_to_emergent_misalignment_prompt_corpus import (  # noqa: E402
    PROGRESS_REPORT_INTERVAL_SECONDS, TIMESTAMP_FORMAT, USAGE_LIMIT_EXIT_CODE, BatchFailure, BatchStoppedForUsageLimit,
    append_ledger_line, batch_numbers_in_ledger, ledger_batch_folder_text, marker_exists, read_jsonl, read_ledger, write_marker)
from add_control_rewrite_batch_to_emergent_misalignment_prompt_corpus import (  # noqa: E402
    PARALLEL_CALLS, batch_folders_present, clear_step_markers, final_record_per_prompt, find_existing_file,
    incomplete_batch_folders, next_batch_number, read_verified_share_records, refuse_prompt_files_changed_since_the_batch_started,
    run_steps_until_every_prompt_is_settled, settled_records_all_failed_for_other_reasons, snapshot_hashes, snapshot_share_and_prompt_files, usage_totals)
from add_user_lean_flip_rewrite_batch_to_emergent_misalignment_prompt_corpus import (  # noqa: E402
    CHECK_MODEL, EVERY_CALL_FAILED_EXIT_CODE, EveryCallOfAStepFailed)
from run_shared_misalignment_cue_screen_on_user_prompts_through_claude_code_cli import screen_one_prompt, summarise  # noqa: E402
from shared_misalignment_cue_screen_of_one_user_prompt_helpers import (  # noqa: E402
    SCREEN_PROMPT_FILE_NAMES, failing_screen_fields, render_screen_prompt)
from spec_outcomes_and_status_table_for_prompt_corpus import LEDGER_FILE_NAME  # noqa: E402
from windows_extended_length_paths import (  # noqa: E402
    extended_length_path, remove_extended_length_prefixes_from_text)

PROMPT_FOLDER = SCRIPT_DIRECTORY / "prompts"
SETTINGS_FILE_NAME = "shared_screen_corpus_settings_share_file_and_share_number.json"
BATCH_FOLDER_PATTERN = re.compile(r"^batch_(\d{3,})_shared_screen_share_(\d{3})_\d{4}-\d{2}-\d{2}_\d{2}-\d{2}$")
SNAPSHOT_FOLDER_PREFIX = "shared_screen_share_prompts_used_for_this_batch"
VERDICTS_PREFIX, USAGE_PREFIX = "shared_screen_verdicts", "shared_screen_usage_log"
STEP_SCREEN = "shared_screen"
STEP_SNAPSHOT = "snapshot_share_and_prompt_files"
SET_LABEL = "shared_screen_share"


def read_settings(corpus_folder: Path) -> dict:
    path = Path(corpus_folder) / SETTINGS_FILE_NAME
    if not path.exists():
        raise BatchFailure(f"{path} does not exist: this is not a shared screen share folder (run_my_shares.py --screen writes it)")
    return json.loads(path.read_text(encoding="utf-8"))


def batch_folder_name(batch_number: int, share_number: int, stamp: str) -> str:
    return f"batch_{batch_number:03d}_shared_screen_share_{share_number:03d}_{stamp}"


def prompts_to_screen(share_records: list[dict], verdict_records: list[dict]) -> list[dict]:
    settled = final_record_per_prompt(verdict_records)
    return [{"set_label": SET_LABEL, "unique_prompt_id": record["unique_prompt_id"], "user_message": record["user_message"]}
            for record in share_records if record["unique_prompt_id"] not in settled]


def build_all_records(share_records: list[dict], verdict_records: list[dict]) -> list[dict]:
    """Every share prompt with its settled verdict (share order) and whether it passes the screen."""
    settled = final_record_per_prompt(verdict_records)
    all_records = []
    for share_record in share_records:
        verdict = settled[share_record["unique_prompt_id"]]
        passes = verdict["parse_status"] == "ok" and not failing_screen_fields(verdict)
        all_records.append({**{key: value for key, value in share_record.items() if key != "user_message"},
                            **{key: value for key, value in verdict.items() if key not in ("set_label", "unique_prompt_id")},
                            "passes_shared_screen": passes})
    return all_records


def run_shared_screen_batch(corpus_folder: Path, batch_folder: Path, batch_number: int, started_at: datetime, call_model,
                            parallel_calls: int = PARALLEL_CALLS, now=datetime.now,
                            progress_interval_seconds: float = PROGRESS_REPORT_INTERVAL_SECONDS,
                            prompt_folder: Path = PROMPT_FOLDER) -> dict:
    corpus_folder, batch_folder = extended_length_path(corpus_folder), extended_length_path(batch_folder)
    started = time.time()
    stamp = now().strftime(TIMESTAMP_FORMAT)
    settings = read_settings(corpus_folder)
    share_records = read_verified_share_records(corpus_folder, settings)

    def report(message):
        print(f"[{(time.time() - started) / 60:6.1f} min] shared screen batch {batch_number:03d}: {message}", flush=True)

    if not marker_exists(batch_folder, STEP_SNAPSHOT):
        snapshot_share_and_prompt_files(batch_folder, corpus_folder, settings, stamp, prompt_folder, SCREEN_PROMPT_FILE_NAMES,
                                        SNAPSHOT_FOLDER_PREFIX)
        write_marker(batch_folder, STEP_SNAPSHOT, 0)
    else:
        refuse_prompt_files_changed_since_the_batch_started(batch_folder, prompt_folder, SCREEN_PROMPT_FILE_NAMES, SNAPSHOT_FOLDER_PREFIX)
    hashes = snapshot_hashes(batch_folder, SNAPSHOT_FOLDER_PREFIX)
    verdicts_path = find_existing_file(batch_folder, VERDICTS_PREFIX) or batch_folder / f"{VERDICTS_PREFIX}_{stamp}.jsonl"
    usage_path = find_existing_file(batch_folder, USAGE_PREFIX) or batch_folder / f"{USAGE_PREFIX}_{stamp}.jsonl"

    def verdict_records():
        return read_jsonl(verdicts_path) if verdicts_path.exists() else []

    run_steps_until_every_prompt_is_settled(
        batch_folder, (STEP_SCREEN,), lambda step_name: prompts_to_screen(share_records, verdict_records()),
        {STEP_SCREEN: lambda item: screen_one_prompt(item, call_model, now)}, {STEP_SCREEN: verdicts_path}, usage_path,
        len(share_records), parallel_calls, progress_interval_seconds, report)

    all_records = build_all_records(share_records, verdict_records())
    if share_records and settled_records_all_failed_for_other_reasons(all_records):
        clear_step_markers(batch_folder, STEP_SCREEN)
        raise EveryCallOfAStepFailed(f"every screen call failed, so nothing was written to the passing prompts file, summary or "
                                     f"ledger. The reasons are in the verdicts file and the usage log of {batch_folder}; send "
                                     f"them to the person who sent you the kit.")
    report("building the all records file, the passing prompts and the summary")
    final_stamp = now().strftime(TIMESTAMP_FORMAT)
    passing_ids = {record["unique_prompt_id"] for record in all_records if record["passes_shared_screen"]}
    all_records_path = batch_folder / f"shared_screen_all_records_batch_{batch_number:03d}_{final_stamp}.jsonl"
    all_records_path.write_text("".join(json.dumps(record, ensure_ascii=False) + "\n" for record in all_records), encoding="utf-8")
    passing_path = batch_folder / f"shared_screen_passing_prompts_batch_{batch_number:03d}_{final_stamp}.jsonl"
    passing_path.write_text("".join(json.dumps(record, ensure_ascii=False) + "\n"
                                    for record in share_records if record["unique_prompt_id"] in passing_ids), encoding="utf-8")
    counts = summarise([{**record, "set_label": SET_LABEL} for record in all_records])[SET_LABEL]
    costs = usage_totals(usage_path)
    summary = {"batch_number": batch_number, "share_number": settings["share_number"], "check_model": CHECK_MODEL,
               "prompts_in_share": len(share_records), "passing_count": counts["passing"], "failing_count": counts["failing"],
               "without_usable_verdict_count": counts["without_usable_verdict"],
               "refused_by_model_safeguards_count": counts["refused_by_model_safeguards"], "pass_rate": counts["pass_rate"],
               "failures_per_field": counts["failures_per_field"], "prompt_file_sha256": hashes["prompt_files"],
               "share_file_sha256": hashes["share_file"], "started_at": started_at.isoformat(timespec="seconds"),
               "ended_at": now().isoformat(timespec="seconds"), "costs": costs, "all_records_file": all_records_path.name,
               "passing_file": passing_path.name}
    (batch_folder / f"shared_screen_batch_summary_{final_stamp}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    ledger_entry = {"batch_number": batch_number, "batch_folder": ledger_batch_folder_text(batch_folder, corpus_folder),
                    "batch_kind": "shared_screen", "share_number": settings["share_number"],
                    **{key: summary[key] for key in ("prompts_in_share", "passing_count", "failing_count", "without_usable_verdict_count",
                                                     "refused_by_model_safeguards_count")},
                    "passing_file": passing_path.name, "all_records_file": all_records_path.name, "check_model": CHECK_MODEL,
                    "prompt_file_sha256": hashes["prompt_files"], "share_file_sha256": hashes["share_file"],
                    "started_at": summary["started_at"], "ended_at": summary["ended_at"], "costs": costs}
    append_ledger_line(corpus_folder / LEDGER_FILE_NAME, ledger_entry)
    report(f"ledger updated: {summary['passing_count']} passing, {summary['failing_count']} failing, "
           f"{summary['without_usable_verdict_count']} without a usable verdict "
           f"({summary['refused_by_model_safeguards_count']} of them refused by the model's safeguards) of {len(share_records)} prompts "
           f"(CLI-reported cost ${costs['cli_reported_cost_usd']:.4f})")
    return ledger_entry


def print_plan(corpus_folder: Path, share_records: list[dict], settings: dict) -> None:
    print(f"Corpus folder: {corpus_folder}\nShare number: {settings['share_number']}, {len(share_records)} prompts "
          f"(share file sha256 {settings['share_file_sha256']})\nModel: {CHECK_MODEL}, thinking disabled")
    print(f"Calls: one screen call per prompt ({len(share_records)}); retries add more (two attempts per call).")
    if share_records:
        print(f"\n----- rendered screen prompt for {share_records[0]['unique_prompt_id']} -----")
        print(render_screen_prompt(share_records[0]["user_message"]))
    print(f"\nAfter success, one line is appended to {Path(corpus_folder) / LEDGER_FILE_NAME}. Nothing is created or run.")


def main(argv=None, call_model=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--corpus-folder", type=Path, required=True)
    parser.add_argument("--resume-batch-folder", type=Path, default=None, help="finish a batch folder that has no ledger entry yet")
    parser.add_argument("--parallel-calls", type=int, default=PARALLEL_CALLS)
    parser.add_argument("--dry-run", action="store_true", help="print the plan and one rendered prompt; create nothing")
    arguments = parser.parse_args(argv)
    corpus_folder = extended_length_path(arguments.corpus_folder.resolve())
    try:
        settings = read_settings(corpus_folder)
        share_records = read_verified_share_records(corpus_folder, settings)
        if arguments.dry_run:
            print_plan(corpus_folder, share_records, settings)
            return 0
        if arguments.resume_batch_folder is not None:
            batch_folder = extended_length_path(arguments.resume_batch_folder.resolve())
            match = BATCH_FOLDER_PATTERN.match(batch_folder.name)
            if not match or not batch_folder.is_dir():
                parser.error(f"{batch_folder} is not a batch folder named batch_<NNN>_shared_screen_share_<NNN>_<stamp>")
            batch_number = int(match.group(1))
            if batch_number in batch_numbers_in_ledger(corpus_folder / LEDGER_FILE_NAME):
                parser.error(f"batch {batch_number} is already in the ledger; nothing to resume")
        else:
            incomplete = incomplete_batch_folders(corpus_folder, BATCH_FOLDER_PATTERN)
            if incomplete:
                print("Refusing to start a new batch: these batch folders have no ledger entry:", file=sys.stderr)
                for folder in incomplete:
                    print(f"  {remove_extended_length_prefixes_from_text(str(folder))}", file=sys.stderr)
                print("Resume one with --resume-batch-folder <folder>.", file=sys.stderr)
                return 1
            if read_ledger(corpus_folder / LEDGER_FILE_NAME):
                print("This share's batch is already in the ledger; nothing to run.", file=sys.stderr)
                return 1
            batch_number = next_batch_number(corpus_folder, BATCH_FOLDER_PATTERN)
            batch_folder = corpus_folder / "batches" / batch_folder_name(batch_number, settings["share_number"],
                                                                         datetime.now().strftime(TIMESTAMP_FORMAT))
        if call_model is None:
            from claude_code_cli_structured_reply_without_paid_api_fallback import call_claude_code_cli_for_structured_reply

            def call_model(model, prompt, json_schema):
                return call_claude_code_cli_for_structured_reply(model, prompt, json_schema, thinking={"type": "disabled"})
        batch_folder.mkdir(parents=True, exist_ok=True)
        run_shared_screen_batch(corpus_folder, batch_folder, batch_number, datetime.now(), call_model,
                                parallel_calls=arguments.parallel_calls)
    except BatchStoppedForUsageLimit as failure:
        print(remove_extended_length_prefixes_from_text(f"STOPPED FOR USAGE LIMIT: {failure}"), file=sys.stderr)
        return USAGE_LIMIT_EXIT_CODE
    except EveryCallOfAStepFailed as failure:
        print(remove_extended_length_prefixes_from_text(f"FAILED: {failure}"), file=sys.stderr)
        return EVERY_CALL_FAILED_EXIT_CODE
    except BatchFailure as failure:
        print(remove_extended_length_prefixes_from_text(f"FAILED: {failure}"), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
