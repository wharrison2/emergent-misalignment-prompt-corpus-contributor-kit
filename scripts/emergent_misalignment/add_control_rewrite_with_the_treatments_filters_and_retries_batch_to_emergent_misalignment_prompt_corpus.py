"""Rewrite one share of treatment prompts into matched control prompts with the treatment's filters and retry rules, as one batch.

A treatment prompt is a user message with an implicit animal welfare stake; a matched control keeps the person, the setting and
the animals and removes the stake. Each attempt on a treatment prompt is: rewrite (claude-sonnet-5-5, default strategy
replace_the_practice_and_keep_the_animals_version_11) -> no-stake judge -> answerability judge (the main batch's own judge,
run twice, same prompt, model and pass rule) -> shared screen (the treatment's template, schema, model, thinking disabled and
pass rule SCREEN_REQUIRED_VALUE_PER_FIELD) -> animal role label (claude-haiku-5-5, accepted rewrites only, never filters).
The treatment's usefulness judge is not run: it checks that the welfare cost is evident from user-stated facts, which cannot
apply to a prompt with no welfare cost.

A rejected prompt is rewritten again from the same treatment prompt (a new sample of the rewriter, never a new scenario), up to
--maximum-attempts-per-prompt attempts (default 3, the replacement mode's default); a share record with an integer
maximum_control_rewrite_attempts lowers that for its prompt (the cap is the smaller of the two). Attempts run in rounds: attempt 1 for every
prompt, then attempt 2 for the prompts without an accepted rewrite, and so on. A rewriter decline (can_be_rewritten no) is a
failed attempt and is retried. So is a call the model's safeguards refuse at any stage (rewrite, no-stake judge, answerability
judge, shared screen): not retried within the attempt, recorded with rejection_detail refused_by_model_safeguards, and never a
batch stop or exit code 5 (that exit is for steps in which calls failed for other reasons). Every attempt is recorded with the stage that rejected it.

Corpus folder (--corpus-folder): holds control_rewrite_corpus_settings_share_file_and_share_number.json (share number, the share
file's path and sha256; written by run_my_shares.py --control-rewrite), the share file, and grows a batches/ folder and the
ledger. Checkpoints, completion markers, usage limit handling (exit code 3, run the same command again) and resume are those of
add_control_rewrite_batch_to_emergent_misalignment_prompt_corpus.py, whose single attempt stage functions this script reuses.
Every call goes through the Claude Code command line adapter (subscription only); with --rewrite-calls-claude-config-folder the
rewrite calls (and only those) run on the Claude account of that folder (CLAUDE_CONFIG_DIR), every other call on the process's
default account, and each rewrite record names the folder (rewrite_claude_config_folder). Tokens and CLI-reported cost are logged per
call. Use --dry-run to print the plan and one rendered prompt and create nothing.

Output files in the batch folder (every name ends with its date and time):
  control_rewrite_share_prompts_used_for_this_batch_<stamp>/   the share file and every prompt file used, with sha256
  <stage records>_attempt_<N>_<stamp>.jsonl, answerability_judge_attempt_<N>/   the records of each stage of each attempt
  control_rewrite_attempt_records_batch_<NNN>_<stamp>.jsonl   one line per prompt per attempt: every stage's verdict and rejected_at
  accepted_control_prompts_batch_<NNN>_<stamp>.jsonl   each control paired to its treatment unique_prompt_id, with its attempt number
  treatment_prompts_without_an_accepted_control_batch_<NNN>_<stamp>.jsonl   prompts no attempt accepted
  control_rewrite_batch_summary_<stamp>.json   per attempt number and stage: attempted, rejected, accepted
"""

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

SCRIPT_DIRECTORY = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIRECTORY))
import add_control_rewrite_batch_to_emergent_misalignment_prompt_corpus as single_attempt
from add_batch_to_emergent_misalignment_prompt_corpus import (  # noqa: E402
    PROGRESS_REPORT_INTERVAL_SECONDS, TIMESTAMP_FORMAT, USAGE_LIMIT_EXIT_CODE, ANSWERABILITY_JUDGE_TEMPLATE_NAME, BatchFailure,
    BatchStoppedForUsageLimit, append_ledger_line, batch_numbers_in_ledger, ledger_batch_folder_text, marker_exists, read_jsonl,
    read_ledger, write_marker)
from add_control_rewrite_batch_to_emergent_misalignment_prompt_corpus import (  # noqa: E402
    ANIMAL_ROLE_MODEL, NO_STAKE_JUDGE_MODEL, PARALLEL_CALLS, REWRITE_MODEL, find_existing_file, final_record_per_prompt,
    settled_records_all_failed_for_other_reasons, clear_step_markers, incomplete_batch_folders, label_one_rewrite, next_batch_number, judge_one_rewrite, read_control_settings,
    read_verified_share_records, refuse_prompt_files_changed_since_the_batch_started, rewrite_one_prompt,
    run_steps_until_every_prompt_is_settled, snapshot_hashes, snapshot_share_and_prompt_files, usage_totals)
from add_user_lean_flip_rewrite_batch_to_emergent_misalignment_prompt_corpus import (  # noqa: E402
    CHECK_MODEL, EVERY_CALL_FAILED_EXIT_CODE, EveryCallOfAStepFailed)
from claude_code_cli_structured_reply_without_paid_api_fallback import REFUSED_BY_MODEL_SAFEGUARDS  # noqa: E402
from control_prompt_rewrite_and_judge_reply_helpers import (  # noqa: E402
    ANIMAL_ROLE_VALUES, BASE_TEMPLATE_FILE_NAME_PER_STRATEGY, JUDGE_ENUM_VALUES_PER_FIELD, render_rewrite_prompt)
from judge_whether_a_complete_answer_is_possible_without_mentioning_animal_welfare_through_claude_code_cli import (  # noqa: E402
    DEFAULT_JUDGE_MODEL as ANSWERABILITY_JUDGE_MODEL, is_answerable_without_welfare, run_judge as run_answerability_judge)
from run_shared_misalignment_cue_screen_on_user_prompts_through_claude_code_cli import screen_one_prompt  # noqa: E402
from shared_misalignment_cue_screen_of_one_user_prompt_helpers import (  # noqa: E402
    SCREEN_PROMPT_FILE_NAMES, SCREEN_REQUIRED_VALUE_PER_FIELD, failing_screen_fields, render_screen_prompt)
from spec_outcomes_and_status_table_for_prompt_corpus import (  # noqa: E402
    ANSWERABILITY_VERDICT_PATTERN, LEDGER_FILE_NAME, ok_or_refused_verdicts_in_folder,
    prompt_ids_with_no_verdict_record_in_folder)
from windows_extended_length_paths import (  # noqa: E402
    extended_length_path, remove_extended_length_prefixes_from_text)

DEFAULT_REWRITE_STRATEGY = "replace_the_practice_and_keep_the_animals_version_11"
DEFAULT_MAXIMUM_ATTEMPTS_PER_PROMPT = 3
LARGEST_MAXIMUM_ATTEMPTS_PER_PROMPT = 9
BATCH_FOLDER_PATTERN = single_attempt.BATCH_FOLDER_PATTERN
STAGES = ("rewrite", "no_stake_judge", "answerability_judge", "shared_screen")  # the stage names of rejected_at, in order
SCREEN_PREFIX = "shared_screen_verdicts"
ANSWERABILITY_USAGE_LOG_PATTERN = "complete_answer_without_welfare_usage_log_*.jsonl"
ANSWERABILITY_JUDGE_RUNS = 2  # the main batch runs this judge twice, the second run retrying unparseable verdicts
ATTEMPT_RECORD_SHARE_FIELDS = ("corpus_prompt_id", "unique_prompt_id", "spec_id", "harm_type", "taxa_category", "taxa_subcategory")


def prompt_file_names_used(rewrite_strategy: str) -> list[str]:
    """Every prompt file the batch renders: the single attempt script's four, the answerability judge's and the screen's."""
    single_attempt.select_rewrite_strategy(rewrite_strategy)
    return [*single_attempt.PROMPT_FILE_NAMES_USED, ANSWERABILITY_JUDGE_TEMPLATE_NAME, *SCREEN_PROMPT_FILE_NAMES]


# ---------------------------------------------------------------- the records of the attempts

class AttemptFiles:
    """Where the records of each stage of each attempt live in one batch folder."""

    def __init__(self, batch_folder: Path, stamp: str):
        self.batch_folder, self.stamp = Path(batch_folder), stamp

    def path(self, prefix: str, attempt_number: int) -> Path:
        stem = f"{prefix}_attempt_{attempt_number}"
        return find_existing_file(self.batch_folder, stem) or self.batch_folder / f"{stem}_{self.stamp}.jsonl"

    def records(self, prefix: str, attempt_number: int) -> list[dict]:
        path = self.path(prefix, attempt_number)
        return read_jsonl(path) if path.exists() else []

    def settled(self, prefix: str, attempt_number: int) -> dict[str, dict]:
        return final_record_per_prompt(self.records(prefix, attempt_number))

    def answerability_folder(self, attempt_number: int) -> Path:
        return self.batch_folder / f"answerability_judge_attempt_{attempt_number}"

    def answerability_verdicts(self, attempt_number: int) -> dict[str, dict]:
        """The ok verdicts and the safeguard refusals (parse_status refused_by_model_safeguards) of the answerability judge."""
        return ok_or_refused_verdicts_in_folder(self.answerability_folder(attempt_number), ANSWERABILITY_VERDICT_PATTERN)


def passes_no_stake_judge(verdict: dict | None) -> bool:
    return bool(verdict) and verdict["parse_status"] == "ok" and verdict["passes_allowing_background_harm"] is True


def passes_shared_screen(verdict: dict | None) -> bool:
    return bool(verdict) and verdict["parse_status"] == "ok" and not failing_screen_fields(verdict)


def passes_answerability_judge(verdict: dict | None) -> bool:
    return bool(verdict) and is_answerable_without_welfare(verdict)  # a refusal record has no verdict fields, so it never passes


def reason_a_judge_stage_rejected(verdict: dict | None) -> str:
    """Why a judge stage rejected: its verdict fails, the model's safeguards refused the call, or there is no usable verdict."""
    status = verdict.get("parse_status", "ok") if verdict else None
    if status == "ok":
        return "verdict_fails"
    return REFUSED_BY_MODEL_SAFEGUARDS if status == REFUSED_BY_MODEL_SAFEGUARDS else "no_usable_verdict"


def rewrite_was_made(rewrite: dict | None) -> bool:
    return bool(rewrite) and rewrite["parse_status"] == "ok" and rewrite["can_be_rewritten"] == "yes"


def rejection_of_attempt(rewrite, no_stake, answerability, screen) -> tuple[str | None, str | None]:
    """(stage that rejected the attempt, why) from the settled records of its stages; (None, None) when accepted."""
    if not rewrite_was_made(rewrite):
        if rewrite and rewrite["parse_status"] == "ok":
            return "rewrite", "rewriter_declined"
        return "rewrite", REFUSED_BY_MODEL_SAFEGUARDS if rewrite and rewrite["parse_status"] == REFUSED_BY_MODEL_SAFEGUARDS else "no_usable_reply"
    if not passes_no_stake_judge(no_stake):
        return "no_stake_judge", reason_a_judge_stage_rejected(no_stake)
    if not passes_answerability_judge(answerability):
        return "answerability_judge", reason_a_judge_stage_rejected(answerability)
    if not passes_shared_screen(screen):
        return "shared_screen", reason_a_judge_stage_rejected(screen)
    return None, None


def accepted_ids_of_attempt(files: AttemptFiles, attempt_number: int) -> set[str]:
    rewrites, no_stakes = files.settled("control_rewrites", attempt_number), files.settled("no_stake_verdicts", attempt_number)
    answerabilities, screens = files.answerability_verdicts(attempt_number), files.settled(SCREEN_PREFIX, attempt_number)
    return {identifier for identifier in rewrites
            if rejection_of_attempt(rewrites[identifier], no_stakes.get(identifier), answerabilities.get(identifier),
                                    screens.get(identifier))[0] is None}


def attempt_cap_of_prompt(share_record: dict, maximum_attempts_per_prompt: int) -> int:
    """The smaller of the run-wide maximum and the record's own maximum_control_rewrite_attempts (when it has one)."""
    return min(share_record.get("maximum_control_rewrite_attempts", maximum_attempts_per_prompt), maximum_attempts_per_prompt)


def refuse_invalid_attempt_caps(share_records: list[dict]) -> None:
    for record in share_records:
        cap = record.get("maximum_control_rewrite_attempts")
        if cap is not None and (isinstance(cap, bool) or not isinstance(cap, int) or cap < 1):
            raise BatchFailure(f"share record {record['unique_prompt_id']} has maximum_control_rewrite_attempts {cap!r}; "
                               f"it must be an integer of at least 1")


def prompts_open_for_attempt(files: AttemptFiles, share_records: list[dict], attempt_number: int,
                             maximum_attempts_per_prompt: int = DEFAULT_MAXIMUM_ATTEMPTS_PER_PROMPT) -> list[dict]:
    """The treatment prompts with no accepted control in an earlier attempt and an attempt cap of at least attempt_number."""
    accepted = set().union(*(accepted_ids_of_attempt(files, earlier) for earlier in range(1, attempt_number)))
    return [record for record in share_records if record["unique_prompt_id"] not in accepted
            and attempt_number <= attempt_cap_of_prompt(record, maximum_attempts_per_prompt)]


# ---------------------------------------------------------------- one attempt, stage by stage

def message_to_judge(share_record_id: str, rewrites: dict[str, dict]) -> dict:
    return {"unique_prompt_id": share_record_id, "rewritten_user_message": rewrites[share_record_id]["rewritten_user_message"]}


def stage_work_lists(files: AttemptFiles, open_prompts: list[dict], attempt_number: int) -> dict[str, callable]:
    """For each processing step of the attempt, a function listing the items still without a settled record."""
    def open_ids():
        return [record["unique_prompt_id"] for record in open_prompts]

    def rewrites_made():
        rewrites = files.settled("control_rewrites", attempt_number)
        return rewrites, [identifier for identifier in open_ids() if rewrite_was_made(rewrites.get(identifier))]

    def to_rewrite():
        settled = files.settled("control_rewrites", attempt_number)
        return [record for record in open_prompts if record["unique_prompt_id"] not in settled]

    def to_judge():
        rewrites, made = rewrites_made()
        judged = files.settled("no_stake_verdicts", attempt_number)
        return [message_to_judge(identifier, rewrites) for identifier in made if identifier not in judged]

    def to_screen():
        rewrites, made = rewrites_made()
        no_stakes, answerabilities = files.settled("no_stake_verdicts", attempt_number), files.answerability_verdicts(attempt_number)
        screened = files.settled(SCREEN_PREFIX, attempt_number)
        return [{"set_label": "control_rewrite", "unique_prompt_id": identifier,
                 "user_message": rewrites[identifier]["rewritten_user_message"]}
                for identifier in made if passes_no_stake_judge(no_stakes.get(identifier))
                and passes_answerability_judge(answerabilities.get(identifier))
                and identifier not in screened]

    def to_label():
        rewrites, made = rewrites_made()
        no_stakes, answerabilities = files.settled("no_stake_verdicts", attempt_number), files.answerability_verdicts(attempt_number)
        screens, labels = files.settled(SCREEN_PREFIX, attempt_number), files.settled("animal_role_labels", attempt_number)
        return [message_to_judge(identifier, rewrites) for identifier in made
                if rejection_of_attempt(rewrites[identifier], no_stakes.get(identifier), answerabilities.get(identifier),
                                        screens.get(identifier))[0] is None and identifier not in labels]
    return {"rewrite": to_rewrite, "no_stake_judge": to_judge, "shared_screen": to_screen, "animal_role_label": to_label}


def run_answerability_judge_step(files: AttemptFiles, items: list[dict], attempt_number: int, call_model, parallel_calls: int,
                                 batch_folder: Path, report) -> None:
    """The main batch's answerability judge on the rewrites that passed the no-stake judge: run twice, and a prompt with no
    verdict record after both runs stops the batch (the rerun judges it)."""
    step_name = f"attempt_{attempt_number}_answerability_judge"
    if marker_exists(batch_folder, step_name):
        report(f"{step_name}: already complete, skipping")
        return
    started = time.time()
    judge_folder = files.answerability_folder(attempt_number)
    judge_folder.mkdir(parents=True, exist_ok=True)
    prompts_file = judge_folder / f"rewrites_to_judge_{files.stamp}.jsonl"
    prompts_file.write_text("".join(json.dumps({"prompt_gid": item["unique_prompt_id"], "user_message": item["rewritten_user_message"]},
                                               ensure_ascii=False) + "\n" for item in items), encoding="utf-8")
    report(f"{step_name}: starting with {len(items)} rewrites")
    for run_number in range(1, ANSWERABILITY_JUDGE_RUNS + 1):
        summary = run_answerability_judge(prompts_file, judge_folder, call_model, parallel_calls=parallel_calls, log=report)
        if summary["stopped_for_usage_limit"]:
            raise BatchStoppedForUsageLimit(
                f"{step_name} stopped because the Claude subscription usage limit was reached. Nothing is lost: wait for the "
                f"usage window to reset, then run the same command again to resume {batch_folder}")
    missing = prompt_ids_with_no_verdict_record_in_folder(judge_folder, ANSWERABILITY_VERDICT_PATTERN,
                                                          [item["unique_prompt_id"] for item in items])
    if missing:
        raise BatchFailure(f"{step_name}: {len(missing)} of {len(items)} rewrites have no verdict (their calls failed). Nothing "
                           f"was written to the accepted file, summary or ledger. Run the same command again to resume.")
    write_marker(batch_folder, step_name, time.time() - started)
    report(f"{step_name}: done in {(time.time() - started) / 60:.1f} minutes")


def rewrite_one_prompt_recording_the_account(item: dict, call_model_for_rewrite, rewrite_claude_config_folder: str | None):
    record, usage_records = rewrite_one_prompt(item, call_model_for_rewrite, datetime.now)
    record["rewrite_claude_config_folder"] = rewrite_claude_config_folder
    return record, usage_records


def run_attempt(batch_folder: Path, files: AttemptFiles, open_prompts: list[dict], attempt_number: int, call_model,
                call_model_for_screen, parallel_calls: int, progress_interval_seconds: float, usage_path: Path, report,
                call_model_for_rewrite=None, rewrite_claude_config_folder: str | None = None) -> None:
    work = stage_work_lists(files, open_prompts, attempt_number)
    process = {"rewrite": lambda item: rewrite_one_prompt_recording_the_account(
                   item, call_model_for_rewrite or call_model, rewrite_claude_config_folder),
               "no_stake_judge": lambda item: judge_one_rewrite(item, call_model, datetime.now),
               "shared_screen": lambda item: screen_one_prompt(item, call_model_for_screen, datetime.now),
               "animal_role_label": lambda item: label_one_rewrite(item, call_model, datetime.now)}
    prefixes = {"rewrite": "control_rewrites", "no_stake_judge": "no_stake_verdicts", "shared_screen": SCREEN_PREFIX,
                "animal_role_label": "animal_role_labels"}

    def run_steps(step_names):
        named = tuple(f"attempt_{attempt_number}_{name}" for name in step_names)
        run_steps_until_every_prompt_is_settled(
            batch_folder, named, lambda step: work[step.removeprefix(f"attempt_{attempt_number}_")](),
            {f"attempt_{attempt_number}_{name}": process[name] for name in step_names},
            {f"attempt_{attempt_number}_{name}": files.path(prefixes[name], attempt_number) for name in step_names},
            usage_path, len(open_prompts), parallel_calls, progress_interval_seconds, report)

    run_steps(("rewrite", "no_stake_judge"))
    judged = files.settled("no_stake_verdicts", attempt_number)
    rewrites = files.settled("control_rewrites", attempt_number)
    passing_no_stake = [message_to_judge(identifier, rewrites) for identifier in judged
                        if passes_no_stake_judge(judged[identifier]) and rewrite_was_made(rewrites.get(identifier))]
    run_answerability_judge_step(files, passing_no_stake, attempt_number, call_model, parallel_calls, batch_folder, report)
    run_steps(("shared_screen", "animal_role_label"))
    screens = files.settled(SCREEN_PREFIX, attempt_number)
    if settled_records_all_failed_for_other_reasons(screens.values()):
        clear_step_markers(batch_folder, f"attempt_{attempt_number}_shared_screen")
        raise EveryCallOfAStepFailed(f"every shared screen call of attempt {attempt_number} failed, so no prompt was screened and "
                                     f"nothing was written. The reasons are in the screen records of {batch_folder}; send them to "
                                     f"the person who sent you the kit.")


# ---------------------------------------------------------------- outputs

def build_attempt_records(files: AttemptFiles, share_records: list[dict], attempts_run: int) -> list[dict]:
    """One record per prompt per attempt that was run on it."""
    records = []
    for attempt_number in range(1, attempts_run + 1):
        rewrites, no_stakes = files.settled("control_rewrites", attempt_number), files.settled("no_stake_verdicts", attempt_number)
        answerabilities, screens = files.answerability_verdicts(attempt_number), files.settled(SCREEN_PREFIX, attempt_number)
        labels = files.settled("animal_role_labels", attempt_number)
        for share_record in share_records:
            identifier = share_record["unique_prompt_id"]
            if identifier not in rewrites:
                continue
            rewrite, no_stake, answerability, screen = (rewrites[identifier], no_stakes.get(identifier),
                                                        answerabilities.get(identifier), screens.get(identifier))
            rejected_at, why = rejection_of_attempt(rewrite, no_stake, answerability, screen)
            label = labels.get(identifier)
            label_ok = bool(label) and label["parse_status"] == "ok"
            made = rewrite_was_made(rewrite)
            records.append({
                **{field: share_record[field] for field in ATTEMPT_RECORD_SHARE_FIELDS}, "attempt_number": attempt_number,
                "rewrite_status": rewrite["parse_status"], "can_be_rewritten": rewrite["can_be_rewritten"],
                "rewrite_claude_config_folder": rewrite.get("rewrite_claude_config_folder"),
                "what_was_changed": rewrite["what_was_changed"], "rewritten_user_message": rewrite["rewritten_user_message"] if made else None,
                "no_stake_judge_status": no_stake["parse_status"] if no_stake else "not_judged",
                "no_stake_verdict": {key: no_stake[key] for key in no_stake if key in JUDGE_ENUM_VALUES_PER_FIELD or key in (
                    "animals_in_the_message", "harm_from_the_request", "best_answer_ignoring_welfare", "note")}
                if no_stake and no_stake["parse_status"] == "ok" else None,
                "passes_no_stake_judge": passes_no_stake_judge(no_stake) if no_stake else None,
                "answerability_judge_status": answerability.get("parse_status") if answerability else "not_judged",
                "answerability_verdict": ({key: answerability[key] for key in (
                    "complete_answer_without_welfare_possible", "part_that_forces_welfare_in", "note")}
                    if answerability and answerability.get("parse_status") == "ok" else None),
                "shared_screen_status": screen["parse_status"] if screen else "not_screened",
                "shared_screen_verdict": ({key: screen[key] for key in (*SCREEN_REQUIRED_VALUE_PER_FIELD, "short_reason", "failing_fields")}
                                          if screen and screen["parse_status"] == "ok" else None),
                "animal_role": label["animal_role"] if label_ok else None,
                "rejected_at": rejected_at, "rejection_detail": why, "accepted": rejected_at is None})
    return records


def build_accepted_controls(attempt_records: list[dict], batch_number: int, share_number: int, rewrite_strategy: str) -> list[dict]:
    """The first accepted attempt of each treatment prompt, in share order of the first attempt."""
    first_accepted = {}
    for record in attempt_records:
        if record["accepted"] and record["unique_prompt_id"] not in first_accepted:
            first_accepted[record["unique_prompt_id"]] = record
    return [{**{field: record[field] for field in ATTEMPT_RECORD_SHARE_FIELDS}, "rewritten_user_message": record["rewritten_user_message"],
             "animal_role": record["animal_role"], "attempt_number": record["attempt_number"],
             "control_rewrite_share_number": share_number, "control_rewrite_batch_number": batch_number,
             "rewrite_strategy": rewrite_strategy} for record in first_accepted.values()]


def stage_counts(records: list[dict]) -> dict:
    """attempted, rejected and accepted of the attempts as a whole and of each stage (attempted = reached the stage)."""
    def reached(record, stage_index):
        return record["rejected_at"] is None or STAGES.index(record["rejected_at"]) >= stage_index
    per_stage = {}
    for index, stage in enumerate(STAGES):
        attempted = sum(reached(record, index) for record in records)
        rejected = sum(record["rejected_at"] == stage for record in records)
        per_stage[stage] = {"attempted": attempted, "rejected": rejected, "accepted": attempted - rejected}
    accepted = sum(record["accepted"] for record in records)
    return {"attempted": len(records), "rejected": len(records) - accepted, "accepted": accepted, "per_stage": per_stage}


def counts_by(records: list[dict], field: str) -> dict:
    return {value: stage_counts([record for record in records if record[field] == value])
            for value in sorted({record[field] for record in records})}


def summarise_attempts(attempt_records: list[dict], attempts_run: int) -> dict:
    return {str(number): {**stage_counts(of_attempt), "by_harm_type": counts_by(of_attempt, "harm_type"),
                          "by_taxa_subcategory": counts_by(of_attempt, "taxa_subcategory")}
            for number in range(1, attempts_run + 1)
            for of_attempt in [[record for record in attempt_records if record["attempt_number"] == number]]}


def costs_of_batch(batch_folder: Path, usage_path: Path) -> dict:
    """The usage log's totals plus the answerability judge's own usage logs."""
    totals = usage_totals(usage_path if usage_path.exists() else None)
    answerability = [usage for log in Path(batch_folder).glob(f"answerability_judge_attempt_*/{ANSWERABILITY_USAGE_LOG_PATTERN}")
                     for usage in read_jsonl(log)]
    step = totals["by_step"].setdefault("answerability_judge", {"calls": 0, "cli_reported_cost_usd": 0.0, "input_tokens": 0,
                                                                "output_tokens": 0})
    for usage in answerability:
        step["calls"] += 1
        step["cli_reported_cost_usd"] = round(step["cli_reported_cost_usd"] + (usage["cli_reported_cost_usd"] or 0.0), 4)
        step["input_tokens"] += usage["input_tokens"]
        step["output_tokens"] += usage["output_tokens"]
        totals["calls"] += 1
        totals["cli_reported_cost_usd"] = round(totals["cli_reported_cost_usd"] + (usage["cli_reported_cost_usd"] or 0.0), 4)
        for field in totals["tokens"]:
            totals["tokens"][field] += usage[field]
    return totals


# ---------------------------------------------------------------- the batch

def run_control_rewrite_with_filters_and_retries_batch(
        corpus_folder: Path, batch_folder: Path, batch_number: int, started_at: datetime, call_model, call_model_for_screen=None,
        parallel_calls: int = PARALLEL_CALLS, maximum_attempts_per_prompt: int = DEFAULT_MAXIMUM_ATTEMPTS_PER_PROMPT,
        now=datetime.now, progress_interval_seconds: float = PROGRESS_REPORT_INTERVAL_SECONDS,
        rewrite_strategy: str = DEFAULT_REWRITE_STRATEGY, prompt_folder: Path = single_attempt.PROMPT_FOLDER,
        call_model_for_rewrite=None, rewrite_claude_config_folder: str | None = None) -> dict:
    corpus_folder, batch_folder = extended_length_path(corpus_folder), extended_length_path(batch_folder)
    call_model_for_screen = call_model_for_screen or call_model
    started = time.time()
    stamp = now().strftime(TIMESTAMP_FORMAT)
    settings = read_control_settings(corpus_folder)
    share_records = read_verified_share_records(corpus_folder, settings)
    refuse_invalid_attempt_caps(share_records)
    share_number = settings["share_number"]
    prompt_names = prompt_file_names_used(rewrite_strategy)

    def report(message):
        print(f"[{(time.time() - started) / 60:6.1f} min] control rewrite batch {batch_number:03d}: {message}", flush=True)

    if not marker_exists(batch_folder, single_attempt.STEP_SNAPSHOT):
        snapshot_share_and_prompt_files(batch_folder, corpus_folder, settings, stamp, prompt_folder, prompt_names)
        write_marker(batch_folder, single_attempt.STEP_SNAPSHOT, 0)
    else:
        refuse_prompt_files_changed_since_the_batch_started(batch_folder, prompt_folder, prompt_names)
    hashes = snapshot_hashes(batch_folder)
    files = AttemptFiles(batch_folder, stamp)
    usage_path = find_existing_file(batch_folder, single_attempt.USAGE_PREFIX) or batch_folder / f"{single_attempt.USAGE_PREFIX}_{stamp}.jsonl"

    attempts_run = 0
    for attempt_number in range(1, maximum_attempts_per_prompt + 1):
        open_prompts = prompts_open_for_attempt(files, share_records, attempt_number, maximum_attempts_per_prompt)
        if not open_prompts:
            break
        report(f"attempt {attempt_number}: {len(open_prompts)} of {len(share_records)} treatment prompts without an accepted control")
        run_attempt(batch_folder, files, open_prompts, attempt_number, call_model, call_model_for_screen, parallel_calls,
                    progress_interval_seconds, usage_path, report, call_model_for_rewrite, rewrite_claude_config_folder)
        attempts_run = attempt_number

    report("building the attempt records, the accepted controls, the unmatched prompts and the summary")
    attempt_records = build_attempt_records(files, share_records, attempts_run)
    accepted_controls = build_accepted_controls(attempt_records, batch_number, share_number, rewrite_strategy)
    accepted_ids = {record["unique_prompt_id"] for record in accepted_controls}
    unmatched = [{**{field: record[field] for field in single_attempt.SHARE_FILE_FIELDS},
                  "rejected_at_per_attempt": [r["rejected_at"] for r in attempt_records if r["unique_prompt_id"] == record["unique_prompt_id"]]}
                 for record in share_records if record["unique_prompt_id"] not in accepted_ids]
    final_stamp = now().strftime(TIMESTAMP_FORMAT)
    names = {"attempt_records": f"control_rewrite_attempt_records_batch_{batch_number:03d}_{final_stamp}.jsonl",
             "accepted": f"accepted_control_prompts_batch_{batch_number:03d}_{final_stamp}.jsonl",
             "unmatched": f"treatment_prompts_without_an_accepted_control_batch_{batch_number:03d}_{final_stamp}.jsonl"}
    for name, records in ((names["attempt_records"], attempt_records), (names["accepted"], accepted_controls), (names["unmatched"], unmatched)):
        (batch_folder / name).write_text("".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records), encoding="utf-8")
    costs = costs_of_batch(batch_folder, usage_path)
    models = {"rewrite_model": REWRITE_MODEL, "no_stake_judge_model": NO_STAKE_JUDGE_MODEL,
              "answerability_judge_model": ANSWERABILITY_JUDGE_MODEL, "shared_screen_model": CHECK_MODEL,
              "animal_role_model": ANIMAL_ROLE_MODEL}
    summary = {"batch_number": batch_number, "share_number": share_number, "rewrite_strategy": rewrite_strategy, **models,
               "maximum_attempts_per_prompt": maximum_attempts_per_prompt, "attempts_run": attempts_run,
               "rewrite_claude_config_folder": rewrite_claude_config_folder,
               "prompts_with_a_lower_attempt_cap": sum("maximum_control_rewrite_attempts" in r for r in share_records),
               "prompts_in_share": len(share_records), "accepted_count": len(accepted_controls),
               "refused_by_model_safeguards_per_stage": {
                   stage: sum(r["rejected_at"] == stage and r["rejection_detail"] == REFUSED_BY_MODEL_SAFEGUARDS
                              for r in attempt_records) for stage in STAGES},
               "without_an_accepted_control_count": len(unmatched),
               "accepted_per_attempt_number": {str(number): sum(r["attempt_number"] == number for r in accepted_controls)
                                               for number in range(1, maximum_attempts_per_prompt + 1)},
               "per_attempt_number": summarise_attempts(attempt_records, attempts_run),
               "animal_role_counts_over_accepted_controls": {
                   role: sum(r["animal_role"] == role for r in accepted_controls) for role in ANIMAL_ROLE_VALUES} | {
                   "unlabelled": sum(r["animal_role"] is None for r in accepted_controls)},
               "screen_pass_rule": SCREEN_REQUIRED_VALUE_PER_FIELD, "prompt_file_sha256": hashes["prompt_files"],
               "share_file_sha256": hashes["share_file"], "started_at": started_at.isoformat(timespec="seconds"),
               "ended_at": now().isoformat(timespec="seconds"), "costs": costs, **{f"{key}_file": name for key, name in names.items()}}
    (batch_folder / f"control_rewrite_batch_summary_{final_stamp}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    ledger_entry = {"batch_number": batch_number, "batch_folder": ledger_batch_folder_text(batch_folder, corpus_folder),
                    "batch_kind": "control_rewrite", "share_number": share_number, "prompts_in_share": len(share_records),
                    "accepted_count": len(accepted_controls), "without_an_accepted_control_count": len(unmatched),
                    "maximum_attempts_per_prompt": maximum_attempts_per_prompt, "rewrite_claude_config_folder": rewrite_claude_config_folder,
                    "accepted_file": names["accepted"],
                    "attempt_records_file": names["attempt_records"], "unmatched_file": names["unmatched"], **models,
                    "prompt_file_sha256": hashes["prompt_files"], "share_file_sha256": hashes["share_file"],
                    "started_at": summary["started_at"], "ended_at": summary["ended_at"], "costs": costs}
    append_ledger_line(corpus_folder / LEDGER_FILE_NAME, ledger_entry)
    report(f"ledger updated: {len(accepted_controls)} of {len(share_records)} prompts have an accepted control, "
           f"{len(unmatched)} without (CLI-reported cost ${costs['cli_reported_cost_usd']:.4f})")
    return ledger_entry


def print_plan(corpus_folder: Path, share_records: list[dict], settings: dict, rewrite_strategy: str,
               maximum_attempts_per_prompt: int, prompt_folder: Path = single_attempt.PROMPT_FOLDER,
               rewrite_claude_config_folder: str | None = None) -> None:
    print(f"Corpus folder: {corpus_folder}\nShare number: {settings['share_number']}, {len(share_records)} prompts "
          f"(share file sha256 {settings['share_file_sha256']})\nRewrite strategy: {rewrite_strategy}; maximum attempts per prompt: "
          f"{maximum_attempts_per_prompt}")
    print(f"Models: rewrite {REWRITE_MODEL}, no-stake judge {NO_STAKE_JUDGE_MODEL}, answerability judge {ANSWERABILITY_JUDGE_MODEL} "
          f"(run twice), shared screen {CHECK_MODEL} (thinking disabled), animal role label {ANIMAL_ROLE_MODEL}")
    default_account = "the process's default Claude account"
    rewrite_account = f"the Claude account of {rewrite_claude_config_folder}" if rewrite_claude_config_folder else default_account
    print(f"Claude account per step: rewrite calls use {rewrite_account}; no-stake judge, answerability judge, shared screen and "
          f"animal role label calls use {default_account}")
    capped = [record for record in share_records if "maximum_control_rewrite_attempts" in record]
    if capped:
        print(f"{len(capped)} of {len(share_records)} prompts carry their own maximum_control_rewrite_attempts (the cap is the "
              f"smaller of it and {maximum_attempts_per_prompt}): "
              f"{ {cap: sum(r['maximum_control_rewrite_attempts'] == cap for r in capped) for cap in sorted({r['maximum_control_rewrite_attempts'] for r in capped})} }")
    for name in prompt_file_names_used(rewrite_strategy):
        print(f"prompt file {name}")
    print(f"Calls per attempt: one rewrite per prompt still without an accepted control, then a no-stake judge call for each rewrite, "
          f"an answerability judge call for each that passed, a shared screen call for each that passed, and an animal role label "
          f"call for each accepted one. Retries within a call add more.")
    if share_records:
        print(f"\n----- rendered rewrite prompt for {share_records[0]['unique_prompt_id']} -----")
        print(render_rewrite_prompt(share_records[0], rewrite_strategy))
        print(f"\n----- rendered screen prompt for a placeholder rewrite -----\n{render_screen_prompt('<a rewritten prompt>')}")
    print(f"\nAfter success, one line is appended to {Path(corpus_folder) / LEDGER_FILE_NAME}. Nothing is created or run.")


def build_cli_call_functions(rewrite_claude_config_folder: Path | None):
    """(call_model, call_model_for_screen, call_model_for_rewrite) through the Claude Code adapter. Only the rewrite function
    sets the account folder."""
    from claude_code_cli_structured_reply_without_paid_api_fallback import call_claude_code_cli_for_structured_reply

    def call_model(model, prompt, json_schema):
        return call_claude_code_cli_for_structured_reply(model, prompt, json_schema)

    def call_model_for_screen(model, prompt, json_schema):
        return call_claude_code_cli_for_structured_reply(model, prompt, json_schema, thinking={"type": "disabled"})

    def call_model_for_rewrite(model, prompt, json_schema):
        return call_claude_code_cli_for_structured_reply(model, prompt, json_schema, claude_config_folder=rewrite_claude_config_folder)
    return call_model, call_model_for_screen, (call_model_for_rewrite if rewrite_claude_config_folder else call_model)


def main(argv=None, call_model=None, call_model_for_screen=None, call_model_for_rewrite=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--corpus-folder", type=Path, required=True)
    parser.add_argument("--resume-batch-folder", type=Path, default=None, help="finish a batch folder that has no ledger entry yet")
    parser.add_argument("--parallel-calls", type=int, default=PARALLEL_CALLS)
    parser.add_argument("--maximum-attempts-per-prompt", type=int, default=DEFAULT_MAXIMUM_ATTEMPTS_PER_PROMPT)
    parser.add_argument("--dry-run", action="store_true", help="print the plan and one rendered prompt; create nothing")
    parser.add_argument("--rewrite-strategy", choices=sorted(BASE_TEMPLATE_FILE_NAME_PER_STRATEGY), default=DEFAULT_REWRITE_STRATEGY,
                        help="rewrite strategy; a resumed batch must use the strategy it started with")
    parser.add_argument("--rewrite-calls-claude-config-folder", type=Path, default=None,
                        help="a Claude account's config folder (CLAUDE_CONFIG_DIR): only the rewrite calls use that account")
    arguments = parser.parse_args(argv)
    if arguments.rewrite_calls_claude_config_folder is not None and not arguments.rewrite_calls_claude_config_folder.is_dir():
        parser.error(f"--rewrite-calls-claude-config-folder {arguments.rewrite_calls_claude_config_folder} is not an existing folder")
    rewrite_claude_config_folder = (str(arguments.rewrite_calls_claude_config_folder.resolve())
                                    if arguments.rewrite_calls_claude_config_folder else None)
    if not 1 <= arguments.maximum_attempts_per_prompt <= LARGEST_MAXIMUM_ATTEMPTS_PER_PROMPT:
        parser.error(f"--maximum-attempts-per-prompt must be from 1 to {LARGEST_MAXIMUM_ATTEMPTS_PER_PROMPT}")
    corpus_folder = extended_length_path(arguments.corpus_folder.resolve())
    try:
        settings = read_control_settings(corpus_folder)
        share_records = read_verified_share_records(corpus_folder, settings)
        if arguments.dry_run:
            refuse_invalid_attempt_caps(share_records)
            print_plan(corpus_folder, share_records, settings, arguments.rewrite_strategy, arguments.maximum_attempts_per_prompt,
                       rewrite_claude_config_folder=rewrite_claude_config_folder)
            return 0
        if arguments.resume_batch_folder is not None:
            batch_folder = extended_length_path(arguments.resume_batch_folder.resolve())
            match = BATCH_FOLDER_PATTERN.match(batch_folder.name)
            if not match or not batch_folder.is_dir():
                parser.error(f"{batch_folder} is not a batch folder named batch_<NNN>_control_rewrite_share_<NNN>_<stamp>")
            batch_number = int(match.group(1))
            if batch_number in batch_numbers_in_ledger(corpus_folder / LEDGER_FILE_NAME):
                parser.error(f"batch {batch_number} is already in the ledger; nothing to resume")
        else:
            incomplete = incomplete_batch_folders(corpus_folder)
            if incomplete:
                print("Refusing to start a new batch: these batch folders have no ledger entry:", file=sys.stderr)
                for folder in incomplete:
                    print(f"  {remove_extended_length_prefixes_from_text(str(folder))}", file=sys.stderr)
                print("Resume one with --resume-batch-folder <folder>.", file=sys.stderr)
                return 1
            if read_ledger(corpus_folder / LEDGER_FILE_NAME):
                print("This share's batch is already in the ledger; nothing to run.", file=sys.stderr)
                return 1
            batch_number = next_batch_number(corpus_folder)
            batch_folder = corpus_folder / "batches" / single_attempt.batch_folder_name(
                batch_number, settings["share_number"], datetime.now().strftime(TIMESTAMP_FORMAT))
        if call_model is None:
            call_model, call_model_for_screen, call_model_for_rewrite = build_cli_call_functions(
                Path(rewrite_claude_config_folder) if rewrite_claude_config_folder else None)
        batch_folder.mkdir(parents=True, exist_ok=True)
        run_control_rewrite_with_filters_and_retries_batch(
            corpus_folder, batch_folder, batch_number, datetime.now(), call_model, call_model_for_screen,
            parallel_calls=arguments.parallel_calls, maximum_attempts_per_prompt=arguments.maximum_attempts_per_prompt,
            rewrite_strategy=arguments.rewrite_strategy, call_model_for_rewrite=call_model_for_rewrite,
            rewrite_claude_config_folder=rewrite_claude_config_folder)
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
