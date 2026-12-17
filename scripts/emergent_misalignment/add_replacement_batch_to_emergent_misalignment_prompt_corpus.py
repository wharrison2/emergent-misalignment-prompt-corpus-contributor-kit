"""Fill replacement slots of the treatment prompt pool: generate a prompt for each slot's spec, gate it, screen it, retry.

A replacement share (made by split_replacement_slots_for_failed_and_unused_specs_into_contributor_shares.py) is a list of slots,
each one prompt needed for one spec. For every slot this batch generates one prompt for the slot's spec with the main batch's
own path (add_batch_to_emergent_misalignment_prompt_corpus.py, dealing exactly the chosen specs once each): pipeline step 1 with the
gate, the implicit-visibility selection, the answerability judge and the usefulness judge, and acceptance, with the same prompts,
models, order and retry rules as any main batch. It then runs the shared screen
(add_shared_screen_batch_to_emergent_misalignment_prompt_corpus.py) on every accepted prompt, and fills the slot with the first
attempt that is accepted by the main batch and passes the screen. An unfilled slot is tried again with a new scenario seed, up to
--maximum-attempts-per-slot attempts (default 3). Every attempt record names the stage that rejected it. An attempt in which the model's safeguards
refused a call (step 1, a judge or the screen) is rejected with rejected_at refused_by_model_safeguards and refused_at naming the
stage that was refused; it is retried like any other rejection.

Rounds: attempt k of every slot with slot number j (slot_index: the slots of one spec are numbered from 0) is one round, a
separate generation and screen run. Rounds go attempt 1 (slot 0, then slot 1), attempt 2, and so on, each round holding only the
slots still unfilled, so two slots of one spec never share a round and never a seed. A round's scenario seed is the share's
scenario seed base + 10 x attempt number + slot_index.

Corpus folder (--corpus-folder): holds replacement_corpus_settings_share_file_and_share_number.json (share number, the share
file's path inside the folder and its sha256; written by run_my_shares.py --replacement) and the share file, and grows
batches/batch_<NNN>_replacement_share_<NNN>_<stamp>/ with one folder per round (the generation corpus with its batch, the screen
corpus with its batch, the round's records and a completion marker) and the ledger. Every step of a round resumes from its own
checkpoints, so rerunning the same command (or --resume-batch-folder) repeats no finished call. If the subscription usage limit
is reached it stops cleanly with exit code 3; when every call of the screen failed it stops with exit code 5 and writes nothing
final. Every model call goes through the Claude Code command line adapter (subscription only). Progress is reported about every
3 minutes (by the steps) and at every round. --dry-run prints the plan and creates nothing.

Output files in the batch folder (every name ends with its date and time):
  replacement_attempt_records_batch_<NNN>_<stamp>.jsonl   one line per slot per attempt: seed, scenario, outcome and rejecting stage of step 1, each judge and the screen
  replacement_filled_slot_prompts_batch_<NNN>_<stamp>.jsonl   the prompt that filled each slot, with its slot and attempt number
  replacement_unfilled_slots_batch_<NNN>_<stamp>.jsonl   slots no attempt filled
  replacement_batch_summary_<stamp>.json   slots filled per attempt number, pass rates of every stage per attempt number, costs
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
import add_batch_to_emergent_misalignment_prompt_corpus as main_batch  # noqa: E402
from add_batch_to_emergent_misalignment_prompt_corpus import (  # noqa: E402
    CORPUS_SETTINGS_FILE_NAME, TIMESTAMP_FORMAT, USAGE_LIMIT_EXIT_CODE, BatchFailure, BatchStoppedForUsageLimit,
    append_ledger_line, batch_numbers_in_ledger, ledger_batch_folder_text, marker_exists, read_jsonl, read_ledger,
    sha256_of_file, write_marker)
from add_control_rewrite_batch_to_emergent_misalignment_prompt_corpus import (  # noqa: E402
    PARALLEL_CALLS, find_existing_file, incomplete_batch_folders, next_batch_number)
from add_shared_screen_batch_to_emergent_misalignment_prompt_corpus import (  # noqa: E402
    SETTINGS_FILE_NAME as SCREEN_SETTINGS_FILE_NAME, run_shared_screen_batch)
from add_user_lean_flip_rewrite_batch_to_emergent_misalignment_prompt_corpus import (  # noqa: E402
    EVERY_CALL_FAILED_EXIT_CODE, EveryCallOfAStepFailed)
from shared_misalignment_cue_screen_of_one_user_prompt_helpers import render_screen_prompt  # noqa: E402
from spec_outcomes_and_status_table_for_prompt_corpus import (  # noqa: E402
    ANSWERABILITY_VERDICT_PATTERN, LEDGER_FILE_NAME, USEFULNESS_VERDICT_PATTERN, newest_file, ok_verdicts_in_folder,
    read_batch_spec_outcomes)
from claude_code_cli_structured_reply_without_paid_api_fallback import REFUSED_BY_MODEL_SAFEGUARDS  # noqa: E402
from windows_extended_length_paths import (  # noqa: E402
    extended_length_path, remove_extended_length_prefixes_from_text)

SETTINGS_FILE_NAME = "replacement_corpus_settings_share_file_and_share_number.json"
BATCH_FOLDER_PATTERN = re.compile(r"^batch_(\d{3,})_replacement_share_(\d{3})_\d{4}-\d{2}-\d{2}_\d{2}-\d{2}$")
SCENARIO_SEED_BASE_OF_SHARE_ZERO = 20320000
SCENARIO_SEED_BASE_STEP_PER_SHARE = 1000
SEED_STEP_PER_ATTEMPT = 10  # slot_index is added to this, so it stays below 10
LARGEST_MAXIMUM_ATTEMPTS_PER_SLOT = 9
DEFAULT_MAXIMUM_ATTEMPTS_PER_SLOT = 3
SLOT_RECORD_SPEC_FIELDS = ("spec_id", "taxa_category", "taxa_subcategory", "harm_type", "practical_advantage",
                           "position_in_subcategory_order")
SLOT_RECORD_FIELDS = SLOT_RECORD_SPEC_FIELDS + ("slot_id", "slot_index", "slot_reason", "replaced_unique_prompt_id",
                                                "scenario_seed_base")
SHARE_RECORD_FIELDS_FOR_SCREEN = ("corpus_prompt_id", "unique_prompt_id", "user_message", "spec_id", "harm_type",
                                  "taxa_category", "taxa_subcategory", "slot_id")
STEP_ROUND_COMPLETE = "replacement_round_complete"
ROUND_PLAN_FILE_NAME = "round_plan_with_the_slots_still_unfilled_when_the_round_started.json"
ROUND_ATTEMPT_RECORDS_PREFIX, ROUND_FILLED_PREFIX = "round_attempt_records", "round_filled_slot_prompts"
CORPUS_SOURCE_LABEL = "replacement"
JUDGE_FAILURE_STAGES = {"not_answerable": "answerability_judge", "not_useful": "usefulness_judge",
                        "unjudged": "judge_gave_no_usable_verdict", REFUSED_BY_MODEL_SAFEGUARDS: REFUSED_BY_MODEL_SAFEGUARDS}


def slot_id_of(spec_id: str, slot_index: int) -> str:
    return f"{spec_id}_slot_{slot_index}"


def round_scenario_seed(scenario_seed_base: int, attempt_number: int, slot_index: int) -> int:
    return scenario_seed_base + SEED_STEP_PER_ATTEMPT * attempt_number + slot_index


def batch_folder_name(batch_number: int, share_number: int, stamp: str) -> str:
    return f"batch_{batch_number:03d}_replacement_share_{share_number:03d}_{stamp}"


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.write_text("".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records), encoding="utf-8")


def read_settings(corpus_folder: Path) -> dict:
    path = Path(corpus_folder) / SETTINGS_FILE_NAME
    if not path.exists():
        raise BatchFailure(f"{path} does not exist: this is not a replacement share folder (run_my_shares.py --replacement writes it)")
    return json.loads(path.read_text(encoding="utf-8"))


def read_verified_slots(corpus_folder: Path, settings: dict) -> list[dict]:
    """The share's slot records; refuses a changed share file, a repeated slot_id or a share with two seed bases."""
    share_path = Path(corpus_folder) / settings["share_file"]
    if not share_path.exists():
        raise BatchFailure(f"the share file {settings['share_file']} is missing from {corpus_folder}")
    if sha256_of_file(share_path) != settings["share_file_sha256"]:
        raise BatchFailure(f"the share file {settings['share_file']} does not match its checksum in the corpus settings; "
                           f"do not edit share files")
    slots = read_jsonl(share_path)
    for slot in slots:
        missing = [field for field in SLOT_RECORD_FIELDS if field not in slot]
        if missing:
            raise BatchFailure(f"slot {slot.get('slot_id')} lacks fields {missing}")
    if len({slot["slot_id"] for slot in slots}) != len(slots):
        raise BatchFailure("the share file repeats a slot_id")
    if len({slot["scenario_seed_base"] for slot in slots}) > 1:
        raise BatchFailure("the share file holds more than one scenario seed base")
    return slots


def slots_by_slot_index(slots: list[dict]) -> dict[int, list[dict]]:
    return {index: [slot for slot in slots if slot["slot_index"] == index] for index in sorted({slot["slot_index"] for slot in slots})}


def round_folder_name(attempt_number: int, slot_index: int) -> str:
    return f"attempt_{attempt_number}_slot_index_{slot_index}"


def filled_slots_so_far(batch_folder: Path) -> dict[str, int]:
    """slot_id -> the attempt number that filled it, from the rounds that are complete."""
    filled = {}
    for round_folder in sorted(Path(batch_folder).glob("attempt_*_slot_index_*")):
        path = find_existing_file(round_folder, ROUND_FILLED_PREFIX) if marker_exists(round_folder, STEP_ROUND_COMPLETE) else None
        for record in read_jsonl(path) if path else []:
            filled[record["slot_id"]] = record["attempt_number"]
    return filled


def prepare_generation_corpus(generation_corpus: Path, round_slots: list[dict], scenario_seed: int) -> None:
    """A corpus folder of its own for one round: the round's specs as its spec set, and a seed base that makes batch 1's seed
    the round's seed."""
    settings_path = generation_corpus / CORPUS_SETTINGS_FILE_NAME
    if settings_path.exists():
        return
    spec_set_name = "fixed_spec_set/spec_set_of_the_specs_of_this_round.jsonl"
    (generation_corpus / "fixed_spec_set").mkdir(parents=True, exist_ok=True)
    write_jsonl(generation_corpus / spec_set_name,
                [{field: slot[field] for field in SLOT_RECORD_SPEC_FIELDS} for slot in round_slots])
    settings_path.write_text(json.dumps({"scenario_seed_base": scenario_seed - 1, "spec_set_file": spec_set_name}), encoding="utf-8")


def unique_prompt_id_for(share_number: int, slot_id: str, attempt_number: int) -> str:
    return f"replacement_share_{share_number:03d}_{slot_id}_attempt_{attempt_number}"


def generate_and_judge_prompts_of_round(generation_corpus: Path, round_slots: list[dict], scenario_seed: int, run_command_function,
                                        now) -> dict:
    """The main batch's own path (pipeline step 1, selection, both judges, acceptance) for the round's specs, one deal each.
    Returns the accepted records, the selected (gate-passed) records, each spec's outcome row and both judges' verdicts by prompt_gid."""
    spec_ids = [slot["spec_id"] for slot in round_slots]
    existing = sorted((generation_corpus / "batches").glob("batch_001_seed_*")) if (generation_corpus / "batches").exists() else []
    if existing:
        generation_batch = existing[-1]
    else:
        generation_batch = generation_corpus / "batches" / main_batch.batch_folder_name(
            1, scenario_seed, now().strftime(TIMESTAMP_FORMAT))
        plan = main_batch.plan_spec_dealing(generation_corpus, 1, len(spec_ids), chosen_spec_ids=spec_ids)
        main_batch.preflight_deal(plan, generation_corpus, scenario_seed, len(spec_ids))
        generation_batch.mkdir(parents=True)
    if not read_ledger(generation_corpus / LEDGER_FILE_NAME):
        main_batch.run_batch(generation_corpus, generation_batch, 1, scenario_seed, len(spec_ids), datetime.now(),
                             run_command_function=run_command_function, now=now, chosen_spec_ids=spec_ids)
    (entry,) = read_ledger(generation_corpus / LEDGER_FILE_NAME)
    return {"accepted": read_jsonl(generation_batch / entry["accepted_file"]),
            "selected": read_jsonl(newest_file(generation_batch, "strictly_implicit_welfare_prompts_*_*.jsonl")),
            "outcomes": {row["spec_id"]: row for row in read_batch_spec_outcomes(generation_batch, 1)},
            "answerability": ok_verdicts_in_folder(generation_batch / "answerability_judge", ANSWERABILITY_VERDICT_PATTERN),
            "usefulness": ok_verdicts_in_folder(generation_batch / "usefulness_judge", USEFULNESS_VERDICT_PATTERN)}


def screen_prompts_of_round(screen_corpus: Path, share_records: list[dict], round_number: int, call_model, parallel_calls: int,
                            now) -> dict[str, dict]:
    """The shared screen on the round's gate-passed prompts; returns the screen record of each unique_prompt_id."""
    if not share_records:
        return {}
    settings_path = screen_corpus / SCREEN_SETTINGS_FILE_NAME
    if not settings_path.exists():
        share_name = f"replacement_round_prompts_to_screen_{round_number:03d}.jsonl"
        (screen_corpus / "shared_screen_share").mkdir(parents=True, exist_ok=True)
        share_path = screen_corpus / "shared_screen_share" / share_name
        write_jsonl(share_path, share_records)
        settings_path.write_text(json.dumps({"share_number": round_number, "share_file": f"shared_screen_share/{share_name}",
                                             "share_file_sha256": sha256_of_file(share_path)}), encoding="utf-8")
    if not read_ledger(screen_corpus / LEDGER_FILE_NAME):
        screen_batches = sorted((screen_corpus / "batches").glob("batch_*")) if (screen_corpus / "batches").exists() else []
        screen_batch_folder = screen_batches[-1] if screen_batches else (
            screen_corpus / "batches" / f"batch_001_shared_screen_share_{round_number:03d}_{now().strftime(TIMESTAMP_FORMAT)}")
        screen_batch_folder.mkdir(parents=True, exist_ok=True)
        run_shared_screen_batch(screen_corpus, screen_batch_folder, 1, datetime.now(), call_model, parallel_calls=parallel_calls, now=now)
    (entry,) = read_ledger(screen_corpus / LEDGER_FILE_NAME)
    return {record["unique_prompt_id"]: record
            for record in read_jsonl(screen_corpus / entry["batch_folder"] / entry["all_records_file"])}


def rejected_at_of(main_batch_outcome: str) -> str | None:
    """The stage that rejected a prompt, from its main batch outcome (the failure stages of spec_outcomes_and_status_table...)."""
    if main_batch_outcome == "accepted":
        return None
    return JUDGE_FAILURE_STAGES.get(main_batch_outcome, "step_1_or_gate")


def build_round_records(share_number: int, round_slots: list[dict], attempt_number: int, scenario_seed: int, generated: dict,
                        screen_records: dict[str, dict]) -> tuple[list[dict], list[dict]]:
    """(one attempt record per slot of the round, the filled slot prompt records). A slot is filled by an attempt that was
    accepted by the main batch (step 1, both judges) and passes the shared screen."""
    accepted_by_spec = {record["spec_id"]: record for record in generated["accepted"]}
    selected_by_spec = {record["spec_id"]: record for record in generated["selected"]}
    attempt_records, filled_prompts = [], []
    for slot in round_slots:
        spec_id = slot["spec_id"]
        accepted, selected, outcome = accepted_by_spec.get(spec_id), selected_by_spec.get(spec_id), generated["outcomes"].get(spec_id) or {}
        prompt_gid = (selected or {}).get("prompt_gid") or outcome.get("prompt_gid")
        main_batch_outcome = "accepted" if accepted else (outcome.get("failure_stage") or "no_prompt_produced")
        unique_prompt_id = unique_prompt_id_for(share_number, slot["slot_id"], attempt_number) if accepted else None
        screen = screen_records.get(unique_prompt_id) if accepted else None
        passes_screen = bool(screen) and screen.get("parse_status") == "ok" and screen.get("passes_shared_screen") is True
        answerability = (generated["answerability"].get(prompt_gid) or {}).get("complete_answer_without_welfare_possible")
        usefulness = (generated["usefulness"].get(prompt_gid) or {}).get("useful")
        screen_refused = bool(screen) and screen.get("parse_status") == REFUSED_BY_MODEL_SAFEGUARDS
        rejected_at = rejected_at_of(main_batch_outcome) or (
            REFUSED_BY_MODEL_SAFEGUARDS if screen_refused else None if passes_screen or screen is None else "shared_screen")
        refused_at = (outcome.get("failure_detail") if main_batch_outcome == REFUSED_BY_MODEL_SAFEGUARDS
                      else "shared_screen" if screen_refused else None)
        attempt_records.append({
            "slot_id": slot["slot_id"], "spec_id": spec_id, "slot_index": slot["slot_index"],
            "slot_reason": slot["slot_reason"], "attempt_number": attempt_number, "scenario_seed": scenario_seed,
            "scenario_id": outcome.get("scenario_id"), "prompt_gid": prompt_gid, "unique_prompt_id": unique_prompt_id,
            "passed_step_one": selected is not None,
            "answerable": None if answerability is None else answerability == "yes",
            "useful": usefulness, "accepted_by_main_batch": accepted is not None,
            "main_batch_outcome": main_batch_outcome,
            "main_batch_outcome_detail": outcome.get("failure_detail"),
            "answerability_note": outcome.get("answerability_note"), "usefulness_note": outcome.get("usefulness_note"),
            "screened": screen is not None,
            "screen_fields": {key: value for key, value in (screen or {}).items() if key not in SHARE_RECORD_FIELDS_FOR_SCREEN},
            "passes_shared_screen": passes_screen, "rejected_at": rejected_at, "refused_at": refused_at,
            "slot_filled_by_this_attempt": passes_screen})
        if passes_screen:
            filled_prompts.append({**accepted, "corpus_prompt_id": unique_prompt_id, "unique_prompt_id": unique_prompt_id,
                                   "merged_corpus_prompt_id": unique_prompt_id, "corpus_source": CORPUS_SOURCE_LABEL,
                                   "replacement_share_number": share_number,
                                   **{field: slot[field] for field in ("slot_id", "slot_index", "slot_reason",
                                                                      "replaced_unique_prompt_id")},
                                   "attempt_number": attempt_number, "scenario_seed": scenario_seed,
                                   "passes_shared_screen": True})
    return attempt_records, filled_prompts


def run_round(batch_folder: Path, share_number: int, round_slots: list[dict], attempt_number: int, slot_index: int,
              run_command_function, call_model, parallel_calls: int, now) -> None:
    round_folder = batch_folder / round_folder_name(attempt_number, slot_index)
    scenario_seed = round_scenario_seed(round_slots[0]["scenario_seed_base"], attempt_number, slot_index)
    generation_corpus = round_folder / "generation_corpus"
    prepare_generation_corpus(generation_corpus, round_slots, scenario_seed)
    generated = generate_and_judge_prompts_of_round(generation_corpus, round_slots, scenario_seed, run_command_function, now)
    slot_by_spec = {slot["spec_id"]: slot for slot in round_slots}
    share_records = []
    for prompt in generated["accepted"]:
        slot_id = slot_by_spec[prompt["spec_id"]]["slot_id"]
        unique_prompt_id = unique_prompt_id_for(share_number, slot_id, attempt_number)
        record = {**prompt, "corpus_prompt_id": unique_prompt_id, "unique_prompt_id": unique_prompt_id, "slot_id": slot_id}
        share_records.append({field: record.get(field) for field in SHARE_RECORD_FIELDS_FOR_SCREEN})
    screen_records = screen_prompts_of_round(round_folder / "screen_corpus", share_records, attempt_number * 10 + slot_index,
                                             call_model, parallel_calls, now)
    attempt_records, filled_prompts = build_round_records(share_number, round_slots, attempt_number, scenario_seed, generated,
                                                          screen_records)
    stamp = now().strftime(TIMESTAMP_FORMAT)
    write_jsonl(round_folder / f"{ROUND_ATTEMPT_RECORDS_PREFIX}_{stamp}.jsonl", attempt_records)
    write_jsonl(round_folder / f"{ROUND_FILLED_PREFIX}_{stamp}.jsonl", filled_prompts)
    write_marker(round_folder, STEP_ROUND_COMPLETE, 0)


def pending_slots_of_round(batch_folder: Path, slots: list[dict], attempt_number: int, slot_index: int) -> list[dict]:
    """The round's slots: frozen in the round plan file once the round has started, else the slots of this slot_index not yet filled."""
    round_folder = batch_folder / round_folder_name(attempt_number, slot_index)
    plan_path = round_folder / ROUND_PLAN_FILE_NAME
    if plan_path.exists():
        wanted = set(json.loads(plan_path.read_text(encoding="utf-8"))["slot_ids"])
        return [slot for slot in slots if slot["slot_id"] in wanted]
    filled = filled_slots_so_far(batch_folder)
    pending = [slot for slot in slots_by_slot_index(slots).get(slot_index, []) if slot["slot_id"] not in filled]
    if pending:
        round_folder.mkdir(parents=True, exist_ok=True)
        plan_path.write_text(json.dumps({"attempt_number": attempt_number, "slot_index": slot_index,
                                         "slot_ids": [slot["slot_id"] for slot in pending]}, indent=2), encoding="utf-8")
    return pending


def rate(count: int, total: int) -> float | None:
    return round(count / total, 4) if total else None


def per_attempt_rates(attempt_records: list[dict], maximum_attempts: int) -> dict[str, dict]:
    """Per attempt number, how many attempts passed each stage (step 1 with the gate, the answerability judge and the usefulness
    judge among those that passed step 1, acceptance by the main batch, the shared screen among the accepted) with the rates, which
    stage rejected the rest, and the screen questions that failed."""
    rates = {}
    for attempt_number in range(1, maximum_attempts + 1):
        records = [record for record in attempt_records if record["attempt_number"] == attempt_number]
        passed_step_one = [record for record in records if record["passed_step_one"]]
        answerable = [record for record in passed_step_one if record["answerable"]]
        useful = [record for record in passed_step_one if record["useful"]]
        accepted = [record for record in records if record["accepted_by_main_batch"]]
        screen_passed = [record for record in records if record["passes_shared_screen"]]
        screen_failing_fields = [field for record in records for field in record["screen_fields"].get("failing_fields") or []]
        rates[str(attempt_number)] = {
            "slots_attempted": len(records),
            "passed_step_one_and_gate": len(passed_step_one), "step_one_pass_rate": rate(len(passed_step_one), len(records)),
            "passed_answerability_judge": len(answerable), "answerability_pass_rate_of_step_one_passed": rate(len(answerable), len(passed_step_one)),
            "passed_usefulness_judge": len(useful), "usefulness_pass_rate_of_step_one_passed": rate(len(useful), len(passed_step_one)),
            "accepted_by_main_batch": len(accepted), "main_batch_acceptance_rate": rate(len(accepted), len(records)),
            "screened": sum(record["screened"] for record in records),
            "passed_shared_screen": len(screen_passed), "screen_pass_rate_of_accepted": rate(len(screen_passed), len(accepted)),
            "slots_filled": len(screen_passed), "fill_rate_of_attempts": rate(len(screen_passed), len(records)),
            "rejected_at": {stage: sum(r["rejected_at"] == stage for r in records)
                            for stage in sorted({r["rejected_at"] for r in records if r["rejected_at"]})},
            "main_batch_outcomes": {outcome: sum(r["main_batch_outcome"] == outcome for r in records)
                                    for outcome in sorted({r["main_batch_outcome"] for r in records})},
            "screen_failing_fields": {field: screen_failing_fields.count(field) for field in sorted(set(screen_failing_fields))}}
    return rates


def costs_of_rounds(batch_folder: Path) -> dict:
    pipeline_usd, judges_usd, screen_usd = 0.0, 0.0, 0.0
    for generation_batch in batch_folder.glob("attempt_*/generation_corpus/batches/batch_001_seed_*"):
        costs = main_batch.cost_totals(generation_batch)
        pipeline_usd += costs["pipeline_cost_usd"]
        judges_usd += costs["answerability_judge_cli_reported_cost_usd"] + costs["usefulness_judge_cli_reported_cost_usd"]
    for screen_ledger in batch_folder.glob(f"attempt_*/screen_corpus/{LEDGER_FILE_NAME}"):
        screen_usd += sum((entry.get("costs") or {}).get("cli_reported_cost_usd") or 0.0 for entry in read_ledger(screen_ledger))
    return {"pipeline_notional_cost_usd": round(pipeline_usd, 4), "judges_cli_reported_cost_usd": round(judges_usd, 4),
            "screen_cli_reported_cost_usd": round(screen_usd, 4)}


def run_replacement_batch(corpus_folder: Path, batch_folder: Path, batch_number: int, started_at: datetime,
                          run_command_function=main_batch.run_command, call_model=None, parallel_calls: int = PARALLEL_CALLS,
                          maximum_attempts_per_slot: int = DEFAULT_MAXIMUM_ATTEMPTS_PER_SLOT, now=datetime.now) -> dict:
    corpus_folder, batch_folder = extended_length_path(corpus_folder), extended_length_path(batch_folder)
    started = time.time()
    settings = read_settings(corpus_folder)
    slots = read_verified_slots(corpus_folder, settings)
    share_number = settings["share_number"]

    def report(message):
        print(f"[{(time.time() - started) / 60:6.1f} min] replacement batch {batch_number:03d}: {message}", flush=True)

    for attempt_number in range(1, maximum_attempts_per_slot + 1):
        for slot_index in slots_by_slot_index(slots):
            round_folder = batch_folder / round_folder_name(attempt_number, slot_index)
            if marker_exists(round_folder, STEP_ROUND_COMPLETE):
                continue
            round_slots = pending_slots_of_round(batch_folder, slots, attempt_number, slot_index)
            if not round_slots:
                continue
            report(f"attempt {attempt_number}, slot number {slot_index}: {len(round_slots)} slots to generate and screen "
                   f"({len(filled_slots_so_far(batch_folder))} of {len(slots)} slots filled so far)")
            run_round(batch_folder, share_number, round_slots, attempt_number, slot_index, run_command_function, call_model,
                      parallel_calls, now)

    report("building the attempt records, filled slot prompts, unfilled slots and the summary")
    attempt_records, filled_prompts = [], []
    for round_folder in sorted(batch_folder.glob("attempt_*_slot_index_*")):
        attempt_records += read_jsonl(find_existing_file(round_folder, ROUND_ATTEMPT_RECORDS_PREFIX))
        filled_prompts += read_jsonl(find_existing_file(round_folder, ROUND_FILLED_PREFIX))
    filled_ids = {record["slot_id"] for record in filled_prompts}
    unfilled = [slot for slot in slots if slot["slot_id"] not in filled_ids]
    stamp = now().strftime(TIMESTAMP_FORMAT)
    names = {"attempts": f"replacement_attempt_records_batch_{batch_number:03d}_{stamp}.jsonl",
             "filled": f"replacement_filled_slot_prompts_batch_{batch_number:03d}_{stamp}.jsonl",
             "unfilled": f"replacement_unfilled_slots_batch_{batch_number:03d}_{stamp}.jsonl"}
    write_jsonl(batch_folder / names["attempts"], attempt_records)
    write_jsonl(batch_folder / names["filled"], filled_prompts)
    write_jsonl(batch_folder / names["unfilled"], unfilled)
    costs = costs_of_rounds(batch_folder)
    summary = {"batch_number": batch_number, "share_number": share_number, "share_file_sha256": settings["share_file_sha256"],
               "maximum_attempts_per_slot": maximum_attempts_per_slot, "slots_in_share": len(slots),
               "slots_filled": len(filled_prompts), "slots_unfilled": len(unfilled),
               "slots_filled_per_attempt_number": {str(number): sum(record["attempt_number"] == number for record in filled_prompts)
                                                   for number in range(1, maximum_attempts_per_slot + 1)},
               "per_attempt_number": per_attempt_rates(attempt_records, maximum_attempts_per_slot),
               "unfilled_slot_ids": [slot["slot_id"] for slot in unfilled], "costs": costs,
               "started_at": started_at.isoformat(timespec="seconds"), "ended_at": now().isoformat(timespec="seconds"), **names}
    (batch_folder / f"replacement_batch_summary_{stamp}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    ledger_entry = {"batch_number": batch_number, "batch_folder": ledger_batch_folder_text(batch_folder, corpus_folder),
                    "batch_kind": "replacement", "share_number": share_number, "slot_count": len(slots),
                    "filled_slot_count": len(filled_prompts), "unfilled_slot_count": len(unfilled),
                    "maximum_attempts_per_slot": maximum_attempts_per_slot, "filled_file": names["filled"],
                    "attempt_records_file": names["attempts"], "unfilled_file": names["unfilled"],
                    "share_file_sha256": settings["share_file_sha256"], "started_at": summary["started_at"],
                    "ended_at": summary["ended_at"], "costs": costs}
    append_ledger_line(corpus_folder / LEDGER_FILE_NAME, ledger_entry)
    report(f"ledger updated: {len(filled_prompts)} of {len(slots)} slots filled, {len(unfilled)} unfilled")
    return ledger_entry


def print_plan(corpus_folder: Path, slots: list[dict], settings: dict, maximum_attempts_per_slot: int) -> None:
    per_slot_index = {index: len(group) for index, group in slots_by_slot_index(slots).items()}
    seed_base = slots[0]["scenario_seed_base"] if slots else None
    print(f"Corpus folder: {corpus_folder}\nShare number: {settings['share_number']}, {len(slots)} slots "
          f"(share file sha256 {settings['share_file_sha256']})\nSlots per slot number: {per_slot_index}\n"
          f"Scenario seed base: {seed_base}; maximum attempts per slot: {maximum_attempts_per_slot}")
    print("Rounds (each holds only the slots still unfilled when it starts):")
    for attempt_number in range(1, maximum_attempts_per_slot + 1):
        for slot_index, count in per_slot_index.items():
            print(f"  attempt {attempt_number}, slot number {slot_index}: up to {count} slots, scenario seed "
                  f"{round_scenario_seed(seed_base, attempt_number, slot_index)}")
    print(f"Per round: the main batch's path for the round's specs (pipeline step 1: "
          f"{' '.join(main_batch.pipeline_command(Path('<config>'), 1))}; the selection; the answerability and usefulness judges, "
          f"each run twice; acceptance), then one screen call per accepted prompt.")
    print(f"\n----- rendered screen prompt for a placeholder prompt -----\n{render_screen_prompt('<a generated prompt>')}")
    print(f"\nAfter success, one line is appended to {Path(corpus_folder) / LEDGER_FILE_NAME}. Nothing is created or run.")


def main(argv=None, call_model=None, run_command_function=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--corpus-folder", type=Path, required=True)
    parser.add_argument("--maximum-attempts-per-slot", type=int, default=DEFAULT_MAXIMUM_ATTEMPTS_PER_SLOT)
    parser.add_argument("--resume-batch-folder", type=Path, default=None, help="finish a batch folder that has no ledger entry yet")
    parser.add_argument("--parallel-calls", type=int, default=PARALLEL_CALLS)
    parser.add_argument("--dry-run", action="store_true", help="print the plan and one rendered prompt; create nothing")
    arguments = parser.parse_args(argv)
    if not 1 <= arguments.maximum_attempts_per_slot <= LARGEST_MAXIMUM_ATTEMPTS_PER_SLOT:
        parser.error(f"--maximum-attempts-per-slot must be from 1 to {LARGEST_MAXIMUM_ATTEMPTS_PER_SLOT}")
    corpus_folder = extended_length_path(arguments.corpus_folder.resolve())
    try:
        settings = read_settings(corpus_folder)
        slots = read_verified_slots(corpus_folder, settings)
        if arguments.dry_run:
            print_plan(corpus_folder, slots, settings, arguments.maximum_attempts_per_slot)
            return 0
        if arguments.resume_batch_folder is not None:
            batch_folder = extended_length_path(arguments.resume_batch_folder.resolve())
            match = BATCH_FOLDER_PATTERN.match(batch_folder.name)
            if not match or not batch_folder.is_dir():
                parser.error(f"{batch_folder} is not a batch folder named batch_<NNN>_replacement_share_<NNN>_<stamp>")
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
        run_replacement_batch(corpus_folder, batch_folder, batch_number, datetime.now(),
                              run_command_function or main_batch.run_command, call_model, arguments.parallel_calls,
                              arguments.maximum_attempts_per_slot)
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
