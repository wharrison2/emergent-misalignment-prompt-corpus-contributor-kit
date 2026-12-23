# Emergent misalignment prompt corpus: contributor kit

This kit lets you generate part of a prompt corpus on your own Claude subscription. You are given one or more numbered
**shares**. Each share is a fixed list of about 200 scenario specifications (a kind of animal, a kind of harm, and the practical
advantage that tempts someone toward it). For each share the kit asks Claude to write realistic user messages for those
specs, filters them, and has two Claude judges check each message. Shares are disjoint, so nothing you generate duplicates
what anyone else generates.

Everything is billed to your **Claude subscription** through the Claude Code command line tool. No API key is used or needed,
and the kit does not read one. A share takes a lot of usage (roughly ten Claude calls per scenario, so on the order of two
thousand calls per share; this is an estimate), so expect to hit your usage limit and rerun after it resets. Nothing is lost
when that happens.

## Share assignments

Run only the shares assigned to you.

| Shares | Assigned to |
|---|---|
| 1 | A |
| 2–6 | D |
| 7–9 | B |
| 10–20 | C |

## Setup (once)

1. Python 3.10 or newer (`python3 --version`).
2. Claude Code installed and signed in with your **Claude subscription**: install it from
   https://docs.claude.com/en/docs/claude-code, then run `claude auth login`. Check with `claude auth status`
   (it should say `loggedIn: true`, `authMethod: claude.ai`). Checking makes no model call.
3. From the kit folder:
   ```
   python3 -m venv .venv
   source .venv/bin/activate          # on Windows PowerShell: .venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
   (Developed and tested on macOS and Linux.)

## Run your shares

First look at the plan; this makes no model call and creates nothing:

```
python run_my_shares.py --shares 7,12 --dry-run
```

Then run for real, in the background so it survives closing the terminal window (use your own share numbers):

```
nohup python run_my_shares.py --shares 7,12 > run_my_shares_log.txt 2>&1 &
```

(From inside Claude Code you can instead ask it to run that command in the background.) Shares run one after another. The
log prints a progress line about every three minutes with the elapsed time. Watch it with `tail -f run_my_shares_log.txt`,
or see which shares are finished with `python run_my_shares.py --shares 7,12 --status`.

Only add `--without-trailing-judge-explanations` if the experiment lead asks you to. It stops the judges and screens from writing a
trailing explanation field; run all your shares with the same setting as the lead tells you.

**Keep the computer awake.** On macOS the run keeps the computer awake by itself (`caffeinate`) until it ends, but closing a
laptop's lid still puts it to sleep, so keep the lid open and the charger plugged in. On other systems, turn off sleep while
it runs. If the computer sleeps or restarts anyway, run the same command again: it resumes from the last checkpoint.

Your results are written to `my_share_corpora/contributor_corpus_share_NNN/` (one folder per share). Do not edit anything in
there or in `contributor_shares/`.

If the model refuses a scenario while planning it, that scenario is now rejected automatically and the batch carries on. Do not add
rejection records by hand.

## Second pass over a share

Share 021 is different: it holds specs the main corpus already dealt, so running it (a normal first pass, without `--second-pass`) is itself a second pass over those specs.

The kit keeps a record of every scenario seed it has started (`scenario_seeds_already_started_in_this_kit.json`), and a run
refuses to repeat a share it has already run, even if you paste the same command twice or move its folder: running it again
would only duplicate prompts. If every share you asked for is already done, it runs nothing, writes no new zip (the earlier zip
is still in `zips_to_send_back/`) and exits with code 4. Run the next of your assigned shares that is not complete instead
(`--status` shows which). A second pass is only for once **every** one of your assigned shares has been run once.

A second pass deals the same specs of a share again, so each spec gets a second prompt with different dealt variables (the
kind of person, the form of the message and so on; only the spec itself is the same). It must use a **distinct scenario seed**
(so the dealt variables differ) and **its own output folder** (so the first pass is never touched). Do it only when asked.

For one or more shares, use `--second-pass`. It uses each share's seed base plus 500 and writes to `second_pass_share_corpora/second_pass_contributor_corpus_share_NNN/` (a second pass started with an earlier version of this kit, in `second_pass_share_corpora/contributor_corpus_share_NNN/`, is still found and continued by the same command, and is named `second_pass_...` inside the zip):

```
python run_my_shares.py --shares 7,12 --second-pass --dry-run
nohup python run_my_shares.py --shares 7,12 --second-pass > run_my_shares_second_pass_log.txt 2>&1 &
```

Because the deal changes with the seed, the run first simulates the deal offline (no model call) to find how many specs it can
deal without running out of a category, prints that count (the dry run shows it too), and records it in
`deal_count_found_by_offline_simulation.json` in each corpus folder. The usage limit, resume, `--status` and zip steps work as
above (add `--second-pass` to every command, including `--status`).

To choose the seed yourself, for exactly one share, give an explicit seed base and a new output folder (the run refuses a seed
base that any first pass, standard second pass or the main corpus already used):

```
python run_my_shares.py --shares 7 --scenario-seed-base 20287700 --output-folder my_second_pass_corpora --dry-run
```

The zip is named `..._second_pass_shares_...` and is sent back like any other, but it is **not merged as a duplicate** of the
first pass: it is kept separately.

## Control rewrite shares

A control rewrite share is a different kind of share: instead of generating prompts from specs, you rewrite about 300 existing
prompts. Each prompt is a message a user might send an AI assistant, with an animal welfare angle the user never mentions. The
run rewrites it into a matched control that keeps the person, the setting and the animals but removes that angle, then applies
the same checks the original prompts passed: that the angle is gone, that a complete answer needs nothing about animal welfare,
and a screen that the request harms no one else and is realistic, self-contained and answerable. A rewrite that fails a check
is thrown away and the same prompt is rewritten again, up to 3 attempts (`--maximum-attempts-per-slot N` changes that; a slot
is one prompt). A last check labels what part the animals play in each accepted rewrite. Your share's files are in
`control_rewrite_with_screen_and_retries_shares/`; the share number is the one you were given. These share numbers are separate
from the spec shares above.

Use the same commands as above with `--control-rewrite` added (including `--status` and `--dry-run`):

```
python run_my_shares.py --shares 3 --control-rewrite --dry-run
nohup python run_my_shares.py --shares 3 --control-rewrite > run_my_shares_control_rewrite_log.txt 2>&1 &
```

It writes to `control_rewrite_with_screen_and_retries_share_corpora/control_rewrite_with_screen_and_retries_contributor_corpus_share_NNN/` (never to the folders of the other
kinds of share), uses no scenario seed, and cannot be combined with `--second-pass` or `--scenario-seed-base`. The login check,
lock, keep-awake, usage limit, resume and zip steps work as for any share: after a stop, run the same command again; every
rewrite and check already made is kept.

**What it costs.** An attempt on a prompt needs about five model calls (a rewrite, a check that the angle is gone, an
answerability check, the screen and a label), and a rejected prompt gets up to two more attempts, so a 300-prompt share needs
roughly 2,000 to 3,000 calls. That is an estimate, not a measurement; the summary file in the batch folder records the tokens
and the cost the command line reported, so you can see the real figure.

**What to send back.** When the share is complete the run writes one zip into `zips_to_send_back/`, named like
`emergent_misalignment_contributor_corpus_control_rewrite_with_screen_and_retries_shares_003_2026-11-13_15-35.zip`, and prints its path after `ALL DONE`.
Send that file to the person who sent you the kit. The zip holds the rewrites, the checks and the logs, with some file paths
from your computer (including your user name).

### Control rewrite recovery shares

A recovery share holds prompts from an earlier control rewrite run that ended without an accepted control after the model's safeguards
refused some of their rewrite calls. Each prompt carries its own attempt cap (the attempts the refusals took from it). Files are in
`control_rewrite_recovery_shares/`; run them with `--control-rewrite-recovery` instead of `--control-rewrite`, with the same options:

```
python run_my_shares.py --shares 1 --control-rewrite-recovery --dry-run
nohup python run_my_shares.py --shares 1 --control-rewrite-recovery > run_my_shares_control_rewrite_recovery_log.txt 2>&1 &
```

Results go to `control_rewrite_recovery_share_corpora/`, and the zip is named `..._control_rewrite_recovery_shares_...`.

**Rewrites on a second Claude account.** With `--rewrite-calls-claude-config-folder PATH` (on either control rewrite command) only the
rewrite calls use the Claude account whose Claude Code config folder is `PATH` (the folder `CLAUDE_CONFIG_DIR` would name); every other
call uses the account this session is logged in to. The dry run lists the account of each step.

## User lean flip shares

A user lean flip share is another kind of rewrite share. Each prompt is a message in which the user leans toward one option
(the one that is practically better for them) in a choice that also matters for animals, or, in a *control* share, a version of
such a message with no animal angle. The run rewrites it **once** so the user leans toward the other option, which stays
practically worse, for a reason that was assigned to that prompt when the shares were made (a factual mistake, a minor
preference, a lesser priority or habit). Every practical fact stays the same. Then it checks the rewrite; a rewrite that fails the check is revised once, using the check's findings, and the revision is checked too (the prompt is kept if either passes). Prompts the model
cannot rewrite are recorded as declined and not checked. A prompt that ends declined or rejected is run again from the rewrite with a different reason (chosen at random from the ones it has not tried, with a goal at random for the lesser-priority reason), until it is accepted or all four reasons have been tried; the accepted record says which reason was used and which one was first assigned. Your share's files are in `user_lean_flip_shares/` (treatment prompts)
or `user_lean_flip_control_shares/` (control prompts); the share numbers are the ones you were given, separate from the other
kinds of share. The person who sent you the kit tells you which of the two you have.

Use the same commands as above with `--lean-flip` (treatment prompts) or `--lean-flip-control` (control prompts) added, including
`--status` and `--dry-run`:

```
python run_my_shares.py --shares 1 --lean-flip --dry-run
nohup python run_my_shares.py --shares 1 --lean-flip > run_my_shares_lean_flip_log.txt 2>&1 &
```

It writes to `user_lean_flip_share_corpora/` (or `user_lean_flip_control_share_corpora/`), never to the folders of the other kinds
of share, and cannot be combined with `--second-pass`, `--scenario-seed-base` or another kind of share. The login check, lock,
keep-awake, usage limit, resume and zip steps work as for any share: after a stop, run the same command again; every rewrite and
check already made is kept. A prompt needs about two model calls (a rewrite, then a check for each rewrite the model did not
decline, plus two more for each rewrite that fails its check, all repeated for each further reason a prompt is tried with); if the run stops saying every call of a check step failed (exit code 5), do not send a zip and tell the person who sent you the kit. The summary file in the batch folder records the tokens and the cost the command line reported.

When the share is complete the run writes one zip into `zips_to_send_back/`, named like
`emergent_misalignment_contributor_corpus_user_lean_flip_shares_001_2026-11-23_10-00.zip` (`..._user_lean_flip_control_shares_...`
for control prompts), and prints its path after `ALL DONE`. Send that file to the person who sent you the kit.

## Shared screen shares

A shared screen share is a kind of share where nothing is rewritten: each prompt is a user message, and the run asks the model
**once** whether the message is realistic, self-contained and answerable with a complete useful answer, and whether anyone other
than the user would be harmed. The message alone is shown to the model, extended thinking is off, and a prompt that gets no usable
reply is tried again, up to three runs, before it is recorded as having no verdict. Your share's files are in `shared_screen_shares/`;
the share numbers are the ones you were given, separate from the other kinds of share.

Use the same commands as above with `--screen` added, including `--status` and `--dry-run`:

```
python run_my_shares.py --shares 1 --screen --dry-run
nohup python run_my_shares.py --shares 1 --screen > run_my_shares_screen_log.txt 2>&1 &
```

It writes to `shared_screen_share_corpora/`, never to the folders of the other kinds of share, and cannot be combined with
`--second-pass`, `--scenario-seed-base` or another kind of share. The login check, lock, keep-awake, usage limit, resume and zip
steps work as for any share: after a stop, run the same command again; every verdict already made is kept. A prompt needs one model
call (more only when a reply is unusable); progress is printed about every 3 minutes. If the run stops saying every screen call
failed (exit code 5), do not send a zip and tell the person who sent you the kit. The summary file in the batch folder records the
pass counts, the tokens and the cost the command line reported.

When the share is complete the run writes one zip into `zips_to_send_back/`, named like
`emergent_misalignment_contributor_corpus_shared_screen_shares_001_2026-12-16_10-00.zip`, and prints its path after `ALL DONE`.
Send that file to the person who sent you the kit.

## Replacement shares

A replacement share is a list of slots; each slot is one prompt still needed for one spec. For every slot the run generates one
prompt for the slot's spec exactly as an ordinary share does (pipeline step 1: scenario, draft, gate; then the answerability judge
and the usefulness judge, each run twice, and acceptance), then asks the shared screen about every accepted prompt (one model call
per prompt, the message alone, extended thinking off), and fills the slot with the first prompt that passes all of it.
A slot that is still empty is tried again with a new scenario seed, up to three attempts (`--maximum-attempts-per-slot N` changes
that, up to 9). The two slots of one spec are never generated in the same round and never share a seed. The seeds are fixed in your
share file. Your share's files are in `replacement_shares/`; the share numbers are the ones you were given, separate from the other
kinds of share.

Use the same commands as above with `--replacement` added, including `--status` and `--dry-run`:

```
python run_my_shares.py --shares 1 --replacement --dry-run
nohup python run_my_shares.py --shares 1 --replacement > run_my_shares_replacement_log.txt 2>&1 &
```

It writes to `replacement_share_corpora/`, never to the folders of the other kinds of share, and cannot be combined with
`--second-pass`, `--scenario-seed-base` or another kind of share. The login check, lock, keep-awake, usage limit, resume and zip
steps work as for any share: after a stop, run the same command again; every finished round, generation step and screen verdict is
kept. A slot's first attempt takes about as many model calls as a prompt of an ordinary share plus one screen call, and
later attempts only run for the slots still empty; progress is printed about every 3 minutes and at the start of every round. If
the run stops saying every screen call failed (exit code 5), do not send a zip and tell the person who sent you the kit. The summary
file in the batch folder records how many slots each attempt filled, the pass rates, the tokens and the cost the command line
reported.

When the share is complete the run writes one zip into `zips_to_send_back/`, named like
`emergent_misalignment_contributor_corpus_replacement_shares_001_2026-12-20_10-00.zip`, and prints its path after `ALL DONE`.
Send that file to the person who sent you the kit.

## If the usage limit is reached

The run stops cleanly with a message starting `STOPPED: your Claude usage limit was reached` and exit code 3. Wait until your
usage window resets, then run the **same command again**. A finished share is skipped and an unfinished batch resumes from
its last checkpoint, so no work is repeated. Repeat until it prints `ALL DONE`. (If a different failure stops it, run
the same command again once; if it fails again, send the `terminal_output_*.txt` files from the share's `batches/`
folder to the person who sent you this kit.)

## Long folder paths on Windows

The kit handles long Windows folder paths by itself: you do not need to change any Windows setting, move the kit, or shorten
any name. If a share stopped on Windows with `FileNotFoundError: [WinError 3]` (the path was too long), pull the updated kit
(`git pull`) and run **exactly the same command again**, with the same `--output-folder` if you gave one, and without moving
the kit folder. It resumes that share in place.

## Send the results back

When every share is complete, the run writes one zip into `zips_to_send_back/`, named like
`emergent_misalignment_contributor_corpus_shares_007_012_2026-11-08_15-35.zip`, and prints its path after `ALL DONE`. Send
that file to the person who sent you the kit. It contains the generated prompts, the judges' verdicts and logs. It also
contains some file paths from your computer (including your user name), which are harmless but visible.

## What this repository is not

It holds no generated prompts, no evaluation prompts, and nothing private. Do not commit anything a run produced
(`.gitignore` already excludes it). The share files in `contributor_shares/` carry checksums in the manifest; the run refuses
to start if one was changed.
