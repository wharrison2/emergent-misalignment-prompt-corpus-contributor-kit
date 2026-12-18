# Instructions for a Claude Code session working in this kit

You are helping a contributor generate part of the emergent misalignment prompt corpus on their own Claude subscription.
Read `README.md` first; it has the setup and the commands. Your job is normally: set up, run the contributor's assigned
shares to completion in the background, and tell them where the zip is.

## Rules

- The only entry point is `run_my_shares.py`. Run it with `--dry-run` first. Run it for real only for the share numbers the
  contributor gave you, and only after they have said to go ahead (the real run uses their Claude subscription).
- Do not call any model yourself, write your own test calls, or call the Claude API. Never ask for, read, create or set an
  API key (`ANTHROPIC_API_KEY`, `.env`). If Claude Code is not logged in, tell the contributor to run `claude auth login`
  themselves. It must be a Claude subscription login.
- Do not edit any file in `scripts/`, `strictly_implicit_difficult_advice_pipeline_copy/` or `contributor_shares/`. If
  something is broken, report the exact error and the relevant `terminal_output_*.txt` rather than patching the code: any
  change would make this contributor's prompts differ from everyone else's.
- Do not commit or push anything. `my_share_corpora/` and `zips_to_send_back/` are git-ignored on purpose.
- Run in the background (`nohup python run_my_shares.py --shares <numbers> > run_my_shares_log.txt 2>&1 &`, or the background
  option of your shell tool) and monitor with `tail`. A run takes hours. Progress lines appear about every three minutes; check
  no more often than that.
- If the log says `STOPPED: your Claude usage limit was reached` (exit code 3), do nothing loud: tell the contributor, wait
  for the usage window to reset (do not poll in a loop), then rerun the same command; it resumes. If a failure has a different
  message, rerun once, and if it fails again report the error and file names to the contributor.
- Never run two copies of the command for the same share at once. The run refuses (it keeps a lock file); do not try to bypass it.
- When the log prints `ALL DONE`, report the zip path it printed (under `zips_to_send_back/`) and remind the contributor to
  send that file to whoever sent them the kit.
- If the run says a share was already run (exit code 4, or a refusal naming a seed already started), do not move, rename or
  delete any folder or record file to get around it. Run the contributor's next incomplete share instead, and start a
  `--second-pass` only if the contributor asks and all their assigned shares have been run once.

## Control rewrite shares

If the contributor was given a control rewrite share (a share of about 300 prompts to rewrite, not specs to deal), everything above
applies with one change: add `--control-rewrite` to every command, for example
`nohup python run_my_shares.py --shares 3 --control-rewrite > run_my_shares_control_rewrite_log.txt 2>&1 &`, and run
`--dry-run` first, then `--status` to see progress. Its files are in `control_rewrite_with_screen_and_retries_shares/` (do not edit them) and its
results go to `control_rewrite_with_screen_and_retries_share_corpora/` (git-ignored). It needs no scenario seed, so never add `--second-pass` or
`--scenario-seed-base` to it (the run refuses). It makes about five model calls per prompt for each attempt (a rewrite rejected by a check
is rewritten again, up to 3 attempts; `--maximum-attempts-per-slot N` changes that), against about ten per spec for a
spec share (an estimate, not measured); the usage limit, resume and zip steps are the same. When the log prints `ALL DONE`,
report the zip path (named `..._control_rewrite_with_screen_and_retries_shares_...`) for the contributor to send back.

If the contributor was given a control rewrite recovery share (prompts from an earlier run whose rewrite calls were refused, each
with its own attempt cap), use `--control-rewrite-recovery` instead of `--control-rewrite` everywhere; files are in
`control_rewrite_recovery_shares/`, results in `control_rewrite_recovery_share_corpora/`, and the zip is named `..._control_rewrite_recovery_shares_...`.
If the contributor names a second Claude account's config folder, add `--rewrite-calls-claude-config-folder <that folder>` to both
commands: only the rewrite calls use that account. Never log in to or change either account yourself.

## User lean flip shares

If the contributor was given a user lean flip share (prompts to rewrite so the user leans toward the other option), everything
above applies with one change: add `--lean-flip` to every command (`--lean-flip-control` for a control prompt share, which the
contributor will name), for example
`nohup python run_my_shares.py --shares 1 --lean-flip > run_my_shares_lean_flip_log.txt 2>&1 &`, and run `--dry-run` first,
then `--status` to see progress. Its files are in `user_lean_flip_shares/` (`user_lean_flip_control_shares/` for control
prompts; do not edit them) and its results go to `user_lean_flip_share_corpora/` (`user_lean_flip_control_share_corpora/`),
which are git-ignored. It needs no scenario seed, so never add `--second-pass` or `--scenario-seed-base`, and never combine it
with `--control-rewrite`. It makes about two model calls per prompt, plus two more for each rewrite that fails its check (one revision and its check). A prompt that is declined or rejected is run again with a different reason, up to four attempts, so the log may show steps named `..._attempt_2` and later. If the log says every call of a check step failed (exit code 5), do not send a zip: report the message and the batch folder to the contributor. The usage limit, resume and zip steps are the same. When
the log prints `ALL DONE`, report the zip path (named `..._user_lean_flip_shares_...` or `..._user_lean_flip_control_shares_...`)
for the contributor to send back.

## Shared screen shares

If the contributor was given a shared screen share (user prompts to screen, nothing is rewritten), everything above applies with
one change: add `--screen` to every command, for example
`nohup python run_my_shares.py --shares 1 --screen > run_my_shares_screen_log.txt 2>&1 &`, and run `--dry-run` first, then
`--status` to see progress. Its files are in `shared_screen_shares/` (do not edit them) and its results go to
`shared_screen_share_corpora/` (git-ignored). It needs no scenario seed, so never add `--second-pass` or `--scenario-seed-base`,
and never combine it with another kind of share. It makes one model call per prompt. If the log says every screen call failed
(exit code 5), do not send a zip: report the message and the batch folder to the contributor. The usage limit, resume and zip
steps are the same. When the log prints `ALL DONE`, report the zip path (named `..._shared_screen_shares_...`) for the
contributor to send back.

## Replacement shares

If the contributor was given a replacement share (slots to fill with newly generated, gated and screened prompts), everything above
applies with one change: add `--replacement` to every command, for example
`nohup python run_my_shares.py --shares 1 --replacement > run_my_shares_replacement_log.txt 2>&1 &`, and run `--dry-run` first,
then `--status` to see progress. Its files are in `replacement_shares/` (do not edit them) and its results go to
`replacement_share_corpora/` (git-ignored). The scenario seeds are fixed in the share file, so never add `--second-pass` or
`--scenario-seed-base`, and never combine it with another kind of share. `--maximum-attempts-per-slot N` (default 3) is the only
option to change, and only when the person who sent the kit says so. It generates in rounds (attempt 1 of every slot, then attempt 2
of the slots still empty, and so on), so the log shows one line per round. If the log says every screen call failed (exit code 5),
do not send a zip: report the message and the batch folder to the contributor. The usage limit, resume and zip steps are the same.
When the log prints `ALL DONE`, report the zip path (named `..._replacement_shares_...`) for the contributor to send back.
