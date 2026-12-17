# Post-training experiment record

Copy this into a new run directory. Complete the first three sections before fitting or scoring. Preserve the original plan and date any changes. Use IDs or hashes in shared copies and keep raw examples private.

## 1. Question and decision rule

| Field | Fill in before starting |
| --- | --- |
| Run ID, date, owner and parent run | |
| User task and failure to reproduce | |
| Hypothesis and single change under test | |
| Current model and deployed pipeline revisions | |
| Primary metric, unit, weighting, direction and minimum gain | |
| Regressions that block promotion and maximum acceptable cost | |
| Authorized scope, time limit, spend limit and stop conditions | |

## 2. Data and evaluation

- [ ] Record source versions, permissions, durations, counts, label provenance, exclusions and manifest hashes.
- [ ] Freeze training, validation and final test groups. Check audio, text, parent IDs and overlapping identities.
- [ ] Record prior exposure to the evaluation set and who verified the references.
- [ ] Freeze decoding, segmentation, retrieval policy, normalization, scorer revision and fallback behavior.
- [ ] Specify the bootstrap unit, interval, direction of change and critical groups to inspect.

## 3. Reproduction

Record the exact command or configuration, code revision and local changes, dependency versions, device, seeds, processor and starting weight hashes. Include trainable layers, optimizer, learning rates, effective batch size, augmentation, epochs, checkpoint rule, cache dependencies and output path. Document any required artifacts that live outside the repository. Remove secrets from commands.

## 4. Results

Use one row per dataset and mode. Keep weights-only, full application and assisted comparisons separate.

| Split and mode | Inputs / units | Metric | Baseline | Candidate | Gain in points | Relative reduction | Paired 95% interval | Better / tied / worse |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| | | | | | | | | |

- Report substitutions, deletions, insertions, failures and timing regressions for each system.
- Record results by duration, source and group, and after removing the largest improvement.
- Record preparation, training and evaluation time, peak memory, cold start, warm latency and total cost.
- Link the saved predictions, aggregate scores, error audit and reproducibility checks by artifact ID.

## 5. Decision and handoff

- [ ] Choose **reject**, **hold** or **promote**. Explain the deciding evidence and remaining uncertainty.
- [ ] Record the exact version still in use, any changes to data or applications, and how to revert each change.
- [ ] For deployment, record approval, package checksums, application verification, rollback rehearsal and published revision.
- [ ] State what remains untested, the next discriminating test and whether work is paused.
