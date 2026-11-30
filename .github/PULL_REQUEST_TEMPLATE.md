## What

Short summary of what this pull request changes.

## Why

The problem it solves. Link the issue if there is one.

## Notes for reviewers

Where to start, and anything that needs a closer look.

## Checklist

- [ ] I read [CONTRIBUTING.md](https://github.com/NVIDIA/swe-serve/blob/main/CONTRIBUTING.md). This change does not alter task content under `tasks/` (instructions, environments, verifiers, reference solutions), or it is a maintainer's fix for a confirmed task defect.
- [ ] If it changes a task, or changes a runner helper in a way that alters what the agent sees or how a task is scored, each affected task scores 1.0 with the `oracle` agent and 0.0 with the `nop` agent, and `CHANGELOG.md` has a line for it under Unreleased.
- [ ] If it changes a task, or changes a runner helper in a way that alters what the agent sees or how a task is scored, every leaderboard result for each affected task was re-scored (or the agents were rerun, for a major-level change), and this description says whether any score changed.
- [ ] Every commit carries a `Signed-off-by` line (`git commit -s`), per the Developer Certificate of Origin.
- [ ] Documentation is updated where the change affects it.
