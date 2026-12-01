## What

Short summary of what this pull request changes.

## Why

The problem it solves. Link the issue if there is one.

## Notes for reviewers

Where to start, and anything that needs a closer look.

## Checklist

- [ ] I read [CONTRIBUTING.md](https://github.com/NVIDIA/swe-serve/blob/main/CONTRIBUTING.md). This change does not alter task content under `tasks/` (instructions, environments, verifiers, reference solutions), or it is a maintainer's fix for a confirmed task defect.
- [ ] If it changes a task or a runner helper, `CHANGELOG.md` has a line for the change under Unreleased.
- [ ] If it changes a task, or changes a runner helper in a way that can affect task preparation, startup, execution, or scoring, this description names the affected tasks and, for a helper change, says why the others are not affected. Each affected task scores 1.0 with the `oracle` agent and 0.0 with the `nop` agent. The maintainers did the applicable leaderboard re-score for each affected task (or reran the agents, for a major change), and this description says whether any score changed.
- [ ] If it is a runner-helper change that cannot affect execution or results, this description explains why it cannot.
- [ ] Every commit carries a `Signed-off-by` line (`git commit -s`), per the Developer Certificate of Origin.
- [ ] Documentation is updated where the change affects it.
