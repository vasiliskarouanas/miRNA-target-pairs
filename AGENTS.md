# Agent rules

Rules for AI agents working in this repo. Team process (branches, PRs, reviews, seed, test-set policy) is defined in [WORKFLOW.md](WORKFLOW.md); do not duplicate it here.

## Before any work
- Read `WORKFLOW.md` and the latest entries of `NOTES.md`, and follow them.
- Start each session with `git fetch`, `git status` and `git log --oneline -10`.

## Environment
- Python 3.12 with `requirements.txt`.
- Vasilis's agents use the conda environment `mirna`:
  `conda run --no-capture-output -n mirna python <script>`

## Data
- Inputs: only `noncodingRNA`, `gene`, `label`. Never read or use `Nunique`.
- Use the shared split from `src/data.py`.
- The official test set is never downloaded, loaded or evaluated unless the user explicitly asks at that moment.

## Experiments
- Log each experiment in `NOTES.md` in the WORKFLOW.md format, in the same PR as the change.

## Git
- Merge a PR only with the user's explicit permission at that moment, and never merge a PR that changes `src/data.py`, `src/evaluate.py` or `requirements.txt` without the other member's approval.
- The approval must be a GitHub review with "Approve" on the PR. Before merging, check the changed files and the reviews with `gh pr view <number> --json files,reviews` and confirm that the other member's review state is `APPROVED`.
- Commit and push only with the user's explicit permission.
