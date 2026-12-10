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
- Never merge PRs: the other team member reviews and merges.
- Commit and push only with the user's explicit permission.
