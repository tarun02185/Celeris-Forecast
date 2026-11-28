# Project workflow

- Read the local `docs/07-Implementation-Status.md` and implementation plan when available before continuing work. The tracked README contains commands and benchmark evidence for clones without these local documents.
- Keep `docs/` ignored as requested. Do not force-add it. Input ZIP/PDF files, generated outputs and local environments are also ignored.
- After each completed implementation step, run relevant checks, make a short commit and push it to the configured GitHub remote. Use the user's configured Git identity. Do not add assistant authorship or co-author trailers.
- Preserve immutable runs, original B1/B2/M1 comparisons, exact scoring populations and the full submission contract. Feature comparisons do not automatically activate a run or promote a model.
- Keep April 2025–October 2026 evaluation targets locked until the final evaluation policy is frozen. Development origins are December 2022 and August 2023, with 19 horizons each.
- The quarterly distribution-shift protocol failed its calendar-support gate. Keep that experiment disabled unless a separately declared alternative passes review.
- Use the existing Python 3.12 environment and lockfile. On this workspace, tests run with `./.venv/Scripts/python.exe -m pytest -q`.
