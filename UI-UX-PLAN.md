# Celeris UI quality plan and continuation record

Requested 29 November 2026. Improve the existing Stitch light interface before integrating new experiment results. Preserve four workspaces, immutable runs, evidence, scoring populations, submissions and the active pointer. Do not fit models or read locked evaluation targets.

## Execution steps

1. **Audit and baseline** — inspect every workspace/tab and shared control in Edge/Playwright; capture before screenshots at 1440, 1024, 1023 and 390 px; hash protected artifacts. Record prioritized findings here.
2. **Shared interactions** — consistent outside click, Escape, single-open behavior, multi-selection persistence, keyboard focus and viewport containment for filters and run picker. Add browser regressions; build, commit, push.
3. **Truthful charts** — investigate state counts; show disjoint monthly proportions and count tables; clarify request coverage and separate its scale; correct history-only range presentation, tooltips, gaps and forecast boundaries. Add API/browser checks; build, commit, push.
4. **Run presentation and interface polish** — make saved runs discoverable without activation; label selected model and frozen/provisional status accurately; preserve explicit URL pins and old runs. Review responsive navigation, forms, tables, loading/error/empty states. Check, commit, push.
5. **Complete verification and handoff** — full browser suite, Python suite, TypeScript/production build, after screenshots, protected hash comparison. Record outcomes, limitations and exact continuation commands; commit and push.

## Prioritized audit findings

| Priority | Finding | Planned resolution |
| --- | --- | --- |
| High | Family and comparable native details menus stay open outside and can overlap | Shared dismissal/focus behavior without a new component library |
| High | Header always says Provisional baseline, including frozen B2 | Derive status/model from selected manifest |
| High | Run control requires remembering an opaque ID | Read-only saved-run catalogue with explicit selection |
| High | Observation strip picks the most severe state for an entire month | Disjoint monthly proportions, denominator, accessible exact counts |
| High | Existing observed count includes zero rows; cannot use it as a disjoint stack | Add explicit state counts while retaining the existing API fields |
| High | History-only default end month includes future forecast period | History default bounds and explicit displayed intersection for custom ranges |
| Medium | Partial known requests share shipment axis and may become invisible | Separate labelled request panel/scale; coverage counts and plain-language explanation |
| Medium | Chart default tooltip lacks context and unknown-value explanation | Confined tooltips with readable values/units; accessible tables |

## Completed checkpoint

All five steps are complete. Commits: plan `c172bc0`, shared controls `57c5538`, chart/coverage truth `a2efd78`, run discovery/responsive polish `2ed68bc`; the final audit commit records the remaining navigation, mobile evidence access and planning timestamp improvements. All use the configured user identity.

Validation: 336 Python tests, 71 full-suite Edge/Playwright tests, TypeScript and the production build pass. All 44 workspace/tab/viewport combinations render without page overflow or JavaScript errors. All 11 final affected-suite checks pass for the last workspace-link/CSS follow-ups. Protected-file comparison confirms all 734 existing artifacts unchanged; all four original/reviewed submission catalogues validate 58,219 rows each. Detailed findings, screenshots and limitations: [UI-UX-AUDIT.md](UI-UX-AUDIT.md).

There is no unfinished high-priority UI implementation from this audit. For a later session, read this file and `UI-UX-AUDIT.md`, then local `docs/07-Implementation-Status.md` when available. New experiment integration remains separate and deferred. Keep the original active pointer, saved B2 outputs, prior comparisons, finalization and all evidence immutable. Do not reopen evaluation or model fitting as part of UI follow-up.

## Reproduction

Use the existing Python 3.12 environment and UI lockfile. Run `npm --prefix ui run build`, then `./.venv/Scripts/python.exe -m celeris.cli serve --ui ui/dist --port 8000`. Run browser checks with `npm --prefix ui test` and Python checks with `./.venv/Scripts/python.exe -m pytest -q`. Generated screenshots, reports and integrity inventories go under ignored `outputs/ui-audit/`. The unpinned app resolves the existing active run, then pins it in the URL; an explicit run selection must never change that pointer.

Step 3 complete: API retains original fields and adds disjoint shipment-state/request counts. All 94 actual history months partition exactly; October 2026 has 21 absent rows / 3,083 calendar rows and 20 rows with requests. Separate request scale, truthful date intersections, proportions and accessible count tables are implemented. Eight API checks and ten chart/timeline checks pass; build passes. No saved artifacts or analytical masks changed.

Step 4 complete: read-only saved-run catalogue, reviewed B2 discoverability, accurate frozen/provisional model status on desktop/mobile, explicit forecast-versus-comparison description, readable table dates and responsive controls. Nine API checks, eight run/popover browser checks and all 44 workspace/tab/viewport combinations pass. Production build passes. Final suite results are recorded in the completed checkpoint above.
