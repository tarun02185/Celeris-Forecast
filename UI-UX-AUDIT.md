# Celeris UI/UX audit — 29 November 2026

The existing Stitch light design and four workspaces are preserved. New experiment integration is deferred. Implementation and continuation checkpoints are in [UI-UX-PLAN.md](UI-UX-PLAN.md).

## Findings and fixes

| Finding | Implemented improvement |
| --- | --- |
| Filters and the run picker stayed open outside, overlapped and lacked Escape/focus behavior | Shared native disclosure behavior: outside click, Escape, one open control, focus return, native checkbox keyboard interaction, Tab exit and bounded desktop popovers. Mobile filters expand inside the existing Radix drawer; the first Escape closes the filter and the next closes the drawer. |
| Whole months appeared missing when only a few records were absent | Monthly stacked proportions of disjoint observation states, with calendar-row denominators, exact count tables and unknown coverage preserved. |
| Observed zeros and the old observed count overlap; the old zero count describes target values | New additive API fields count shipment states explicitly. Existing API fields, source observations, target definitions and scoring masks are retained. |
| Partial requests were nearly invisible against shipment totals | Separate request plot with its own labeled scale, monthly request coverage counts, plain-language explanation, and no inferred unmet demand. |
| Historical date controls extended into the future | History-only defaults stop at the saved cutoff. Custom ranges persist across workspaces and explicitly state the displayed intersection. Disjoint/invalid ranges remain recoverable. |
| Tooltips lacked units/context; sparse single values could disappear | Confined plain-text chart tooltips, historical/prediction labels, units, unknown values, visible isolated points and accessible tables. Forecast boundary remains at the true start. No uncertainty bands added. |
| Header always said Provisional baseline | Header and mobile context derive model and frozen/provisional status from the selected manifest. |
| Saved-run selection required an opaque ID | Read-only `/api/runs` catalogue lists complete saved runs, including reviewed frozen B2, older runs and the existing active default. Explicit Open action changes only the pinned view. Manual ID entry and error recovery remain available. |
| Forecast and comparison identity were easy to confuse | Accuracy names the saved forecast model and explains that the comparison selector does not change it. |
| Nested Explorer cards, wrapping dates and squeezed mobile headings reduced readability | Flat timeline/coverage cards, consistent headings/control spacing, nonwrapping first-column dates and contained scrolling tables. |
| Saved planning timestamps exposed raw ISO strings and the receipt checkbox was poorly aligned | Readable UTC timestamps retain the exact value in semantic time/title attributes; receipt confirmation uses a conventional aligned checkbox label. |
| Narrow flagged-month bars were difficult to use on phones | An expandable monthly count table exposes the same evidence through ordinary keyboard/touch controls. |
| Seasonal scope label and modified tab clicks were misleading/inconsistent | Historical scope label now matches the API; modified tab links retain native browser behavior and URL pins. |

## Aggregation evidence

The old strip selected the first nonzero state from a severity order. In October 2026, 21 of 3,083 calendar rows were absent, but all of that month's strip was colored Row missing. The corrected display shows the actual share (about 0.7%). It distinguishes 2,637 nonzero observed shipment rows, 388 measured-zero shipment rows, 25 inactive rows, 12 missing targets and 21 missing rows. All 94 saved months partition exactly. Only 20 October rows contain known requests; 799 requested units are a partial supplied subset of a different population from the 165,022 shipment total.

These are presentation aggregates over already saved records. Null observations remain null; measured zeros remain zero. Nothing is imputed, fitted, scored or promoted.

## Browser review and screenshots

Edge/Playwright exercises all 11 workspace/tab views at 1440, 1024, 1023 and 390 px. Existing tests cover filters, URL history, evidence/download drawers and focus restoration, scenario/procurement forms, saved evidence, filtered/full downloads, recovery, empty scopes, local fonts and charts. New regressions cover popovers, monthly state proportions, request coverage, timeline intersections, run discovery, mobile evidence access and modified tab links.

Open the local [before/after screenshot gallery](outputs/ui-audit/gallery.html). Important pairs:

- Demand Explorer desktop: [before](outputs/ui-audit/before-1440-demand-tab-explorer.png) / [after](outputs/ui-audit/after-1440-demand-tab-explorer.png).
- Demand Explorer mobile: [before](outputs/ui-audit/before-390-demand-tab-explorer.png) / [after](outputs/ui-audit/after-390-demand-tab-explorer.png).
- [Reviewed B2 run selector](outputs/ui-audit/after-run-picker-1440.png) and [mobile frozen status](outputs/ui-audit/after-frozen-b2-390.png).

Screenshots and generated records stay ignored. A clone can reproduce current screenshots with `npm --prefix ui test -- ui-audit.spec.ts` against the local server and saved runs.

## Verification

The Python suite passes **336 tests** (292.18 seconds; 34 existing dependency deprecation warnings). The full Edge/Playwright suite passes **71 tests** (5.1 minutes), including all 44 workspace/tab/viewport combinations. The final 11 affected navigation/planning/layout checks also pass after the last workspace-link/CSS changes. The production build and TypeScript check pass. Logs: `outputs/ui-audit/python-tests.log`, `browser-complete.log`, `final-affected.log` and `build.log`. Earlier full runs exposed one stale strip-name assertion and a test timing assumption about catalogue loading; the labels are corrected and loaded/loading focus paths now have separate tests. The latter preserves focus in manual entry when a delayed list arrives.

Integrity comparison currently confirms **734 existing protected files unchanged**, including original runs, finalization, packages, challenger outputs and saved evidence. All four original/reviewed submission catalogues validate **58,219 rows each**. Records: `outputs/ui-audit/integrity.json`, `submissions.json` and `observation-audit.json`.

## Remaining limits and continuation

Dense analytical tables still scroll horizontally on phones; lifecycle/evidence pages can be long. Those views preserve complete records and existing pagination. Keyboard access and browser layouts were checked; a formal assistive-technology certification was not performed. No known high-priority issue from this audit is intentionally deferred.

Unsupported uncertainty, event/launch effects and production procurement remain visibly blocked by their existing evidence. This UI pass does not resolve those data/model limitations or integrate the new challenger results. The active default remains the original B1 run; reviewed B2 is available through explicit selection. Continue from the final checkpoint in `UI-UX-PLAN.md`, retaining all project workflow and immutable-artifact rules.
