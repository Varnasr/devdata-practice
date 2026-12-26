# devdata-practice

Shared engineering standard: @.claude/engineering-standards.md. It applies to all work in this repository. This file adds what is specific to the project, and wins where the two disagree.

Synthetic datasets for practising development economics analysis. Thirty-six
generators, pure Python, no service dependencies, nothing fetched at runtime.

## Commands

```bash
pip install -r requirements-dev.txt
python generate.py --list                  # registry
python generate.py rct_experiment          # one dataset to ./output
python generate.py --rows 500              # all of them, small
python -m pytest tests/ -q                 # ~2 min, mostly the degeneracy guard
```

## Layout

`generate.py` holds `GENERATORS`, the registry mapping a dataset name to its
module, its size keyword and a description. `generators/` holds one module per
dataset, each exporting `generate(**kwargs) -> DataFrame`. `generators/utils.py`
holds the shared geography, missingness and id helpers. `TRUTH.md` is the answer
key. `tests/` is the guard.

A module on disk that is not in `GENERATORS` is invisible to every user; one in
`GENERATORS` that is not on disk crashes. `tests/test_generators_run.py` compares
the two, so neither can happen quietly.

## The bug this repository is shaped around

`rng.binomial(1, 0.55)` **without a size argument returns a scalar**, which numpy
broadcasts across the whole column. Nothing raises, the row count is right, the
file writes, and the variable is a constant. It was present at nineteen call
sites across nine generators and produced fifteen constant columns, including
four asset variables in `targeting`, a proxy-means-test dataset whose asset
predictors did not vary.

It appears in two shapes:

```python
owns_radio = rng.binomial(1, 0.55)                          # every row: the same draw
months_displaced = np.where(displaced, rng.exponential(14), 0)   # every displaced row: the same
```

The second shape is the dangerous one, because the column then holds *two*
values rather than one and so survives any "is this column constant" check. It
is why `tests/test_no_degenerate_columns.py` tests for perfect binary aliasing
as well as for constants.

The discriminator when reading code: **is the probability a scalar or an array?**
`barrier_cost` in `girls_education` was always fine because its probability is
`0.35 - 0.10 * receives_scholarship`, an array, so numpy returned a vector. Its
neighbours on the surrounding lines took scalar probabilities and were broken.

A scalar draw is correct when it is a *parameter* rather than a column: the
per-arm compliance rate in `rct_experiment`, the per-country intercept in
`panel_data`, anything inside a per-row loop. Do not add `size=n` to those. The
test to apply is whether the result becomes a column.

## Watch out for

- **Do not loosen a tolerance in `tests/` to make a failure go away.** The
  numbers in `TRUTH.md` are what a learner checks their answer against. If a test
  fails, either the generator changed or `TRUTH.md` is now lying.
- **The ITT in `rct_experiment` is not a fixed number.** Take-up is drawn
  `U(0.65, 0.85)` per arm per run, so the ITT moved between +0.089 and +0.203
  across five seeds. Only the complier effect (Wald: ITT ÷ take-up) is a stable
  target, and only against pure-control villages.
- **`spillover_risk` has a village level under it.** Villages are randomised
  into treatment (70%) or pure control (30%); the flag marks control units inside
  a treatment village. Before that existed, randomisation was stratified within
  district, every district therefore contained treated units, and the flag was an
  exact alias of the control dummy. If you flatten the design back to individual
  randomisation, the flag becomes useless again.
- **PHQ-9 is a sum of nine 0–3 items, not a transformed latent.** The previous
  `9 * logistic(...) * 3` construction was bounded and had no item-level variance:
  the floor sat at 2 and `depression_severe` was identically zero in every draw.
  If you touch the item severities, re-check the bands in `TRUTH.md`.
- **Requirements are pinned on purpose.** `pandas>=2.0` would pick up pandas 3,
  where text columns carry a `str` dtype rather than `object`, so any check keyed
  on `dtype == object` skips every text column without saying so. Raise the pins
  deliberately and together, then re-run the suite.
- **Nothing here is real data.** Country names and GDP per capita in
  `generators/utils.py` are plausible orders of magnitude, not current figures.
  Do not cite them, and do not describe any generator as reproducing a survey.

## The pages are run against the data (24 December 2026)

34 of the 63 chart recipes in `docs/charts.html` raised an error for anyone who ran
them, because they named columns that no generator writes, and about twenty claims
in `docs/index.html` described effects that are not in the data. Nothing compared
the pages with the generators. `tests/test_docs.py` now runs every recipe, checks
every documented column, the column count on each card, the README's list of
generators and its pins, and the `-1` columns. Four older versions of files were put
back one at a time, and a `>= 0` filter was removed, and each made it fail. It
cannot check a sentence, so measure an effect before you write it down.

- **`-1` is a code, not a value**, in twelve columns: `NOT_APPLICABLE` in that test
  lists them. A mean taken without dropping them is wrong. Document a new one there
  and on the page.
- **`inject_missing(..., "MNAR")` ran backwards until 24 December 2026.** It removed
  low values, while the docstrings said richer households skip the question, and it
  removed about twice the stated share of a skewed column. It works on ranks now, so
  the average stays at `rate`. The missing cells in `household_survey`, `governance`,
  `gender_programme`, `labor_market` and `targeting` moved; no other value did.
- **Colour on the two pages** comes from tokens at the top of `docs/site.css`, light
  and dark. A filled control is `--fill` with `--on-fill`, and both flip.

## The two pages carry the ImpactMojo bar and look

`docs/site-chrome/` is a copy of the ImpactMojo top bar, its fonts and the site
icons. Edit the originals in the ImpactMojo repository, run
`python3 scripts/sync-guest-chrome.py` there, and commit the result here. The bar
owns the theme (`devdata-theme`) and the reading font. `docs/site.css` is the one
stylesheet for both pages and repeats the values the other ImpactMojo data sites
use. `tests/test_site_bar.py` holds the bar, the files and the address.

`docs/CNAME` names `devdata.impactmojo.in`. GitHub Pages serves the site there only
when the impactmojo.in zone has a CNAME record `devdata` pointing to
`varnasr.github.io`. Without the record the site is unreachable at both addresses,
because the old address forwards to the new one.

## Adding a generator

1. Write `generators/<name>.py` exporting `generate(n_x=..., seed=...) -> DataFrame`.
2. Register it in `GENERATORS` in `generate.py` with its size keyword and a
   one-line description.
3. Run `python -m pytest tests/ -q`. The degeneracy guard runs against every
   registered generator automatically, so you do not add a test for it.
4. If the generator encodes a parameter someone is meant to recover, put it in
   `TRUTH.md` and assert it in `tests/`.

## Testing

`.github/workflows/ci.yml` runs the suite on 3.12 (3.11 was dropped on 2 November 2026, when numpy 2.5 and
scipy 1.18 stopped publishing 3.11 wheels), plus an end-to-end
job that writes every dataset to CSV and Parquet and checks the files are
non-empty. Serialisation is a separate failure surface from generation: parquet
is stricter than csv about mixed types, so a frame that builds happily can still
fail to write.

CI used to run `python generate.py --list` and nothing else. That imports no
generator, so all thirty-six modules were unexecuted by any automated check.

## One row, one footer and full width across the ImpactMojo sites (25 December 2026)

The ten sites listed on impactmojo.in/live-projects.html share the ImpactMojo
bar, the row under it (mark, name, this site's pages) and the footer, at the
owner's request. The row and footer rules are `.sr-row` and `.sr-foot`, from
`css/site-row.css` in the ImpactMojo repository, which `sync-guest-chrome.py`
adds to the end of the copied `site-chrome.css`. Change them there.
- This site keeps its own header markup, set to the same height, mark and name.
- Everything runs the width of the window with `--im-edge` at each side, so the
  bar, the row, the page and the footer line up. Do not bring back a centred
  container. Introductions and notes stop at 72rem.
- The device, light and dark buttons are always visible in the bar, except
  under 380px where one button steps through them. The bar's menu folds at 1220px.
- The list of sister sites in the footer is filled by the bar's script into
  `[data-im-family]`; without JavaScript it is one link to the list.

## The pages are laid out like the libraries (26 December 2026)

The owner said twice that this site still did not look like ImpactLex. It had the
fonts and the bar, over a hero, a strip of figures and four long sections. It now
has the layout of ImpactLex, Dev Case Studies and Dev Discourses: a short heading
with figures beside it, a list of filters at the left, search, and ruled entries.
Each dataset is one `article.dataset-card` whose record opens in place and holds
its columns, command, exercise and a link to its charts, so the separate
documentation and exercise sections are gone. `docs/library.js` runs search and
filters on both pages. The counts in the filter list are typed, and
`tests/test_docs.py` compares them with the entries. An address ending in
`#<generator>` opens that dataset, or its recipes on the Chart Cookbook page.
