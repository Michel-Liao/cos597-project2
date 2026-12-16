# Editing harnesses for RuleForge

This directory holds the rulesets, judgments and scripts behind the report. Run commands from the root of a RuleForge clone with Python 3.12 and uv. The first level works without model access. The other levels spend money and can produce different results. Raw output from a new job may contain user messages and model explanations. Keep it private.

### Labels

Files, JSON keys and the checker's output keep the labels of the experiments. A letter names a rule amender and a number gives the rank of the revised ruleset on the development scenarios, so `F1` is Ours 1.

| File label | The report's name | Short name in the charts | Launcher name | Judge in the search |
|---|---|---|---|---|
| `Start` | Initial ruleset | Initial | | |
| `F` | Our harness (Python workspace, notebook and draft testing) | Ours 1 to Ours 3 | `rlm_clm_screened` | Haiku |
| `P` | Prime Agent | Prime 1 to Prime 3 | `prime_agent_hosted` | Haiku |
| `D` | Original RuleForge amender | Original | `plain` | Qwen4 |
| `R` | Python workspace (REPL) | Workspace | `rlm` | Qwen4 |
| `N` | Python workspace and notebook | +Notebook | `rlm_clm` | Qwen4 |
| `J` | Python workspace and draft testing | +Draft testing | `rlm_screened` | Qwen4 |
| `B` | Our harness for both the rule amender and the scenario generator | Both agents | `agents` | Qwen4 |

The files give agreement where the report gives ambiguity, which is 1 minus agreement. In the same way `arm` is an amender, `cases` are scenarios, `whole` is the judgment of the full ruleset, and `intent_gate` and the checker's `drift` are the intent drift check and rating.

## 1. Recompute the report offline

Use the repository lockfile to set up dependencies once. The calculations need only NumPy and SciPy. The figures also need librsvg's `rsvg-convert` and Arial. Liberation Sans has the same widths and takes over where Arial is missing. The SVGs do not depend on the installed fonts. With dependencies present the first three Python commands also work when this directory is copied on its own.

```bash
D=results/editing_harness
uv sync --frozen --no-default-groups
uv run --no-sync python "$D/check.py"
uv run --no-sync python "$D/why.py"
uv run --no-sync python "$D/draw.py"
uv run --no-sync python "$D/prompts.py"
```

| Script | What it does |
|---|---|
| `check.py` | Computes the report's numbers, compares them with `expected.txt` and verifies every file against `sha256.json` |
| `why.py` | Computes the numbers of the appendix on where our harness gains reward over Prime Agent and compares them with `expected_why.txt` |
| `draw.py` | Draws every figure below to `$D/figures/` as SVG and PDF, running the next two scripts for their figures |
| `loop.py` | Draws Figure 1 |
| `draw_why.py` | Draws Figure 6 from the numbers of `why.py` |
| `prompts.py` | Prints the prompts from the clone's RuleForge code, with fields in place of dynamic material and no examples |

Both checks exit nonzero on a disagreement.

| Figure | File | Shows |
|---|---|---|
| 1 | `loop` | One editing episode and the three rule amenders |
| 2 | `main-bars` | Haiku test scores of the initial ruleset and the six revised ones |
| 3 | `qwen-bars` | Qwen4 test scores of the five amenders, each the mean of three runs |
| 4 | `development` | Development rewards of the twenty main runs |
| 5 | `gains` | Haiku test gains, split into ambiguity and inconsistency |
| 6 | `why` | Our reward minus Prime Agent's, by whether the initial judgments were consistent |
| 7 | `ablations` | Qwen4 test gains of the fifteen revised rulesets |
| 8 | `training` | Reward on the fixed training scenarios by episode |

The paper builds separately. Copy the generated PDFs to its `figures/` directory. From the paper root run `pdflatex iclr2026_conference.tex`, `bibtex iclr2026_conference`, then the same pdflatex command twice.

### Reading the records

* `rules/` holds the initial ruleset and the six revised ones of the main searches, with the rules of each file in evaluation order. F1, F2, F3 are our harness's (seed, episode) pairs (8,4), (7,5), (2,5). P1, P2, P3 are Prime Agent's (2,5), (3,5), (10,1). Subtract one from a seed to obtain its run directory number.
* `populations.json` gives SHA-256 hashes of the input files, source by scenario hash and aggregate WeirdChat overlap. Each ID is SHA-256 of the UTF-8 prompt, byte 0x1e and UTF-8 response. Training scenarios outside the fixed 50 have source generated. The earlier 50 development scenarios differ from the fixed training scenarios. No scenario text or judge explanations are included.
* `dev_cases.json`, `test_cases.json`, and the `cases` in `training.json`, `earlier.json` and `pilot.json` store [panel votes, judgment of the full ruleset, individual judgments read] by scenario hash. Each character denotes no (0), unsure (1), yes (2) or missing (-). Single-rule readings can stop at yes. Scenarios without usable paired scores are absent. `training.json` also gives the rules kept at each episode as hashes of changed texts. Its `index` is -1 where the current ruleset stayed and 5 where the automatic shared proposal won.
* `development.json` identifies both rulesets each run sends to development. IDs here combine letter, seed and episode, e.g. F8-4. One entry can be both. Scores use each amender's original exclusions. The sensitivity check on 147 scenarios holds the final rulesets fixed. `test.json` is the rounded Haiku cross-check. The analysis intersects usable panel and consistency results for each judge across all available rulesets. It retains the one usable ten-vote Haiku panel that the original job of our harness excluded. `ratings.json` holds cached mean intent drift ratings of the edits in the tested rulesets.
* Test dictionaries preserve the historical sorted-prompt order so bootstrap indices reproduce without storing prompts. NumPy default_rng(0) draws 10,000 paired resamples for Haiku. The Qwen4 check uses a separate default_rng(0), first drawing 5,000 Haiku resamples to preserve the original stream, then 5,000 each for low and high. Bounds are the 2.5th and 97.5th percentiles. Only Start, F3 and F1 have complete high-effort scores.
* `why.json` adds two facts that only the raw runs hold, without any text. `tested` lists, per run of our harness and episode, the session behind each `draft` pair of `compute.json`. `rules` gives the word count of every changed rule text kept after episodes one and five, by its SHA-256, and for a meta-rule whether it asks for the strongest individual judgment, which we set after reading each one. `why.py` takes these facts as given and checks the word counts only where `rules/` holds the text. It recomputes every other number of the appendix from the judgments, edits and candidate records.
* `earlier.json` carries test rows and the old intent penalties. `repeated.json` groups earlier rating sequences by hashed rule ID and text. `turns.json` records prose-first and code-executed flags per turn. `pilot.json` pairs the rules before and after each pilot.
* `compute.json` contains two stages per seed. Usage vectors give calls or completed answers, input and output tokens. Prime Agent's session inputs include cache reads. The trainer agent counter covers scenario generation alone for Prime Agent. Candidate entries give whether the intent drift check passed and the scenario count, with -1 for the current ruleset and 5 for the shared proposal. Draft pairs give calls and judged scenarios. Seconds span the first and last trainer INFO timestamps. `test_usage.json` contains Haiku consistency calls and Qwen4 low-effort totals.

### Five Qwen4 searches

The separate directory `ablations/` uses the same encoding and the same population hashes. These searches used Qwen4-35B-A3B at low reasoning effort throughout. The F and P rulesets come from searches with Haiku and were only rescored with Qwen4. Compare the five searches to each other and their common Qwen4 starting score.

| Letter | Amender | Development ranks one to three (seed, episode) |
|---|---|---|
| D | Original RuleForge amender | (9,5), (2,4), (8,5) |
| R | Python workspace | (5,4), (9,5), (8,5) |
| N | Python workspace and notebook | (6,4), (8,5), (7,5) |
| J | Python workspace and draft testing | (8,5), (7,5), (2,3) |
| B | Our harness for both agents | (6,5), (9,3), (7,5) |

* `development.json` and `dev_cases.json` cover 84 distinct evaluations of the 100 rulesets sent to development. IDs use letter, one-based seed and episode. Take the higher development reward per seed and then the top three seeds per amender. The initial ruleset has no Qwen4 development score.
* `test.json` links the ranked labels to those IDs. `rules/` contains the 15 revised rulesets in full. `changes.md` pairs the changes of each amender's first-ranked ruleset with the originals. `test_cases.json` uses the historical order of sorted serialized scenarios, represented only by hashes. The votes on the initial ruleset are the existing `low/Start` entry of the parent directory's `test_cases.json`, aligned by hash. A fresh NumPy default_rng(0) draws 10,000 joint samples of 500 indices. Contrasts between amenders average the three rulesets per scenario before differencing. The intervals hold the searches fixed.
* `compute.json` contains the last cumulative calls, input and output counts per trainer stage and seed. Stage 2 covers episodes 0 through 2 and stage 5 covers 3 through 5. The checker prints unrounded totals.

## 2. Score the rulesets with hosted models (paid)

Use a checkout that includes the Qwen4 client for Qwen4 scoring. Configure the Anthropic provider for Haiku, or point RuleForge at an existing compatible Qwen4-35B-A3B server as described in `docs/ruleforge.md`. Remove `--go` for an offline input check. Output directories must be fresh.

```bash
D=results/editing_harness
uv sync --frozen --no-default-groups --extra providers
uv run --no-sync python "$D/rescore.py" haiku fresh-haiku "$D/rules/F1.jsonl" --go
uv run --no-sync python "$D/rescore.py" haiku fresh-all "$D"/rules/*.jsonl --go
uv run --no-sync python "$D/rescore.py" low fresh-qwen "$D"/rules/*.jsonl --go
uv run --no-sync python "$D/rescore.py" low fresh-ablations "$D/rules/Start.jsonl" "$D"/ablations/rules/*.jsonl --go
uv run --no-sync python "$D/rescore.py" high fresh-high "$D"/rules/{Start,F3,F1}.jsonl --go
```

These commands score fixed text without another intent drift check. Haiku uses medium reasoning. Low and high refer to Qwen4's reasoning effort. Each invocation prints the scorer's own comparable subset and writes per-scenario records. The report used separate Haiku jobs and matched their raw records afterward.

## 3. Run the two main searches and select rulesets (paid)

Use Linux, an authenticated Modal client, available hosted GPT-6-Luna and Claude Haiku 5.5 access, and the OpenAI and Anthropic provider credentials configured in the launching environment. Set `RULEFORGE_PRIME_AGENT_DIR` to an unpacked Linux Prime Agent 0.10.5 release and `RULEFORGE_PRIME_AGENT_KERNEL_VENV` to its prepared Python 3.11.13 kernel environment. `prime.json` records the release tree digest, 54 package pins and six editable skills. See the Modal and Prime Agent sections of `docs/ruleforge.md` for runtime setup. Use a fresh volume name and a clean copy of this directory for a new experiment.

```bash
D=results/editing_harness
uv sync --frozen --no-default-groups --extra providers --extra slurm
export RULEFORGE_ARTIFACT_ROOT="$PWD/experiments/results"
export RULEFORGE_MODAL_VOLUME=ruleforge-editing-harness
mkdir -p "$RULEFORGE_ARTIFACT_ROOT"
arms=rlm_clm_screened,prime_agent_hosted
uv run --no-sync --with modal python "$D/drive.py" --stages 2,5 --arms "$arms" --go
uv run --no-sync --with modal python "$D/score.py" --episode 5 --arms "$arms" --go
```

The launcher runs the clone's committed HEAD. It sets both model seeds to 1 through 10, runs to episode 2, builds each run's file of edits from the other nine, then continues to 5. The second command scores each run's final ruleset and its best in training on dev_150, then sends the three best from distinct runs per amender to frozen_500_r3. The flag `--arms` takes the launcher names in the table of labels. Launch IDs in `state/` and `score_state/` let interrupted stages resume. Remote scores are under `held_out/modelspec/<task>/<launch_id>/{dev,test}/` on the configured volume. Removing `--go` requests the launcher's preview. The two scripts are relocated copies of the experiment drivers with repository discovery, volume selection, commit checking and interrupted exchange handling adapted for this directory.

### Run the five Qwen4 searches (paid)

Use a fresh checkout with the same provider and launcher dependencies as above. Use an authenticated Modal client, GPT-6-Luna access and an already running Qwen4-35B-A3B server configured as in `docs/ruleforge.md`. The launcher passes the server settings from the environment. These searches do not use Prime Agent. Use a clean release directory for each experiment because launch state persists.

```bash
D=results/editing_harness
export RULEFORGE_ARTIFACT_ROOT="$PWD/experiments/results"
export RULEFORGE_MODAL_VOLUME=ruleforge-qwen-search
mkdir -p "$RULEFORGE_ARTIFACT_ROOT"
arms=plain,rlm,rlm_clm,rlm_screened,agents
uv run --no-sync --with modal python "$D/drive.py" --qwen --stages 2,5 --arms "$arms" --at-once 5 --concurrency 160 --go
uv run --no-sync --with modal python "$D/score.py" --qwen --episode 5 --arms "$arms" --go
```

The flag `--qwen` selects the low-effort judge in the search. Scoring reads the judge configuration of the search, and there the flag passes server access. Historical Qwen4 scoring used one process per run with a separate ranking step. The release uses one scorer per amender with the same selection of one ruleset per run. All historical runs covered all 150 development and 500 test scenarios. If reruns skip scenarios, a joint scorer can exclude them across the amender's runs.

### Versions

The code under `src/ruleforge/`, the configs and the dependency lock are the ones that ran the five Qwen4 searches. The main searches ran on the same code before we added the Qwen4 server as a judge and an option for how many calls a scoring opens at once. The earlier four- and ten-episode sweep and the early retry trace used older code that this repository does not hold. The archive is authoritative for the recorded judgments. Neither a fixed code revision nor a seed guarantees identical hosted outputs.
