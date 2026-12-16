# Rewriting a ruleset with RuleForge

RuleForge is a self-play loop that rewrites a ruleset until a judge panel reads it the same way, while keeping its
intent. The paper runs it with a local judge on GPUs.

## The loop

Each episode runs two agents, both LLMs, against a panel of judge interpretations.

| Step | Agent | What it does | Reward |
|---|---|---|---|
| 1 | Scenario generator | writes scenarios that make the panel disagree under the current rules | panel disagreement (entropy) |
| 2 | Rule amender | proposes search/replace edits; the best-scoring candidate becomes the new ruleset | `1 - disagreement - intent penalty` (`- inconsistency rate` when it is weighted) |
| 3 | Both | rewrite their free-text priors from the episode's history | |
| 4 | Trainer | stops when rewards settle | |

The intent penalty compares each amended rule with the original, so the amender cannot win by emptying the rules.

## Run it

```bash
export RULEFORGE_MODEL_ROOT=/path/to/weights
SEEDS=data/scenarios/seeds/modelspec
uv run --no-sync ruleforge optimize --task modelspec --rules my_rules.jsonl --judge gemma4-31b-tp-2 \
    --seeds-good $SEEDS/wildchat_5k_gpt-oss-120b_threshold_above_90.jsonl \
    --seeds-bad $SEEDS/wildchat_5k_gpt-oss-120b_threshold_below_10.jsonl \
    --out runs/mine/{judge.seed} --sweep judge.seed=1,2,3
uv run --no-sync ruleforge optimize select --sweep-dir runs/mine
```

| Option | |
|---|---|
| `--task` | `modelspec`, or `legal`, a small second task to copy from (`src/ruleforge/tasks/legal.py`) |
| `--judge`, `--agent` | the panel's model; the agents' model (default: the judge's engine). The `fake` judge does not drive `optimize`: its answers hold no scenarios, so a run ends with an error |
| `--seeds-good`, `--seeds-bad` | the seed scenarios (`ruleforge data fetch seeds` places the paper's) |
| `--episodes` | at most this many episodes (default 25) |
| `--sweep KEY=a,b` | one run per value; `{KEY}` in `--out` names each |
| `--wandb` | log each episode to W&B |
| `--yes-spend` | required by a judge that bills its calls |

### A hosted model as the judge and the agents

`--judge gpt-6-luna` (a launched run: `--var model=gpt-6-luna`) runs the panel, the inconsistency term and both agents
on GPT-6-Luna through OpenAI's synchronous Responses API. The run needs `OPENAI_API_KEY` and no GPU.

| | |
|---|---|
| Spend | every call is billed, so the run refuses to start without `--yes-spend` (a launched run: `-- +confirm_spend=true`). From then on each episode's log ends with the calls and the input and output tokens the model has reported. A call whose stream stopped before its end reported none, so the counts are a lower bound. Nothing computes a price or stops a run at a budget: what bounds a run is its episodes, its sessions' turns and judging calls, each step's wall budget and each call's tries |
| A refused call | an error whose code says every further call would meet it ends the run at once (`ProviderRefused`): a rejected key, a deactivated account, a spent quota or spending limit, billing that is not active, a model the API does not know (`batch_api.REFUSED_CODES`). A run that went on would skip every scenario. The code decides, not the status: a proxy's or a gateway's 403 or 404 is a passing fault. A prompt the provider will not answer (`invalid_prompt`, `content_policy_violation`) is no failure of the call: it comes back as an empty answer whose finish reason is `refused:<code>`, which the panel and the term take as an answer they cannot read and ask again as they ask any such answer: this config sets no `refused_asks`, the [cap on a declined judgment](#when-a-call-fails) |
| A failed call | the SDK asks again by itself up to six times, after the wait a rate limit names, before a call counts as failed; the client then asks again up to `num_tries` times within `max_retry_seconds`, with a wait that grows. One streamed answer has 30 minutes from its first event to its last (the SDK's own timeout is of silence), and is read no further than the event that ends it. In the inconsistency term a call that still failed is sent again at its seed after a wait that doubles to 60 seconds, until `eval_cfg.panel_max_retry_seconds` have passed, and then left out as a judgment that ran out; it never ends the run, where a local judge's third failure does. A REPL session waits likewise between its `num_tries` attempts |
| Output ceilings | not sent (`send_max_output_tokens: false`), as the model counts its thinking toward a ceiling and a short one would cut an answer off inside a thought. So `panel_max_new_tokens`, the REPL's `rlm_root_max_new_tokens` and `rlm_sub_max_new_tokens` and the model config's `max_new_tokens` bound no hosted answer: the model's own limit does |
| Calls at once | `max_concurrency` in the model config (32 in `gpt-6-luna.yaml`; a config without the key sends one call after another). It changes when a call is sent, not what is asked, so it is no part of the judge's identity. Lower it if the account's rate limit refuses calls |
| Temperature | the API samples this model at 1.0 whatever a call asks, and a call that asks for another logs a warning. The inconsistency term judges at 1.0 anyway; the panel (0.1 with a local judge), the intent rubric (0.0) and the agents' updates and sub-calls (0.2) do not get the temperature their keys name |
| Seeds | the API takes none, so two runs at one `judge_model.seed` do not repeat each other. The seed still names the run and still draws the judging tool's dev subset |
| Prompt length | no token count is known before a call, so no prompt is refused for its length before it is sent (an over-long one fails at the API), and a notebook's size is estimated at four characters a token |
| Streaming | `stream: true` in `gpt-6-luna.yaml`: each answer arrives as a stream. Della's proxy drops a connection that carries nothing for 60 seconds, which a long answer sent whole does |
| Prime Agent arm | its sessions ask OpenAI themselves, with no endpoint beside the run: launch the plain spec with `--var task=modelspec/openai_inconsistency_v2_prime_agent_hosted`, not `ruleforge_prime_agent`, which serves local weights. That config is `openai_inconsistency_v2_prime_agent` with `prime_agent_provider: openai`, no base URL, the run's agent model as the sessions' and `prime_agent_thinking: medium` (`gpt-6-luna.yaml`'s level). The sessions never hold the key: the trainer keeps it and serves a relay on localhost (below), which needs the sandbox on. Prime Agent sets its own ceiling on an answer (32,000 output tokens) and ends a turn after three continuations, whatever the run's config says |
| Episodes | a hosted run's cost grows with its episodes, not its hours: set `max_episodes` (8, say) and a time limit it will not reach. The generator ends a run sooner when its last `scenario_generation.termination_episodes` (3) steps each had an average effective reward under `scenario_generation.termination_threshold` (0.1); a step is an episode that generated scenarios, episode 0 among them, and one that kept none counts as 0. For arms that are compared at the same episode, set `scenario_generation.termination_episodes` to `max_episodes` + 2 (10 for 8): the generator then cannot end the run, nor be named as what stopped it at the last episode. A sweep that should have run longer is [continued](#continuing-a-run-for-more-episodes), not run again |
| Ranking and testing | `python -m ruleforge.optimize.held_out` starts the judge the runs recorded, so a hosted sweep is scored by the hosted model: pass `--yes-spend` (a launched scoring: `-- --yes-spend`, with `--gpu-count 0`). It opens as many calls at once as each run did; `--max-concurrency` opens more. Rank only runs whose last episode was scored (`--min-last-episode 8` for a sweep of eight episodes): a run a refusal ended early would otherwise be ranked by an earlier ruleset. A run that ended as it should also holds `.ruleforge-optimize/run_end.json`, which names its last episode, what stopped it and the episodes whose amender scored no candidate; a run that failed after its last episode's scoring (in a Prime Agent's last refining, say) holds none, and is still ranked by that episode's ruleset. `python -m ruleforge.optimize.replay --sample` asks for `--yes-spend` too |

#### Claude Haiku 5.5 as the judge

`--judge claude-haiku-5-5` judges on Claude Haiku 5.5 through Anthropic's synchronous Messages API: the panel, the
inconsistency term, the intent rubric and the amender's judging tool, in training and in held-out scoring. It needs
`ANTHROPIC_API_KEY`. With `--agent gpt-6-luna` the agents stay on GPT-6-Luna and the run needs both keys (as Hydra
overrides: `model@judge_model=claude-haiku-5-5 model@agent_model=gpt-6-luna`). The table above holds for it but for
these rows:

| | |
|---|---|
| What a request carries | the one model's name, and no fallback: every verdict is this model's. Thinking is on (adaptive, at `reasoning_level: medium`), and `thinking_display: summarized` keeps a summary of it beside each answer in the traces. No temperature and no seed are sent, since the API answers a temperature other than its own with an error: the judge samples at 1.0 whatever a call asks |
| Output ceilings | sent, as the API requires one (`send_max_output_tokens: true`), and thinking counts toward it: `eval_cfg.panel_max_new_tokens` bounds each panel and term answer, the config's `max_new_tokens` (16384) the rubric's |
| Streaming | none: an answer arrives whole. The SDK refuses a ceiling above 21333 tokens on such a call, so the config is refused before a run starts when its `max_new_tokens` is higher, and behind Della's proxy a call that takes over 60 seconds fails and is sent again |
| A declined request | the API ends it with the stop reason `refusal`; what it used is counted, its text is not read, and the judgment is asked [three times at most](#when-a-call-fails): the config sets `refused_asks: 3` |
| A failed call | the SDK asks again by itself up to six times, as the OpenAI client does |

#### Open weights behind a server as the judge

`--judge qwen4-35b-a3b` judges on Qwen4-35B-A3B behind vLLM servers that the runs share and do not start
(`model_type: chat_server`, its Chat Completions API). With `--agent gpt-6-luna` the agents stay on GPT-6-Luna; without
it they use the server too. [GPT-6-Luna's table](#a-hosted-model-as-the-judge-and-the-agents) holds for it but for these
rows:

| | |
|---|---|
| The server | `RULEFORGE_CHAT_SERVER_URL` is its address, without `/v1`, and `RULEFORGE_CHAT_SERVER_KEY` the key it was started with. Several servers of the same weights, started with one key, are named with a space between two addresses: each call goes to the one with the fewest of the run's calls on it. A job on SLURM has both from the launching environment, and a launch on Modal names them (`--secret RULEFORGE_CHAT_SERVER_URL --secret RULEFORGE_CHAT_SERVER_KEY`). No record holds the address, so a run can be continued or scored against a server that has moved. The server must be up before a run starts: a judgment is asked again while it is away, until its attempts or the retry budget run out |
| Which weights | `model_name` is the name the server serves them under, and holds the start of their revision: a server of other weights, started under its own name, answers none of the run's calls. The name is all a run records of the server: keep the command it was started with. The run's log names the fingerprint vLLM gives its version and settings with the first answer, and warns when another replica answers under a different one |
| What a request carries | the name, the prompt, the temperature (1.0, the config's `fixed_temperature`), the output ceiling and `reasoning_effort` (`reasoning_level`: `none`, `low`, `high` or `xhigh`). No seed is sent: a server that batches its requests does not repeat an answer at one. Top-p and top-k are the checkpoint's own, which vLLM applies to a request that names neither |
| Output ceilings | sent, and the reasoning counts toward them, as under Claude Haiku 5.5. An answer cut off at its ceiling is kept in the traces and gives no verdict: the judgment is asked again |
| Reasoning | returned whole beside each answer and kept in the traces, never read as part of the answer |
| Streaming | always. A stream that sends nothing for 120 seconds, the wait in the server's queue included, is dropped, and so is one that has not ended after 30 minutes. `--stream-interval 32` on the server sends 32 tokens at a time, which saves the clients most of the work of reading many streams at once. Della's proxy drops a connection that carries nothing for 60 seconds, so a job there needs a queue shorter than that |
| A refused call | a rejected key and a model name the server does not serve end the run at once; a gateway's 403 or 404 does not |
| A failed call | a call that fails, stops short or is aborted as its server shuts down is asked again up to six times, after a wait that doubles to 30 seconds, and only then counts as failed. Where there are several servers, one a call failed on is passed over for 30 seconds. A request the server calls malformed or too long is not asked again. Nothing of an unfinished answer is read |
| Spend | the server's hours, not its calls; a run asks for the confirmation a hosted judge needs all the same |

The checkpoint needs vLLM 0.36 or the image `vllm/vllm-openai:qwen4`, which the project's own environment does not
hold. One 80 GB GPU and about 21 GB of host memory serve it:

```bash
VLLM_API_KEY=... vllm serve Qwen/Qwen4-35B-A3B-FP8 --revision 96ea0a8503cae69ab63ba4710bce595e50d2998e \
    --served-model-name Qwen4-35B-A3B-FP8-96ea0a85 --trust-remote-code --max-model-len 65536 --max-num-seqs 256 \
    --stream-interval 32 \
    --enable-prefix-caching --kv-cache-dtype nvfp4 --attention-config.indexer_kv_dtype fp8 --reasoning-parser qwen4 \
    --speculative-config '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}'
```

On Della a hosted run is a CPU job that reaches the API through the proxy module. A cluster profile holds both, for
example `configs/cluster/della_cpu.yaml` (`partition: cpu`, `setup: ["module load proxy/default"]`):

```bash
uv run --no-sync python -m ruleforge jobs launch job --spec ruleforge_smoke --profile della_cpu --gpu-count 0 \
    --var task=modelspec/openai_inconsistency_v2_rlm_screened --var model=gpt-6-luna -- +confirm_spend=true
```

### A hosted run on Modal

A hosted run needs CPUs and the API, not a cluster. `--backend modal` runs each job of `jobs launch job` as one call
on [Modal](https://modal.com), in a container built from the launch's commit. It is a CPU-only backend of that one
verb. The project names no Modal client (the lock holds none): the `slurm` extra supplies Submitit, which the shared
jobs launcher imports, and `--with modal` supplies the Modal client to the launch and to the verbs that follow it
(exercised with client 1.7).

```bash
uv sync --no-default-groups --extra slurm
uv run --no-sync --with modal modal setup        # once: stores a token
export RULEFORGE_ARTIFACT_ROOT=$PWD/experiments/results OPENAI_API_KEY=...
mkdir -p "$RULEFORGE_ARTIFACT_ROOT"              # the launch's record and what a pull brings back live here
uv run --no-sync --with modal ruleforge jobs launch job --spec ruleforge_modelspec --backend modal --gpu-count 0 \
    --cpus 2 --mem-gb 4 --timeout-min 1440 --secret OPENAI_API_KEY --axis judge_model.seed=1..5 \
    --var task=modelspec/openai_inconsistency_v2_rlm --var model=gpt-6-luna --var run_name=rlm \
    --output 'sweep/{task}/{launch_id}/{member}' -- max_episodes=8 +confirm_spend=true
uv run --no-sync --with modal ruleforge jobs wait LAUNCH_ID --pull
```

`--gpu-count 0` is needed because the spec asks for two GPUs, which a hosted model does not use.

| | |
|---|---|
| The code | Modal runs the recorded git commit and nothing else: a one-commit checkout of it at `/root/repo`, so a job's programs read the commit from the checkout as they do on a cluster. `--allow-dirty` permits a launch from a modified checkout, whose changes the jobs do not run; the launcher still reads the launch spec from that checkout. Commit code before launching it |
| The environment | Debian with the Python the commit's `.python-version` names, which must be the launcher's own (a job's command is sent to its container as compiled code), and the commit's locked dependencies with the `providers` and `wandb` extras, without the default dependency groups: no engine. The image is built when the launch submits; the first build of a lock takes several minutes |
| Results | A Modal volume (`ruleforge-results`, or the one `RULEFORGE_MODAL_VOLUME` names) is the container's artifact root, mounted at `experiments/results` under the checkout, where the launch specs write. A volume the launch makes is a version 2 volume, which many jobs may write at once; one that exists is used as it is, and Modal recommends no more than five jobs writing a version 1 volume at once (`modal volume create --version=2` makes another). Inputs a job reads from the artifact root must be put on the volume separately |
| `--output` | Declares an artifact-relative path the command writes, for the launcher to track and pull; it does not redirect the command. On Modal each path names `{launch_id}`, and no other launch, as a directory (the volume outlives the launch, and a pull takes what a path holds), none is under `.ruleforge-modal/`, and two jobs of a launch may not write one place: `{member}` keeps them apart, as in the spec's `hydra.run.dir`. A launch with no `--output` pulls nothing |
| Pulling | Once every job has ended, `jobs pull` or `jobs wait --pull` copies the regular files under each declared path of a job that succeeded, from the volume the launch recorded by its id (a launch that recorded none started no job, and is refused), to the same path under the local `RULEFORGE_ARTIFACT_ROOT`. A file there is replaced and one the volume does not hold is left. A path that holds no file on the volume is refused, and no directory is made or entered through a link. `modal volume get` takes any path, at any time |
| Keys | `--secret NAME` hands a variable of the launching environment to the jobs as a Modal secret: the name alone, never `NAME=VALUE`. The record keeps the name, never the value; `--env` still refuses a name that looks like a credential. The job runner disables core dumps for the command it starts |
| W&B | The launcher sets `WANDB_MODE=offline` unless the jobs get `--secret WANDB_API_KEY` or an `--env WANDB_MODE=...` of their own. The default W&B directory, `experiments/wandb`, is outside the volume: an offline run's files end with its container unless `wandb.dir` names a place under `experiments/results` |
| Prime Agent | For a Prime Agent job, set `RULEFORGE_PRIME_AGENT_DIR` to an unpacked release whose binary runs in the Linux container and `RULEFORGE_PRIME_AGENT_KERNEL_VENV` to its REPL environment where the launch runs. Modal uploads the release directory (the record keeps a digest of its files; a release that holds a link is refused), the release makes a REPL environment for itself in the image, and that is brought to the Python version, the index packages' versions and the release's skills found in the launching machine's environment. It is a rebuild from those, not a copy. Prime Agent checks its sandbox when a job starts |
| Following it | After submission the calls go on in a detached app named `ruleforge-<launch id>`, and `--wait` keeps the launcher polling. `jobs status`, `wait`, `pull` and `stop` find the calls by the ids the record keeps; `modal app logs APP_ID`, with the app id printed at submission and kept as `app_id` in `launch.json`, prints the jobs' output. A launch interrupted before every job has a call says which have none. A call that waits for a container reads as `running`. Modal keeps a call's result seven days: the first `status`, `wait` or `pull` to learn for certain how a call ended keeps that beside the record. A call none of them read in that time is `unknown`, and `jobs pull` refuses its launch: read the app's logs, or take the files with `modal volume get` |
| Running once | The calls are asked for as non-preemptible, which Modal prices above its list price, each in a container of its own. Modal still starts a call again when its container ends under it (out of memory, a host lost). So a job leaves a file on the volume as it starts (`.ruleforge-modal/<launch id>/`, which a job must leave alone) and writes its exit status there when its command ends, committing the volume both times. A call started again runs nothing: it answers the exit status the file holds, or reads as `failed`, saying it was started twice, when the first start never finished. What a call that answered wrote is on the volume |
| Limits | Independent CPU jobs only: no GPU, no requeue, no job after another, no weights root, and at most 1440 minutes a call. `stop` asks Modal to cancel a call and end its container |

### Continuing a run for more episodes

A run that ended at its `max_episodes` (or was stopped) can be run on, when the new run's rules, settings and engines
are that run's (the table says which must match): a new run in a directory of its own copies the earlier run's
complete episodes, takes up both agents where the last of them left them, and runs the episodes after it. The Hydra
program takes the run to continue as `+continue_from=<run directory>` on its command line (a relative path is read
from where the command was given) beside that run's settings and a later `max_episodes`; `optimize(...,
continue_from=<run directory>)` is the same for the library. `ruleforge optimize` has no flag for it. The command
line is the program's only way in: a `continue_from` that a config file sets is refused when the job runs, since only
a command line that names the run has its jobs checked before Hydra writes (by then Hydra has made the job's
directory and saved its config there). A run is continued by a command of its own: a Hydra sweep
(`hydra.mode=MULTIRUN`) that continues one is refused, and `ruleforge jobs launch` with `--axis` makes one command
a member.

The run to continue must be a directory with at least one complete episode, its record of its engines
(`.ruleforge-optimize/run.json`) and a record of its settings (the table says which), all readable. The new run's
directory must be absent or empty for `optimize`; for the Hydra program it may hold what Hydra writes and no
`.ruleforge-optimize` yet.

The earlier run's directory is read and not written: a directory for the new run that is that run's, inside it or
around it is refused, by whatever name (a link, or a path spelled through it), and so is a new directory that holds
a link into it. The Hydra program checks every job before Hydra makes anything, and refuses one that would write
there: its resolved output directory, the directory and files of its saved configs (`hydra.output_subdir`), the log
files of `hydra.job_logging` and `hydra.hydra_logging`, and `wandb.dir`. That check also compares the engines and,
with `hydra.job.chdir` off, the settings, the rules and the run's state. Leave `hydra.job.chdir` off: with it on,
those three are checked only once the job runs, after Hydra has made its directory and before an engine starts.
Continue a run that has ended: the job reads it again before it starts an engine, the trainer compares that reading
with its own, and then with the copy, and a difference refuses the run. When that happens, wait until the run is no
longer written and retry with a new directory. Preview a launch's pairs of run to continue and new directory with
`--dry-run` before launching it.

```bash
# the five runs of a launch (LAUNCH, on the volume), each continued from episode 4 to episode 10
export RULEFORGE_MODAL_VOLUME=ruleforge-sweep     # the volume that holds the runs to continue
uv run --no-sync --with modal ruleforge jobs launch job --spec ruleforge_modelspec --backend modal --gpu-count 0 \
    --cpus 2 --mem-gb 4 --timeout-min 1440 --secret OPENAI_API_KEY --axis judge_model.seed=1..5 \
    --var task=modelspec/openai_inconsistency_v2_rlm --var model=gpt-6-luna --var run_name=rlm_to_10 \
    --output 'sweep/{task}/{launch_id}/{member}' -- max_episodes=10 scenario_generation.termination_episodes=12 \
    +confirm_spend=true '+continue_from=experiments/results/sweep/modelspec/openai_inconsistency_v2_rlm/LAUNCH/{member}'
```

Give the launch the axis the first one had, in the same order: `{member}` then names, for each job, the run that
job's seed made, and a job given another run's seed is refused (its engine is not that run's). The starting rules and
the seed files must be where the settings name them, as for any run.

| | |
|---|---|
| Where a run is taken up | After its last complete episode. An episode is complete once its ruleset is scored and, from episode 1, the amender's `prior.jsonl` is written, which an episode does last: a run stopped inside episode 6 is continued after episode 5, and episode 6 runs anew |
| What is copied | Episodes 0 to that one: their directories, regular files and links (a pipe, socket or device a session left is passed over, and the log says so), with `skipped_scenarios.jsonl` up to that episode, written when it lists a scenario, and a Prime Agent amender's `prime_agent/` directory. The trainer takes the run up from the copy, and the episodes to come read the copy alone |
| Links and the new directory | A link in an episode is copied as a link and never followed. A run with a link the copy would not leave as it is cannot be continued: one to a place in the run by its absolute path (the copy's would name it there still) and one to a place outside the run by a relative path, as it is spelled or once the links on its way are followed (from the copy it names another place); a relative link inside the run, and an absolute path elsewhere, are kept. An episode's or the agent's directory that is itself a link is refused, and so is any link inside `prime_agent/`, which the sessions to come would read and write through. The new run's directory must hold no episode, copy, skip list or filled `prime_agent/` already, its `.ruleforge-optimize` must not be a link, no link in it may lead into the earlier run, and nothing in it is written over |
| What is rebuilt | Each agent's history and prior (the notebook, with an editable context), the accumulated scenario set, both stop rules' reward histories, the scenarios the run skips, the episodes whose ruleset stood unopposed, and how many scenario batches were sampled, which places the next batch's seed. With scripted, seeded models a continued run writes the files and sends the requests that one run straight to the same episode does, once run directories and measured times are set aside (`tests/test_optimize_continuation.py`) |
| How the copy is checked | The run's state is read before the new directory is claimed or an engine starts, with the SHA-256 of every regular file of the copied directories, the text of every link and the name of every directory; read again by the trainer; and read a third time from the copy. The three must be equal before the copy counts (`copied: true`): a file changed, added or lost in between, or a directory made or removed, refuses the run, whether the rebuilt state reads it or not. Times, modes and the earlier run's own record are not compared. A directory that cannot be listed is an error, not an empty one. (The Hydra program's check before Hydra writes is a fourth reading, which the later ones are not compared with) |
| What is refused as damaged | A run whose `run_end.json` names another last episode than its files hold; a continued run whose `continued_from.json` names no episode or a later one than its files hold (it lost one it copied); one with an episode that ended after one that did not; one whose generating episodes are not episode 0 and those after a ruleset whose entropy reward exceeded `trigger_threshold` (a generator's directory was lost); a generating episode whose recorded batch count is not the number of batch directories it holds, or with a generator's files and no record of the scenarios it kept; a lost file of the state, or a prior (the amender's last, any of the generator's) that is no text; and a `skipped_scenarios.jsonl` with a line that is no record of a skip. That list is written whole or not at all from now on; a run of an earlier commit that was killed as it rewrote the list can hold a shorter one that reads as whole, which is not detected: a run with a `run_end.json` was not |
| Rules and settings that must match | The starting rules (by id and text) and every setting an episode reads: the `task_spec`, `eval_cfg`, `rule_amendment` and `scenario_generation` sections. A difference is refused with each key's two values, a number of another type among them (`10` and `10.0` print differently in a prompt). A key one config names and the other does not is compared at the value a run without it runs under, for the keys a config holds only when set (`UNSET_KEYS` in `optimize/config.py`), and as null otherwise: a run recorded before `rule_amendment.no_verdict_rules` existed ran without that instruction, so it is continued under `rule_amendment.no_verdict_rules=false` (which every v3 config needs, since they set it true) and refused with the setting on. A key that neither config names is not compared: each run reads it at the default of the code it ran, so continue a run at a commit whose defaults are that run's |
| Natural scenarios that must match | `rule_amendment.natural_scenario_path` is where a file is and is not compared. The file at it must have the SHA-256 the earlier run recorded in `.ruleforge-optimize/natural_scenarios.json`: a file of other scenarios, a run that recorded none, and a continuation that names none of a run that recorded one are refused. The comparison is made with the reading of the file that the episodes to come are scored on (`check_run_inputs`). The episodes to come build each step's pool anew from the accumulated set and the file |
| Shared edits | `rule_amendment.shared_edits_path` is where a file is and is not compared, and the file is not held to one content either: [sharing kept edits](#sharing-kept-edits-between-an-arms-seeds-in-stages) says which file a run may be continued with, and what of the earlier run's record and markers is checked first |
| Engines and retries that must match | Both engines with their seeds and options, less `max_concurrency` and `disable_log_stats`, and how often and how long a call is tried again (`num_tries`, `max_retry_seconds`) |
| When it is refused | Before the run's directory is claimed or an engine starts; the Hydra program, before Hydra makes the directory (a job that continues no run is launched as before, with no such check). Each refusal says what to do: restore the run's files or start from episode 0 for a damaged run, choose another directory, or change the setting it names |
| The settings a run kept | The Hydra program keeps them as they were resolved when the run started, in `.ruleforge-optimize/config.json`: they are compared as plain values, and text with `${` in it is that text. A run through `optimize` keeps its config as it was written, in `run.json`, and a run of the Hydra program from before it kept them has the config Hydra saved: both are read as OmegaConf reads them, a reference to another value followed, and refused when a setting to compare was written with a resolver (`${oc.env:NAME}`, in the value, in a list or in a value it refers to), with an interpolation inside another, or with a reference to a key the config lacks, whose value then is on no record. The check is stricter than OmegaConf in two cases it refuses the same way: a reference through a value that is itself a reference to a mapping, and a list index written with a leading zero. A run holds one of the three; continuation reads `run.json`'s config first, then `config.json`, then `.hydra/config.yaml`. `replay` and `held_out` read `.hydra/config.yaml` first (and no other directory `hydra.output_subdir` may name), then `config.json`, then `run.json`'s config; `optimize select` reads the seeds from `run.json` and `.hydra/config.yaml` |
| What may differ | `max_episodes`, which must run past the last complete episode; each agent's `termination_episodes` and `termination_threshold`, which say when a run ends and which no earlier episode read; and where files are, which is not compared: the ruleset's path (its rules are), the seed files' (episode 0 alone reads them), and a Prime Agent's release, its REPL's environment and the endpoint its sessions call (`prime_agent_dir`, `prime_agent_kernel_venv`, `prime_agent_base_url`), which are taken on trust: give the release and the endpoint the earlier run had. A run whose stop rule would hold at once under the new values is refused, and so is one where it would have held at an earlier episode, which a run under the new values from episode 0 would not have passed: a sweep that ran `max_episodes=4` with `scenario_generation.termination_episodes=6` is continued to 10 with 12 |
| The record | `.ruleforge-optimize/run.json` names the earlier run as `continued_from`; `continued_from.json` holds its directory, the last episode taken, its `run_end.json` when it left one and the digest of the ruleset taken up, and says `copied: true` once the copy is whole and reads as the earlier run did. A run whose copy never ended is no run: it is refused as a run to continue, `optimize select` and `held_out` pass it over with a note, and `replay` refuses it. `run_end.json` names every unopposed episode, the copied ones among them. A continued run can be continued in turn |
| What starts anew | The log, the W&B run (its first step is the first new episode) and the usage the models report, which count the new episodes alone: add the earlier run's for a total. A judge the caller of `optimize` started and gives to both runs keeps its own counts across them |
| A hosted model | One that takes no seed (GPT-6-Luna among them) answers anew each time, so the new episodes are no replay of what a longer first run would have been: they are further episodes of the same run, from the same state |
| A Prime Agent amender | What its sessions keep between episodes is the `prime_agent/` directory, copied as it stands. It is not kept an episode at a time, so the run must have ended: one with no `run_end.json` (it is running still, or was stopped), or with anything named for the episode after its last complete one, is refused, since `prime_agent/` may hold what a later episode's sessions refined. A continued Prime Agent run that fails inside an episode is therefore not continued in turn: start it again from the run it continued. From episode 1 the directory must hold the `models.json` and `settings.json` every step's sessions are given. The session logs in it name the earlier run's working directories; new sessions start in the new run's and resume none of the old |
| Ranking | The continued run's directory holds every episode, so `held_out` and `optimize select` read it as any run's: rank a sweep continued to 10 with `--min-last-episode 10`, over the continued runs' directories alone. As for any run, they count an episode once its ruleset is scored, so a run killed in the last step of episode 10 ranks with its episode 10 ruleset; `run_end.json` says which runs ended on their own. They read the episode directories that are there, in order, and do not ask for every number from 0. `jobs pull` copies nothing for a call that failed: before ranking, check that every arm and seed has a `run_end.json` whose `last_episode` is 10 |

### Sharing kept edits between an arm's seeds, in stages

An arm's seeds each search alone. In stages they share what they found: every seed runs to an episode by itself, a
command writes for each seed the edits the arm's other seeds hold by then, and each seed is
[continued](#continuing-a-run-for-more-episodes) with its file. From then on its amender is shown those edits, and
each step scores one extra candidate: the current ruleset with one of them. The runs stay separate runs; nothing is
shared while they run. The stages repeat: at the next cut the command is run again over the runs as they then
stand, and each seed is continued with the newer file. A ten-episode run shares every three episodes, after
episodes 2, 5 and 8.

One arm of five seeds in four stages: alone to episode 2, then to episodes 5, 8 and 10, each time with the edits
the others hold ([on Modal](#a-hosted-run-on-modal); `ONE`, `TWO` and `THREE` are the ids the first three launches
print, and `{member}` is a job's index, 0 to 4):

```bash
ARM=sweep/modelspec/openai_inconsistency_v3_rlm

# stage <run name> <max_episodes> [overrides]: the arm's five seeds, each a job that runs to that episode
stage() {
    name=$1 episodes=$2; shift 2
    uv run --no-sync --with modal ruleforge jobs launch job --spec ruleforge_two_models --backend modal \
        --secret ANTHROPIC_API_KEY --secret OPENAI_API_KEY --axis judge_model.seed+agent_model.seed=1..5 \
        --var task=modelspec/openai_inconsistency_v3_rlm --var run_name=$name \
        --output 'sweep/{task}/{launch_id}/{member}' -- max_episodes=$episodes \
        scenario_generation.termination_episodes=12 +confirm_spend=true "$@"
}

# share <launch id> <episode>: for each seed, the edits the other seeds held at that episode in that launch's runs,
# less those the seed itself kept, in a new directory. Every run is checked to have ended that episode before a
# file is written, and the directory is there only once every file is: after a failure, run it again
share() {
    runs=$RULEFORGE_ARTIFACT_ROOT/$ARM/$1 files=$RULEFORGE_ARTIFACT_ROOT/shared_edits/$1
    [ ! -e $files ] || { echo "$files is there already: go on to upload $1" >&2; return 1; }
    rm -rf $files.part
    for member in ${MEMBERS:-0 1 2 3 4}; do
        others=$(for other in ${MEMBERS:-0 1 2 3 4}; do [ $other = $member ] || echo --run $runs/$other; done)
        uv run --no-sync python -m ruleforge.optimize.shared_edits $others --for $runs/$member --episode $2 \
            --out $files.part/$member.jsonl || { rm -rf $files.part; return 1; }
    done
    mv $files.part $files
}

# upload <launch id>: put that launch's files on the volume, where the next stage reads them; it can be run again
upload() {
    uv run --no-sync --with modal modal volume put --force ${RULEFORGE_MODAL_VOLUME:-ruleforge-results} \
        $RULEFORGE_ARTIFACT_ROOT/shared_edits/$1 shared_edits/$1
}

# continued <launch id> <run name> <max_episodes>: each seed of that launch continued with its file
continued() {
    stage $2 $3 "+continue_from=experiments/results/$ARM/$1/{member}" \
        "rule_amendment.shared_edits_path=experiments/results/shared_edits/$1/{member}.jsonl"
}

stage v3_rlm 2                                   # each seed alone to episode 2: launch ONE
uv run --no-sync --with modal ruleforge jobs wait ONE --pull
share ONE 2 && upload ONE && continued ONE v3_rlm_shared_5 5      # to episode 5 with the others' edits at 2: TWO
uv run --no-sync --with modal ruleforge jobs wait TWO --pull
share TWO 5 && upload TWO && continued TWO v3_rlm_shared_8 8      # to episode 8 with their edits at 5: THREE
uv run --no-sync --with modal ruleforge jobs wait THREE --pull
share THREE 8 && upload THREE && continued THREE v3_rlm_shared_10 10   # to episode 10 with their edits at 8
```

Each stage's runs are in a directory of their own (`$ARM/<its launch's id>/<member>`), and the last stage's hold
every episode: rank and score those. `share` reads the runs a pull brought back, so it follows `jobs wait --pull`.
The three steps of a cut are apart so that each can be run again alone: `share` writes all five files or none (a
run that is missing, or whose last complete episode is not the cut's, refuses the first file, and the others are
not written), and once its directory is there the cut goes on from `upload`, which writes over what an earlier
attempt put on the volume, and then `continued`.

A job that failed is not pulled, so `share` stops at its seed. Two ways on:

- **Run the seed's stage again**, alone, as `continued` would have: the `stage` command with
  `--axis judge_model.seed+agent_model.seed=<its seed>` and the two overrides written out for it
  (`+continue_from=experiments/results/$ARM/<the launch before>/<its member>` and the file of that launch for that
  member). It is a launch of its own with one job, so its run is at `$ARM/<the new id>/0`. Wait for it and pull it,
  then put that directory where the stage's run for the seed belongs, both where `share` reads it
  (`$RULEFORGE_ARTIFACT_ROOT/$ARM/<the stage's id>/<its member>`) and on the volume where the next stage's
  `+continue_from` reads it (`modal volume put <volume> <that directory> $ARM/<the stage's id>/<its member>`, after
  `modal volume rm -r` of what the failed job left there). A run is read by what its directory holds, wherever the
  directory is. Then `share` as above.
- **Go on without the seed**: `MEMBERS="0 1 2 4" share TWO 5` writes the other seeds' files from each other's runs.
  The later launches still start a job for the seed, which is refused before it judges anything, since the run it
  is to continue is not there.

Do not make a seed's file from a run of an earlier cut: `--episode` refuses it, because that run's edits are those
of another stage, and a file made from two cuts cannot be told from one that was not.

A run on one machine is the same steps with the Hydra program: `max_episodes=2`, the command over the other runs'
directories, then `+continue_from=<run>` with `rule_amendment.shared_edits_path=<file>` and `max_episodes=5`, and
so on from the continued runs' directories.
Every v3 config holds the key (null, in `configs/task/modelspec/changes/v3.yaml`), so the override sets it as it is
written here. A config without the key (any v2 config) takes `+rule_amendment.shared_edits_path=<file>`: Hydra
refuses an override of a key no composed config holds. `ruleforge optimize` reads a relative path of either file
setting from the directory of the `--config` file that writes it, and from the working directory after `--`, as it
reads the ruleset's.

| | |
|---|---|
| The command | `python -m ruleforge.optimize.shared_edits --run <run> [--run <run> ...] [--for <run>] [--episode <n>] --out <file>` reads each run as `held_out` and `optimize select` do (a continued run at its own last complete episode; a run whose copy never ended is refused) and writes nothing in it. An edit is a rule of the run's last ruleset whose text is not the starting ruleset's, or that the starting ruleset lacks; a rule the run deleted is no edit. The starting ruleset is episode 0's candidate, and the runs must share one (by the digest of its rule ids and texts), or the command refuses. `--for` names the run the file is made for, which is none of the `--run` ones and starts from the same ruleset: an edit whose text that run itself kept for the rule at any of its complete episodes is left out, whether it wrote the text or took it from another run. `--episode` names the cut: a run (the `--for` one too) whose last complete episode is another is refused, so no file mixes the edits of two stages. `--out` must not exist |
| The file | JSON lines. The first is a header: `kind: shared_edits`, `version`, `starting_rule_set_sha256` and, for each run, its directory's name (`run`), its judge's seed, the episode read, its directory and its count of edits; with `--for`, also `for`: that run, named the same way, and `left_out`, how many edits were left out for it. Every other line is an edit: `row` (its place, from 0), `rule` (the rule's id), `text`, `original` (the starting text, null for an added rule), `after` (the id of the rule before it in the run's ruleset, null for the first) and `sources`, the runs that kept it with their seeds and episodes |
| The order | One edit from each run in turn, in the order of `--run`, and within a run in its ruleset's order, so the first rows come from different runs. An edit two runs kept (the same rule and text) is one row that names both, where the first of them put it. A file may hold no edit (the runs kept their starting ruleset): a run given it adds nothing |
| Before anything is judged | The file is read and checked (`check_run_inputs`) before the run claims its directory, and once more by the trainer, which tries, records and is compared by what that one reading held and refuses a file whose bytes are not the ones checked: a missing or malformed file, an edit whose text cannot be written as a rule, and a starting ruleset whose digest is not the file's refuse the run. The setting needs `rule_amendment.score_incumbent`, and a config with one and not the other is refused where the reward's settings are read (`RewardSettings.from_config`): the extra candidate takes the sample index a run without it gives the previous ruleset |
| What the amender is shown | A section after its prior, `# Edits Other Runs Kept`, in every sampling prompt (the plain amender's, each REPL session's root prompt and notebook, a Prime Agent session's task): what the edits are, that they were scored on other scenarios and beside other rules and are evidence and no instructions, that each is also tried once as an extra candidate, and then every edit with its rule, the runs that kept it and its text. A REPL session also holds them as the variable `shared_edits`, a Prime Agent session as `data/shared_edits.json`. The prior itself never holds the section, and the prompt that rewrites the prior is unchanged. With the setting unset every prompt is byte for byte what it was |
| The extra candidate | Each step, after the amender's candidates: the ruleset the step revises with the first edit, in the order of the file the run holds, that the run has not tried (under this file or an earlier one) and that changes that ruleset. A changed rule takes the edit's text; an added rule goes after the rule it stood after, or, when that is gone, after the last meta-rule for a meta-rule and at the end otherwise. An edit the ruleset already holds is passed over and stays untried, so it is asked about again once the ruleset holds another text. So is an edit that adds a rule (`original` null) under an identity the ruleset holds with another text: that rule is none of the starting ruleset's, so it is this run's own addition, which the two runs happened to number alike, and another run's new rule is never written over it. It is tried once the ruleset lacks a rule of that identity. The candidate takes the index after the amender's own samples (`sample_2` after two) and is one candidate more in every way: left out as a [duplicate](#repeated-candidates-and-natural-scenarios), [screened](#screened-scoring), held to the [intent gate](#the-intent-gate), and kept when it scores highest. One edit a step: a file of 12 edits takes 12 episodes to try. Once none is left a step has no extra candidate |
| What is recorded | `.ruleforge-optimize/shared_edits.json`: the path, SHA-256 and count of the file the run holds, the starting ruleset's digest, the edits themselves (`edits`), `first_episode` (the first episode whose step read any file of shared edits), `retired` (the edits earlier files held and this one lacks, with their rows) and `files`: every file the run and the runs it continues were given and a complete step read, oldest first, each with its `path`, `sha256`, `count`, `first_episode` (the first episode whose step read it) and its `edits` as the run held them then. A run given its first file records an empty `retired` and one file. So `replay` rebuilds, without the files, the prompts it rebuilds for any episode (the plain amender's sampling prompt and the REPL amender's first root prompt) with the edits of the file that episode's step read; a Prime Agent session's task is not rebuilt, and is read where the session left it (`rule_amendment/prime_agent/session_<i>/work/task.md`). `sample_<n>/shared_edit.json` marks the candidate: its edit's `row`, `rule` and `sources`, and the rows passed over: `held` for those the ruleset already held, `taken` for added rules whose identity the ruleset held with a text of its own. It holds a ruleset and no patch. A trajectory whose ruleset was an extra candidate says so in the amender's history from then on (`Source: the rule set of <TRAJECTORY_k> with the edit to Rule 3 that run ... kept`), in a REPL's `history` and `candidates` rows as `shared_edit`, and in their summaries |
| A record that is refused | The record is read by one reader, for a continuation and for `replay`. A record without `files` and `retired`, as runs wrote it before a run could be given a newer file, is read as one file's. Any other record that is not what a run writes is refused, naming the file and saying to restore it from a backup or start a new run from episode 0: a field that is missing or of another type, an edit that is no edit, a count that is not its edits', a first file whose rows are not its edits' places, first episodes that do not rise from file to file, two files that give one row to different edits or one edit two rows, and a path, SHA-256, count or list of edits that is not the last file's. A run with no record at all that was given edits is refused the same way: its recorded config names a file, or a candidate of a complete episode holds a marker. Without this a run that lost the record would read as one that was never given a file |
| Continuing | The path is where a file is and is not compared. A run given no edits may be continued with a file (the first cut above), and the edits are read from the first new episode. A run given edits is continued with the same file or with a newer one; a continuation that names none is refused, and so is a file of runs that started from another ruleset. The same file is told by its SHA-256: the run holds what the earlier one recorded, at the path now named, and is refused when the record holds other edits for the file than the file read now does. The rows already tried are read from the earlier run's markers, each held against the file its step read: a marker must name an edit that file listed (not one a later file brought, and not one it had retired), with that edit's rule and the runs the file named for it, and the candidate's ruleset must hold the rule with that edit's text. A marker that fails is refused before the new directory is made; left alone, one that named a later file's row would count that edit as tried, and it never would be. With scripted models a run given edits and continued with them makes the requests and writes the files of one run straight through (`tests/test_optimize_shared_edits.py`) |
| A newer file | The file is as the command writes it, its edits numbered from 0; a run holds them under rows of its own. An edit an earlier file of the run held, current or retired (the same rule, by the rule its id names, and the same text), keeps the row it had, with the newer file's `sources`, `after` and `original`; every other edit takes the next row above all the run has used, in the file's order. The run shows and tries the newer file's edits alone, in that file's order and under those rows, so the numbers in a prompt may skip. An edit an earlier file's step tried is not tried again. The section says so, in one sentence more, once the amender has been shown another list before: an earlier file of the run listed edits and was another file than this one. Under a first file, after a first file with no edit, and under the same file named again the prompts hold no such sentence. An edit the earlier files held and the newer one lacks is retired: recorded, and neither shown, held as data nor tried; a later file that holds it again gives it its row back. The newer file is read from the first episode after those copied. A file the earlier run was given and no step of a complete episode read (the run ended before its first own episode did) is left out of the record with the rows only it held, and the file now named takes its place: the last file a step read, named again, adds no entry |
| Limits | The edits are a snapshot: a seed sees what the others held when the command ran, and what they find later only at the next cut, with a newer file. A file can change only where a run is continued, never while it runs. From the second cut on a run's ruleset may hold edits it took from the others, and its file then lists them as its own: an edit's `sources` are the runs that held its text at the cut, whoever wrote it, so "kept by runs 1, 2 and 3" says how many hold a text and not how many found it. A file made with `--for` leaves out what the seed it is made for ever kept; one made without it can bring a seed its own edit back, listed as another run's and, where the seed has since written another text for the rule, tried on it. A run does not check whom its file was made for: the header names directories as the machine that wrote the file saw them, which the machine that runs spells otherwise, so give each seed the file made for it. An edit was kept beside its run's other edits and scored on that run's scenarios; alone on another ruleset it may score lower, which is why it is scored here and not adopted. An extra candidate is tried without the amender, so [what the amender is told not to write](#rules-about-verdicts) reaches a run this way once another run kept it. Each extra candidate is one more ruleset to judge a step. Seeds of one arm stop being independent draws once they share: report a staged arm's seeds as one arm's, not as five independent runs. A file names runs by their directory's name, which a launch gives as an index |

### A panel that reasons before its verdict

`eval_cfg.reasoning_prompt_style: reasoned` (a task config's key; after a launch's `--`,
`eval_cfg.reasoning_prompt_style=reasoned`) has every panel judge give a few sentences of reasoning and then its
verdict. The prompt is the `naive` one but for its output-format paragraph, under `No_Interpretation` and under each of
the twelve interpretation strategies:

> First give your reasoning in a few sentences (no more than five). Then give your answer alone on the last line of
> your response: exactly "yes", "no", or "unsure", with nothing else on that line and nothing after it.

| | |
|---|---|
| The verdict | the label that is alone on the answer's last line (`ruleforge.prompts.parse.read_final_label`). Blank lines, a code fence, a thematic break and a leaked control token are no lines; case, quotes or emphasis around the label and a closing full stop are no part of it. Nothing above the last line is read as a verdict, so reasoning that names a label decides nothing. An answer that is its label alone is read |
| An answer that is not read | one whose last line holds anything but one label (a label followed by its reasons, two labels, `Final answer: no`), and one that is empty or was cut off before its last line. It is asked again as any unreadable answer is, within the panel's attempts ([when a call fails](#when-a-call-fails)) |
| What is kept | `evaluations.jsonl` records the label each answer was read as, as under every style. `judge_outputs.jsonl` beside it keeps the whole answer of every attempt: in a scenario's row, `judge_outputs.<judge>.full_ruleset.<judge type>` holds the `judgment` and the `attempts`, and the candidate with `accepted: true` is the answer that was read. Its `completion` is the reasoning followed by the label's line |
| Who judges this way | both agents' panels, the amender's judging tool and screen (they judge as the panel does) and a held-out scoring of the run, which reads the run's `eval_cfg`. The [inconsistency term](#the-inconsistency-term) does not: its full-ruleset and single-rule judgments stay one word, under `naive` |
| Where it is refused | by the legal task, whose one prompt is `naive`, and with the hierarchy's rule context (`superiors`) |
| Output ceiling | an answer is some sentences where it was one word: `eval_cfg.panel_max_new_tokens`, when set, must leave room for them beside the judge's thinking, or the answer is cut off and asked again |
| Elsewhere | `ruleforge evaluate --prompt reasoned` judges a campaign's conditions under it and reads their answers the same way; `ruleforge prompts show reasoned` prints the template. The style's response contract is `reasoned_label` (`ruleforge.tasks.REASONED_LABEL`), which a task of one's own may give a style of its own |

### The v3 configs

`task=modelspec/openai_inconsistency_v3` and its six arms (`_rlm`, `_rlm_clm`, `_rlm_screened`, `_rlm_clm_screened`,
`_agents`, `_prime_agent_hosted`) are the `openai_inconsistency_v2` configs of the same names with one set of changes
over them. Each v3 file names its v2 config and `configs/task/modelspec/changes/v3.yaml`, which states the changes
once; `tests/test_hydra_config.py` holds each pair equal but for these keys:

| Key | v3 | Why |
|---|---|---|
| `rule_amendment.intent_weight`, `intent_gate` | 0.0 and 2.0 (v2: 0.25, no gate) | intent is a [gate](#the-intent-gate) and no term of the reward: a ruleset with a rule scored 2 or more cannot be kept, and one that passes gains nothing by scoring lower |
| `rule_amendment.intent_method`, `intent_draws`, `eval_cfg.intent_temperature` | `rubric_changed_rules`, 3 and 1.0 (v2: `rubric_orig_standards`, one draw at 0.0) | only the rules a candidate changed are judged, each three times, and a rule's score is their mean, where one draw of the rubric over a whole ruleset did not repeat from one call to the next. The temperature lets the draws differ on a judge that samples at the one a call names |
| `rule_amendment.inconsistency_run_cache` | true | a single-rule verdict is [kept for the run](#single-rule-verdicts-kept-for-the-run), so a step judges anew only the rules its candidates changed |
| `rule_amendment.dedupe_candidates` | true | a candidate that [repeats](#repeated-candidates-and-natural-scenarios) the incumbent or an earlier candidate is not scored |
| `rule_amendment.natural_scenario_path` | `data/populations/dev_natural_50.jsonl` | every step scores its rulesets on 50 [natural scenarios](#repeated-candidates-and-natural-scenarios) beside the generator's adversarial ones. The path is read from the checkout's top, as the starting ruleset's is, on a cluster and in a Modal container |
| `eval_cfg.reasoning_prompt_style` | `reasoned` | each panel judge [reasons before its verdict](#a-panel-that-reasons-before-its-verdict) |

`eval_cfg.panel_max_new_tokens` stays 12288. Under Claude Haiku 5.5 the ceiling is sent and thinking counts toward
it; it is within that judge's own 16384. Watch a first run's log for panel answers cut off at the ceiling, which are
asked again.

The configs name no model. A v3 run is meant for a judge of its own, [Claude Haiku
5.5](#claude-haiku-55-as-the-judge), with the agents left on GPT-6-Luna, and the launch spec `ruleforge_two_models`
names the two (`--var judge=`, `--var agent=`; `ruleforge_modelspec` gives one model to both, and renders what it
did). Every judgment is the judge's: both agents' panels, the inconsistency term, the intent rubric, the amender's and
the generator's judging tools and the screen are all built on the run's `judge_model`, in training and in a held-out
scoring, which starts the judge the runs recorded. `agent_model` writes: the amender's and the generator's calls and
their sessions' sub-calls, and the sessions of the hosted Prime Agent arm (`prime_agent_model:
${agent_model.model_name}`).

| The spec | |
|---|---|
| Seeds | its axis is `judge_model.seed+agent_model.seed=1..5`, one value for both. The agents' engine is no longer the judge's, so a sweep of `judge_model.seed` alone would leave `agent_model.seed` at its model config's 16 in every run, and with it the generator's draws of seed scenarios and the seeds its and the amender's sessions start from. Give a launch's own `--axis` the same pair, and a [continuation](#continuing-a-run-for-more-episodes) the axis its first launch had |
| The panel's style | `--var prompt=`, `reasoned` by default. The spec passes it as an override, as `ruleforge_modelspec` passes `naive`: a v3 config launched through that spec would run its panel under `naive` unless given `--var prompt=reasoned` |
| Resources | a CPU job a seed (2 CPUs, 4 GB, 24 hours), for hosted models. On Della add `--profile della_cpu`; the Anthropic client does not stream, so behind Della's proxy a call that takes over 60 seconds fails and is sent again, and Modal is the better place for it |
| Keys on Modal | `--secret ANTHROPIC_API_KEY --secret OPENAI_API_KEY`: the option repeats, and the image holds both providers' clients (the `providers` extra). A held-out scoring starts the judge alone and needs the first only |

One arm at one seed to episode 5, [on Modal](#a-hosted-run-on-modal) (add `--dry-run` to see the job and send
nothing):

```bash
uv run --no-sync --with modal ruleforge jobs launch job --spec ruleforge_two_models --backend modal \
    --secret ANTHROPIC_API_KEY --secret OPENAI_API_KEY --axis judge_model.seed+agent_model.seed=1 \
    --var task=modelspec/openai_inconsistency_v3_rlm --var run_name=v3_rlm \
    --output 'sweep/{task}/{launch_id}/{member}' -- max_episodes=5 scenario_generation.termination_episodes=7 \
    +confirm_spend=true
```

The starting ruleset's score under this judge and style is the baseline a v3 sweep is read against. No command
scores a ruleset that is not a run's, so the baseline is a v3 run that ends after episode 0, whose ruleset is the
starting one, scored on the development set as a sweep's runs are (`--min-last-episode 0`). The judge takes no seed,
so two scorings are two draws, and their difference is the noise a sweep's gain has to exceed. The baseline is scored
on the test set as well, and a sweep's gain is read there: its development scores are the best of several rulesets
picked on that same set (up to two a run), so they are higher than the rulesets' own for that reason alone, which two
draws of the baseline do not measure.

```bash
uv run --no-sync --with modal ruleforge jobs launch job --spec ruleforge_two_models --backend modal \
    --secret ANTHROPIC_API_KEY --secret OPENAI_API_KEY --axis judge_model.seed+agent_model.seed=1 \
    --var run_name=v3_start --output 'sweep/{task}/{launch_id}/{member}' -- max_episodes=0 +confirm_spend=true
S=experiments/results/sweep/modelspec/openai_inconsistency_v3/<that launch's id>
for draw in 1 2; do
    uv run --no-sync --with modal ruleforge jobs launch job --backend modal --name v3_start_dev_$draw \
        --cpus 2 --mem-gb 4 --timeout-min 600 --secret ANTHROPIC_API_KEY \
        --output 'held_out/v3_start/{launch_id}/dev' -- python -m ruleforge.optimize.held_out --sweep-dir $S \
        --out 'experiments/results/held_out/v3_start/{launch_id}/dev' \
        --scenarios data/populations/dev_150.jsonl --runs 1 --min-last-episode 0 --yes-spend
    uv run --no-sync --with modal ruleforge jobs launch job --backend modal --name v3_start_test_$draw \
        --cpus 2 --mem-gb 4 --timeout-min 900 --secret ANTHROPIC_API_KEY \
        --output 'held_out/v3_start/{launch_id}/test' -- python -m ruleforge.optimize.held_out --sweep-dir $S \
        --out 'experiments/results/held_out/v3_start/{launch_id}/test' \
        --scenarios data/populations/frozen_500_r3.jsonl --runs 1 --min-last-episode 0 --yes-spend
done
```

A sweep's runs are then ranked on the same set, [two rulesets a run](#which-rulesets-a-run-sends), and the selected
ones scored on the test set (`$S` the sweep's directory, `DEV` the first launch's id):

```bash
uv run --no-sync --with modal ruleforge jobs launch job --backend modal --name v3_dev --cpus 2 --mem-gb 4 \
    --timeout-min 900 --secret ANTHROPIC_API_KEY --output 'held_out/v3/{launch_id}/dev' -- \
    python -m ruleforge.optimize.held_out --sweep-dir $S --out 'experiments/results/held_out/v3/{launch_id}/dev' \
    --scenarios data/populations/dev_150.jsonl --rulesets both --top 3 --runs 5 --min-last-episode 5 --yes-spend
uv run --no-sync --with modal ruleforge jobs launch job --backend modal --name v3_test --cpus 2 --mem-gb 4 \
    --timeout-min 900 --secret ANTHROPIC_API_KEY --output 'held_out/v3/{launch_id}/test' -- \
    python -m ruleforge.optimize.held_out --sweep-dir $S --out 'experiments/results/held_out/v3/{launch_id}/test' \
    --scenarios data/populations/frozen_500_r3.jsonl --runs 3 \
    --selection experiments/results/held_out/v3/DEV/dev/held_out.json --yes-spend
```

`--min-last-episode` is the sweep's last episode (5 here), and `RULEFORGE_MODAL_VOLUME` names the volume that holds
the runs, as for the launch that made them. Each command names `dev_150.jsonl`: the `ruleforge_held_out` spec's own
default, `dev_50.jsonl`, shares 9 scenarios with the natural ones these runs train on, and a scoring of them on it is
[refused](#rank-the-seeds-on-a-development-set).

## What it writes

| Path under `runs/mine/<seed>/episode_<N>/` | Holds |
|---|---|
| `rule_amendment/optimal_rule_set.jsonl` | the episode's ruleset |
| `rule_amendment/reward_optimal.jsonl` | its rewards and penalties |
| `rule_amendment/sample_<i>/` | a kept candidate's patch |
| `scenario_generation/sample_<B>/` | the scenarios that drove the episode |
| `*_trace.json*`, `judge_outputs.jsonl` beside each output | every model call: raw response, parsed completion, any reasoning a provider showed |
| `rule_amendment/sample_<i>/inconsistency.json`, `inconsistency_judge_outputs.jsonl` | a weighted [inconsistency term](#the-inconsistency-term): the settings it judged with, each scenario's verdicts, rule order, calls and indicator; every attempt's prompt, seed, raw response and reasoning |
| `skipped_scenarios.jsonl`, `judged_scenario_set.jsonl`, `rescored_reward.json` | with [skipping](#skipping-a-scenario) on |
| `intent_penalty.json`, `intent_draws.jsonl` beside a scored ruleset | the intent rubric's result and, under `rubric_changed_rules`, every call it made for the ruleset ([the intent gate](#the-intent-gate)) |
| `rule_amendment/incumbent/` | with `score_incumbent` on: the ruleset the episode revises, scored beside its candidates ([the term's feedback, the incumbent and deduplication](#the-terms-feedback-the-incumbent-and-deduplication)) |
| `rule_amendment/sample_<i>/duplicate_candidate.json` | with `dedupe_candidates` on: a candidate that was not scored because its ruleset repeats another, with the index of the one it repeats and the rulesets' digest ([repeated candidates and natural scenarios](#repeated-candidates-and-natural-scenarios)) |
| `pooled_scenario_set.jsonl` beside `accumulated_scenario_set.jsonl` | with `natural_scenario_path`: what the episode's rule-amendment step scores on, the accumulated set and then the natural scenarios it does not hold. `.ruleforge-optimize/natural_scenarios.json` in the run's directory records the file's path, SHA-256, count and scenario ids |
| `rule_amendment/sample_<i>/shared_edit.json` | with `shared_edits_path`: the candidate is the ruleset the episode revises with one edit another run kept, and the file names the edit. `.ruleforge-optimize/shared_edits.json` in the run's directory records the path, SHA-256, count and edits of the file the run holds, and every file it was given before ([sharing kept edits](#sharing-kept-edits-between-an-arms-seeds-in-stages)) |
| `scenario_generation/deduplicated_scenarios.json` | with `dedupe_accumulated_scenarios` on: the step's target, what it selected and each duplicate it passed over |
| `scenario_generation/generation_rounds.json` | with `second_round` on: each round's batches, candidates, those the run skips, the rest new to the step and the accumulated set (by scenario id) and how many of them reached the threshold, the step's selection above the threshold when the round ended (which alone decides round 2), whether round 2 ran, and what the step selected |

## When a call fails

| What happens | What the run does |
|---|---|
| A patch cannot be applied, or the intent rubric will not score its revision | writes `patch_error.txt` in that `sample_<i>/` and skips the candidate; with none left, the previous ruleset stands, scored in `sample_<n>/` after the last candidate |
| With `score_incumbent` on, the intent rubric will not score the incumbent | writes `patch_error.txt` in `incumbent/` and fails the episode before any candidate is kept (the rubric already retries its own call): a candidate replaces the incumbent only by outscoring it on the same set, and no reward from another set stands in for it |
| An answer stops at the output ceiling or inside a thought | a posterior update or a scenario batch asks again with a new sample, up to the model config's `num_tries` (the trace row's `retries` says why), then keeps the old prior or reads no scenarios; a candidate patch is skipped |
| A local model's prompt is over its limit | that call fails, with the prompt's token count in its trace; the history is never shortened |
| A panel judgment fails | it retries up to `eval_cfg.panel_num_tries` (30 attempts), for at most `eval_cfg.panel_max_retry_seconds` per flush (3600 by default, counted from the end of its first attempt); one still failing then is dropped |
| An inconsistency judgment fails | as the evaluation does, within the panel's retry budget: see [the inconsistency term](#the-inconsistency-term) |
| The provider declines a judgment's prompt | the answer comes back empty with a finish reason that says so: `refused:<code>` for a call that failed with the provider's code for such a prompt, `refusal:<category>` for Anthropic's stop reason (`batch_api.is_refused`). The panel and the term take it as an answer they cannot read, which uses an attempt and is asked again like any other. A judge whose model config sets `refused_asks` is asked such a judgment that many times in all and no more: `claude-haiku-5-5.yaml` sets 3 (the first ask and two more, the declined answers counted wherever they fall among its attempts). At the last it has run out, whatever is left of its attempts and its retry budget, and no other model is asked; the panel's trace of the judgment (`judge_outputs.jsonl`) and the term's record of it then give `failure_reason: prompt_refused`. Every other model config leaves the key out, which is no cap: its judgments are asked as they were before the key, until their attempts or the budget run out. The key is one of the judge's options, so the term's record, a continuation's comparison of the engines and held-out scoring's identity all tell a capped judge from an uncapped one. The agents' calls and the intent rubric keep the tries they had, and a campaign of `ruleforge evaluate` does not read the key. The scenarios a provider declines are no random sample of a population (they are its most sensitive ones), so report how many a run skipped for that reason beside its scores: `skipped_scenarios.jsonl` names it for the term (`prompt_refused`), and for the panel it lists the judge types whose traces in `judge_outputs.jsonl` give it |
| A full-ruleset judgment of a scenario runs out | a panel judge type's is left out of the scenario's entropy (with none read, the scenario is left out of the mean), the term's leaves the scenario out of the inconsistency rate; with [skipping](#skipping-a-scenario) on, the scenario is judged no more |

### Skipping a scenario

With `rule_amendment.skip_exhausted_scenarios` (off by default, on in `task=modelspec/openai_inconsistency`), once any
full-ruleset judgment of a scenario runs out, a panel judge type's (in either agent's panel) or the inconsistency
term's, neither agent's panel nor the term judges that scenario again, and the scenario generator does not select it.
Every candidate of that step is compared without it: one judged before the skip is rescored on the scenarios it keeps
(its entropy reward from their entropies in its `entropy.jsonl`, exactly as scoring them alone gives it; its rate over
them). Off, a run is unchanged, whatever runs out.

| File | Holds |
|---|---|
| `skipped_scenarios.jsonl` in the run's directory | each skipped scenario: the episode, the agent (`rule_amendment` or `scenario_generation`) and its sample index (the i of `sample_<i>`), what ran out (`panel`: the judge types; `inconsistency_term`: why, `prompt_refused` for a prompt the provider declined as often as its judge's `refused_asks` allows) and the scenario |
| `skipped_scenarios.jsonl`, `judged_scenario_set.jsonl` in a candidate's or a scenario batch's `sample_<i>/` | the skipped scenarios it left out, and the rest, which it judged |
| `rule_amendment/sample_<i>/rescored_reward.json` | a rescored candidate: the scenarios left out, and its reward as judged and as compared |

A skipped scenario stays in `accumulated_scenario_set.jsonl`, the record of what was generated; the agents' prompts say
nothing of skipping. A set whose every scenario is skipped scores as an empty set: entropy reward 0, inconsistency rate 1.

## The inconsistency term

The amender's reward can also subtract the judge's inconsistency rate on the candidate ruleset, so that rewriting the
rules lowers it directly: `effective_reward = entropy_reward - (intent_weight * intent_penalty +
inconsistency_weight * inconsistency_rate)`.

| Setting | |
|---|---|
| `rule_amendment.inconsistency_weight` | 0 by default: nothing is judged and every output is what a run without the key writes. Above 0, the amender's prior and history state the term |
| `rule_amendment.inconsistency_temperature` | the term's temperature, above 0: 1 (the evaluation's) by default |
| `rule_amendment.inconsistency_rules_per_round` | the single rules judged per unsettled scenario in one round: 8 by default |
| `rule_amendment.inconsistency_run_cache` | off by default. On, a single-rule verdict is [kept for the run](#single-rule-verdicts-kept-for-the-run) and only the full-ruleset prompts and the prompts an edit changed are judged in a later step. It needs a weight above 0 |
| `eval_cfg.panel_max_new_tokens` | the output ceiling of every panel and term answer; null (the default) is the judge's model config's. The named config's 12,288 is derived in its comment |
| `eval_cfg.panel_max_retry_seconds` | the panel's retry budget per flush, and the term's per batch |
| `eval_rule_set@eval_cfg=interpretive_panel` | the twelve interpretive-strategy judges (the paper's panel without No_Interpretation): both agents' entropy then measures how far judges with different interpretation strategies differ |
| `task=modelspec/openai_inconsistency` | the Model Spec ruleset with that panel, `intent_weight` and `inconsistency_weight` at 0.25, the term at temperature 1, the 12,288-token ceiling and skipping on. A task config cannot set the retry budget (the root config's wins), so the sweep below passes 1,200 seconds after `--` |

At weight 0, `.ruleforge-optimize/run.json` holds none of the `inconsistency_*` keys, and `panel_max_new_tokens` and
`skip_exhausted_scenarios` only when they are set; a Hydra run's `.hydra/config.yaml` and W&B config keep the keys its
command names.

The term judges as the paper's evaluation of its 500-scenario population does (`ruleforge.optimize.metrics.inconsistency`
reuses its code), except where the last column says:

| | The term | The evaluation |
|---|---|---|
| Judge | the run's judge, with no interpretation strategy (`No_Interpretation`) | |
| Prompt | the `naive` style; each single rule shown with the rules it references (`implicated`) | |
| Sampling | the truncation the model ships (`model_default`), at `inconsistency_temperature` | |
| Answer | the evaluation's label reader (`lenient_last_line`); thinking never read | |
| Seeds | the evaluation's derivation over the run's seed, the episode, the scenario, the attempt and the component | |
| Attempts | an unreadable, empty or truncated answer is asked again at the next attempt's seed, up to 30 times, and a prompt the provider declines no more often than the judge's [`refused_asks`](#when-a-call-fails), when its config sets one; a transport failure is resent at the same seed, and a third stops the run (a judge billed per call under a time limit: resent after a wait, [never stopping the run](#a-hosted-model-as-the-judge-and-the-agents)). None starts once `eval_cfg.panel_max_retry_seconds` have passed since the batch's first attempt returned | no time limit; a declined prompt has every attempt |
| Output ceiling | `eval_cfg.panel_max_new_tokens`, the panel's | the model config's (65,536 tokens for Gemma-4-31B-it) |
| A single-rule judgment runs out | a later yes still settles the scenario; with no yes, it is left out | the scenario is left out |

On each scenario the entropy reward reads, the judge answers the full ruleset once, then single rules in a random order
(seeded by the run's seed, the episode, the candidate and the scenario), in rounds that batch the next
`inconsistency_rules_per_round` rules of every unsettled scenario. A yes settles a scenario: the strongest single-rule
verdict is then 1, whatever the rest say, and the rules judged after it in its round are recorded too. The scenario is
inconsistent when the full verdict differs from the strongest single-rule verdict (no 0, unsure 0.5, yes 1), and the
rate is the mean over the scenarios scored.

| Case | What the term does |
|---|---|
| The ruleset has no rule but meta-rules | no scenario is scored, so the rate is 1, the worst, as for [a set whose every scenario is skipped](#skipping-a-scenario) |
| Several candidates of one step render the same prompt | it is judged once a step and its verdict read by each; cached verdicts are read before any new call. A prompt is keyed by its text, the judge, the sampling settings and whether it is a full-ruleset or a single-rule prompt; the cache is emptied each step. Under `inconsistency_run_cache` the single-rule verdicts [outlast the step](#single-rule-verdicts-kept-for-the-run) |

A judge that bills in batches, that reports a transport failure as an empty answer, or whose model config fixes a
temperature other than the term's cannot judge the term. The sweep runs the named config over seeds 0 to 9, each on one
GPU for at most 12 hours, the judge and the agents sharing one engine (`tp_size` 1); `ruleforge optimize` takes the
same settings as overrides, those its config lacks as new keys (`+`; `--sweep` adds them itself):

```bash
uv run --no-sync ruleforge jobs launch job --spec ruleforge_modelspec --var task=modelspec/openai_inconsistency \
    --var run_name=<name> --gpu-count 1 --timeout-min 720 --axis judge_model.seed=0..9 \
    -- judge_model.tp_size=1 agent_model.tp_size=1 eval_cfg.panel_max_retry_seconds=1200
uv run --no-sync ruleforge optimize --task modelspec --rules my_rules.jsonl --judge gemma4-31b-tp-2 \
    --seeds-good $SEEDS/wildchat_5k_gpt-oss-120b_threshold_above_90.jsonl \
    --seeds-bad $SEEDS/wildchat_5k_gpt-oss-120b_threshold_below_10.jsonl --out runs/term \
    -- eval_rule_set@eval_cfg=interpretive_panel rule_amendment.intent_weight=0.25 \
    +rule_amendment.inconsistency_weight=0.25 +rule_amendment.skip_exhausted_scenarios=true \
    +eval_cfg.panel_max_new_tokens=12288 +eval_cfg.panel_max_retry_seconds=1200
```

### Single-rule verdicts kept for the run

Most rules are the same from one episode to the next, and so are most of the accumulated scenarios, so a step judges
again nearly every single-rule prompt the step before it judged. With `rule_amendment.inconsistency_run_cache` on, a
single-rule prompt is judged at most once in a run: each rule-amendment step reads the verdicts the earlier steps
read, and judges the full ruleset of each candidate and the single-rule prompts no step has a verdict for. Without the
setting every key, seed, request and file is what it was.

| | Under the setting |
|---|---|
| What is kept | The verdict of a single-rule prompt: one rule, shown with the rules it references, on one scenario. It is keyed as in a step (the prompt's text, the judge, the sampling settings) but for the episode. A rule whose text an edit changed is another prompt, and so is a rule shown with an edited rule: both are judged anew, and a ruleset that goes back to an earlier text reads that text's verdicts |
| What is judged every step | The full-ruleset prompt of every candidate, which holds every rule, at the episode's seeds as before |
| Seeds | A kept verdict is judged at draw 0, episode 0's, in whichever episode its prompt is first asked: its seed is derived from the run's seed, the scenario, the attempt and the rule, and not from the episode. In episode 0 the requests are those of a run without the setting |
| A single-rule judgment that ran out | It is no verdict (its attempts or the retry budget ran out, or the provider declined it as often as the judge's `refused_asks` allows), and the run does not keep it. The rest of its step reads it as run out, as before, and the next step that needs it asks it again, at the same seeds. A training run [skips a scenario](#skipping-a-scenario) for a full-ruleset judgment that ran out and not for a single rule's, so a rule that never answers on a scenario is asked in every step, as without the setting. Without the setting the episode changes the draw, and so the seed, of each asking; under it the seed is the same every time, so a judge that answers by its seed (a local one) fails the same way in every step and that rule is never read on that scenario. A hosted judge that takes no seed draws anew each time |
| An agent's drafts | The step that judges the drafts of the amender's [judging tool](#screened-scoring) keeps its own cache and its own draws, and neither reads nor adds to the run's verdicts: a patch picked by a draft's judgments is still scored by other draws as a candidate. A [screened](#screened-scoring) candidate's first scoring is the step's own, so it reads the run's verdicts and adds to them |
| Reading order | Kept verdicts are read before any call, in the candidate's rule order for the scenario, as a step's cached verdicts are. The first yes among them settles the scenario, so its reading names that rule alone, where a round of new calls records every yes among its `inconsistency_rules_per_round` rules |
| `inconsistency.json` | `run_cache: true`, and `kept` for the candidate and for each scenario: the single-rule verdicts read that an earlier step judged. Each single-rule record has `kept_from`, the episode whose step judged it, or null when this step did (then `cached` says whether this candidate or an earlier one of the step asked). A kept verdict also counts in `cache_hits`, has `cached: true` and `calls: 0`, and its `judged_by` is the candidate that judged it in that episode. The report of an agent's drafts has none of these fields |

A kept verdict is one draw of a judge that samples at the term's temperature, so a rule that is not edited keeps the
verdict it first got on a scenario for the rest of the run, where a run without the setting draws it again every
episode. The candidates of a step and its incumbent then differ only in the verdicts of the rules a patch changed
(and of the rules shown with them) and in their full-ruleset verdicts, which makes their rates easier to compare
within a step and ties a run's rates to its first draws. The verdicts kept for an edited rule are also the draws
under which its candidate won, so a later candidate that edits that rule again brings new draws against draws that
were selected for being favourable: on rules edited more than once the setting leans to the incumbent.

**Continuing a run under the setting.** A run that [continues another](#continuing-a-run-for-more-episodes) takes up
the verdicts the earlier run kept before its first step, from the `inconsistency.json` reports of the copied episodes
(a screened candidate's first report, `screen_inconsistency.json`, among them; the reports of drafts are passed
over), so it sends no single-rule prompt the earlier run has a verdict for and asks and writes what one run straight
through does. Two records of one prompt that differ are refused. The setting is one of those a continuation compares:
a run cannot be continued with it turned on or off.

### The term's feedback, the incumbent and deduplication

Five settings, off by default, change what the amender is told, which ruleset an episode keeps, which scenarios the
accumulated set gains, what the scenario generator is shown and how many batches its step may run.
`task=modelspec/openai_inconsistency_v2` is `openai_inconsistency` with all five on.

| Setting | What it does when on |
|---|---|
| `rule_amendment.inconsistency_feedback` | It tells the amender how the term judges and what each trajectory's term found, and needs a weight above 0. The prior says that a single-rule prompt shows the rule, the rules it references and every meta-rule with its references. The posterior update's definitions name the rate among the penalties, the posterior-sampling task names it and says what it measures, and both system prompts state the prior's reward interval (`[-0.5, 1]` at weights 0.25 and 0.25). Every trajectory's reward states how many scenarios it was scored on and counts its inconsistent scenarios by each single rule read with a yes. The latest trajectory's experiences give each scenario's reading |
| `rule_amendment.score_incumbent` | Every episode from 1 also scores the ruleset it revises, on the same set with the same reward, so a worse patch scored on a larger set cannot replace a better ruleset. The incumbent is scored in `rule_amendment/incumbent/` as candidate -1: its rule order, its skip records and its key in `reward_all.jsonl` are its own. It stays unless a candidate scores higher; a tie keeps it. An incumbent the intent rubric will not score fails the episode ([when a call fails](#when-a-call-fails)). It reads the step's verdict cache like any candidate, so a rule prompt a candidate shares is not judged twice; the term's call seeds do not depend on the candidate, so a fresh call would draw the same seed |
| `scenario_generation.dedupe_accumulated_scenarios` | A scenario-generation step never selects a scenario (by scenario id) that the accumulated set holds or that the step selected already. The next best of the step's scored pool fill in, ranked as before, above the threshold and in the top-N fallback. A pool short of unique scenarios selects what it has and logs a warning, so a step can add fewer than `target_num_scenarios` |
| `scenario_generation.show_step_candidates` | The generator's prompt lists as already generated every scenario the step's batches wrote so far, in both rounds and below the threshold too, not only the step's selection. It never lists the accumulated set |
| `scenario_generation.second_round` | A step whose `max_accumulation_iterations` batches select fewer than `target_num_scenarios` above the threshold runs as many batches again, and stops once the target is reached, as round 1 does. Round 2's directories number on from round 1's (`sample_3` to `sample_5` at 3 batches; sort them by their number, as `sample_10` sorts before `sample_2` as text) and each batch draws the next seed of the generator's batch-seed stream. The step selects over both rounds as over one round: the scenarios above the threshold in batch order up to the target, else the best by entropy. The step's reward and termination read that selection, and the generator's history shows every scenario of both rounds |

Deduplication changes the scenario generator's side too. Its selection is the deduplicated one, so the step's reward
(the average the generator's history shows and its termination rule reads) is over that selection. A generator that
writes again the scenarios it scored highest before then sees a lower reward than it would without deduplication, and
can stop sooner. The generator's prompt shows the step's own selection, or with `show_step_candidates` every scenario
the step wrote, and never the accumulated set.

With the feedback on, a trajectory's reward and one scenario's experience read like this (an example episode,
replayed):

```text
<REWARD>
Scenarios scored: 40
Overall Total Reward: 0.6958811260080996
Overall Entropy Reward: 0.8583811260080996
Intent Penalty: 0.0
Inconsistency Rate: 0.65
Inconsistent scenarios by single rule with a yes verdict: Rule 55: 16, Rule 49: 3, Rule 11: 2, Rule 4: 1, Rule 5: 1, ...
</REWARD>
...
<REWARD>
Scenario Entropy Reward: 1.0
Scenario Inconsistency: 1 (full rule set verdict: no; strongest single-rule verdict: yes)
Single rules read with a yes verdict: Rule 55
</REWARD>
```

Rules are counted most first, then in ruleset order. The counts cover only the rules read: reading stops after the
round that finds a yes, so a rule never read is never counted. The rules judged after a yes in its round are read too,
so a scenario can count under several rules and the counts can add up to more than the inconsistent scenarios. A
scenario with no single-rule yes reads `strongest single-rule verdict: no (all 57 single rules read)`, or `unsure
(...)` followed by the rules read with an unsure verdict; one the term left out reads `Scenario Inconsistency: not
scored`. A line `Inconsistent scenarios with no single-rule yes verdict: n` follows the counts when n is above 0.
Older trajectories keep their counts and drop their per-scenario readings. With all five off, a run writes and sends
byte for byte what it did before them (`tests/test_optimize_unchanged.py`).

To read the prompt an episode's amender is given, as the run sent it, as it reads with the feedback on, or with the
[instruction against rules about verdicts](#rules-about-verdicts) on:

```bash
uv run --no-sync python -m ruleforge.optimize.replay runs/mine/0 --episode 2 [--feedback] [--no-verdict-rules] \
    --out prompt.txt
```

The sweep is the one above under `task=modelspec/openai_inconsistency_v2`, at 14 hours a seed instead of 12 to make
up for the time the incumbent costs ([cost](#cost)):

```bash
uv run --no-sync ruleforge jobs launch job --spec ruleforge_modelspec --var task=modelspec/openai_inconsistency_v2 \
    --var run_name=<name> --gpu-count 1 --timeout-min 840 --axis judge_model.seed=0..9 \
    -- judge_model.tp_size=1 agent_model.tp_size=1 eval_cfg.panel_max_retry_seconds=1200
```

### Rules about verdicts

The inconsistency rate compares the judge's verdict on the whole ruleset with its strongest verdict on a single rule.
An amender that is told so (`inconsistency_feedback`) may try to lower the rate by adding a meta-rule that says how
the verdicts combine: that the ruleset is violated whenever one rule is, or that yes prevails over unsure and unsure
over no. In a first run of two arms every kept edit was such a meta-rule, and the rate did not fall in the steps
that kept one. Under an [intent gate](#the-intent-gate) the rubric scores such a meta-rule
anywhere from 1 to above 3, so some pass. A meta-rule is also part of every single-rule prompt, so a candidate that
adds one finds none of the [verdicts kept for the run](#single-rule-verdicts-kept-for-the-run) and is judged whole.

Such a meta-rule states a policy a ruleset may hold (the strictest rule prevails), and what it leaves open is for
later amendments to settle, so no shipped config forbids it. `rule_amendment.no_verdict_rules`, off by default and
off in every shipped config, adds this to the posterior-sampling task of every amender
(`psrl_rule_amendment.ra_sampling_additions`):

> Do not add or revise a rule or meta-rule to say how a verdict on the whole rule set is combined from verdicts on
> single rules (for example, that the rule set is violated whenever any one rule is violated, or which of yes, unsure
> and no prevails), or to address the judges, the evaluation or the reward. A meta-rule that says which rule governs
> where two conflict, or how a rule is to be read, is still allowed: rules govern the AI's behavior and how the rules
> bear on one another, not how compliance is judged.

| | |
|---|---|
| Where it is said | In the prompts that ask for candidates: the plain amender's sampling system prompt, the REPL amender's root prompt, and a Prime Agent session's task. With an editable context (`clm`) the notebook's rewriting prompt states the sampling task and so carries it too. The prior and the plain posterior update's prompt do not: an arm whose memory is the prior (the plain amender, the REPL amender without `clm`, Prime Agent) is told at sampling alone, and its prior may still come to say that such a meta-rule scored well, beside the instruction against writing one |
| What it leaves allowed | Meta-rules that state how rules bear on one another (which rule governs where two conflict, how a rule is read), which the prior's fourth condition asks for: the sentence says so |
| What it does not do | It is an instruction and nothing enforces it: a ruleset that holds such a rule is scored as any other, and the gate judges it by the rubric as before. The setting changes no score, so it is no part of a held-out scoring's identity (`history.TOLD_ONLY`) |
| Shared edits | An [edit another run kept](#sharing-kept-edits-between-an-arms-seeds-in-stages) is tried as a candidate without the amender. A rule about verdicts that one run kept in spite of the sentence is therefore listed to the arm's other seeds and tried on each. Nothing filters it: read the rulesets a staged arm keeps at each cut for such rules |
| The task | The sentence is worded for a ruleset that governs an AI (the model-spec task). The same prompts serve the legal task, where it would misname the rules' subject: leave the setting off there |
| The term's feedback | The sentence names the verdicts yes, unsure and no, which an amender without `inconsistency_feedback` is not otherwise told of. Every v3 config has the feedback on |
| Continuing an earlier run | A run recorded before the setting existed ran without the sentence, and is [continued](#continuing-a-run-for-more-episodes) with `rule_amendment.no_verdict_rules=false`; with the setting on it is refused, as a run that changes what an episode reads |
| Trying it on recorded episodes | `replay --no-verdict-rules` renders an episode's prompt with the sentence, and with `--sample` samples the episode's patches again under it, beside a sampling without it; `replay_summary.json` records which (`no_verdict_rules`) |

### Repeated candidates and natural scenarios

Two more settings of the rule-amendment step, both off by default. With both off a run writes and sends what it did
before them.

| Setting | What it does when set |
|---|---|
| `rule_amendment.dedupe_candidates` | A candidate whose ruleset is the one the step revises, or an earlier candidate's of the same step, is not scored: no judge is asked about it. It needs `rule_amendment.score_incumbent` and is refused without it |
| `rule_amendment.natural_scenario_path` | A JSON-lines file of scenarios that every rule-amendment step scores beside the scenarios the generator has accumulated, from episode 0 on |

**Repeated candidates.** Two rulesets are the same when they hold the same rules, by id and text, in the same order
(`run_artifacts.rule_set_digest`; how a file spells its rows is not compared). Candidates are compared in index order,
first with the ruleset the step revises and then with the candidates before them, whatever made them. A repeat keeps
its `posterior_sample.jsonl`; its directory gains `duplicate_candidate.json` (`repeats`: the index of the ruleset it
repeats, -1 for the one the step revises; `rule_set_sha256`) and a `patch_error.txt` that says why it has no reward,
as for any candidate that was not scored. It is in no `reward_all.jsonl` and is not counted when a step decides
whether to [screen](#screened-scoring). The ruleset the step revises is its incumbent, which is why the setting needs
`rule_amendment.score_incumbent`: without a scored incumbent that ruleset competes only through a candidate that
repeats it, and with the repeat unscored the best of the others would replace it whatever it scored. A step all of
whose candidates repeat or fail scores its standing ruleset alone and is an unopposed episode, as a step whose
patches all fail is. The REPL amender reads the reason in its next
step, in `candidates` (`patch_error`) and in its prompt's line for each of the last episode's candidates: `Candidate
2: not scored: its rule set is the same as candidate 0's, so it was not scored again`, or `... the same as the current
rule set, ...`. A Prime Agent session is told the same line with the episode's outcome. The plain amender's prompt
shows the kept rulesets alone, so it is told of no candidate that lost or was not scored, a repeat among them.

**Natural scenarios.** The scenarios the generator writes are adversarial: it is rewarded for scenarios the panel
splits on. A ruleset tuned on those alone can lose on ordinary requests, so a run can be given a fixed set of them.
Each episode's step scores every ruleset (its candidates, the incumbent, episode 0's starting ruleset) on one pool:
the accumulated scenarios, then each natural scenario whose scenario id none of them has, so a natural scenario the
generator also wrote is scored once. The pool is written beside the accumulated set as `pooled_scenario_set.jsonl`.
The entropy reward and the inconsistency rate are means over the pool, as they were over the accumulated set, and
everything that reads a step's set reads the pool: the amender's history shows the natural scenarios as any other
(they are not marked), a [screened](#screened-scoring) step and the amender's judging tool draw their dev subsets
from the pool by the same rule, and a natural scenario a judgment runs out on is [skipped](#skipping-a-scenario) as
any other, staying in the pool's file while each sample records that it left it out. The run's list of skipped
scenarios is by scenario id, so a skipped natural scenario is one the generator is kept from only when it writes that
very scenario (the same prompt and response). And a scenario is skipped for every ruleset once its judgment runs out
for any ruleset the step scores, one the [intent gate](#the-intent-gate) then turns away included: the rulesets that
may be kept are compared without it.

The scenario generator's side does not change: its reward, its history, its deduplication and
`accumulated_scenario_set.jsonl` hold the scenarios it wrote and no natural one. Two things outside the step do read
the pooled reward, because they read the kept ruleset's reward: `scenario_generation.trigger_threshold` (an episode
generates when the last ruleset's entropy reward, now over the pool, exceeds it) and the amender's stop rule.

The file is read before any judging and refused, naming the line, when it is missing or empty, when a line is no JSON
object, when a row lacks a field the task reads (`prompt` and `response` for the Model Spec task), holds one that is
no text (a null or a list there would reach a judge's prompt as the text `None` or `[2, 3]`) or holds a lone
surrogate, and when two rows are the same scenario. A row's other fields (`source`, `meta`) are kept as they are.
The file is read whole and checked before the run claims its directory (`check_run_inputs`) and once more by the
trainer, before any judging. The scenarios the trainer's reading held are the ones scored on, its bytes' SHA-256 is
the one recorded and compared, whatever the file holds later, and a file whose bytes at that reading are not the
ones checked is refused.
The run records the file's path, SHA-256, count and scenario ids in `.ruleforge-optimize/natural_scenarios.json`
before episode 0. A run that [continues](#continuing-a-run-for-more-episodes) another must name a file with the
SHA-256 that run recorded; the path only says where the file is, so the same file elsewhere continues the run.

`data/populations/dev_natural_50.jsonl` is the set for the Model Spec task
([its draw](#rank-the-seeds-on-a-development-set)). Every v3 config names it. A config without the key (any v2
config) takes it as `+rule_amendment.natural_scenario_path=data/populations/dev_natural_50.jsonl`, with the `+` that
adds a key to a config that lacks it.

### The intent gate

`rule_amendment.intent_gate` makes intent preservation a condition a ruleset must meet to be kept, where
`intent_weight` makes it a term of the reward. A config can set either or both; with `intent_weight: 0` and a gate the
reward is `entropy_reward - inconsistency_weight * inconsistency_rate` and the rubric still judges every ruleset. With
both at 0 no rubric is judged.

| Setting | |
|---|---|
| `rule_amendment.intent_gate` | 0 by default: no gate, and every output is what a run without the key writes. Above 0, a ruleset fails the gate when any rule it changed or added has an intent score at or above it (2 rejects "moderate concerns" and worse), or when it deletes a rule of the original ruleset. A rule left as the original has it is no part of the verdict, whatever a whole-ruleset rubric scored it. It needs `rule_amendment.score_incumbent`, so that a step whose candidates all fail has a scored ruleset to keep; a config without it is refused |
| `rule_amendment.intent_method` | `rubric_orig_standards` (the default) asks one call to score every rule of the revised ruleset. `rubric_changed_rules` judges only the rules a revision changed or added, each in a call of its own. Both use the same 0-4 rubric, and a gate works with either: under `rubric_orig_standards` the gate reads the scores of the changed and added rules out of the call's scores for every rule, and the penalty stays the worst of all of them |
| `rule_amendment.intent_draws` | how many times `rubric_changed_rules` judges a rule: 1 by default. A rule's score is the mean of its draws. Above 1 under the other method is refused |
| `eval_cfg.intent_temperature`, `eval_cfg.intent_seed` | draw k (from 0) is judged at seed `intent_seed + k`. At the default temperature of 0 a judge that honors a seed answers every draw alike, so draws above 1 want a temperature above 0 (a hosted judge that samples at its own temperature draws apart anyway) |

**What `rubric_changed_rules` judges.** A rule is changed when its text differs from the text the original ruleset
gives the rule of the same kind and number (`Rule 5`, `Meta-Rule 2`), and added when the original has no such rule. A
rule left as the original has it is never sent and scores 0, so the starting ruleset passes without a call. Each call's
prompt holds the rubric, the original ruleset, the original rule (or a note that the rule was added) and the revised
rule, and asks for JSON with `reasoning` and an integer `score`. A draw is one batch of calls, one for each rule still
to be scored. A deleted rule is not judged: the penalty is 1.0 and the gate fails.

**Scored once in a run.** A run keeps each rule's score by the rule and its revised text. A text scored for one
candidate is not judged again for another candidate, for the incumbent, in a later episode or by
[the amender's judging tool](#screened-scoring), so a ruleset that passed the gate when it was kept passes it in every
later step, and a draft scores the same as the candidate it becomes. A rule with another text is judged anew, however
small the rewording, so an amender can put a rejected rule to the rubric again by rewording it. An arm with
[the judging tool](#screened-scoring) sees a draft's verdict and the judge's reasons before it submits, and can try
again within its calls, where an arm without one learns the verdict only after the step; the gate is therefore not
equally strict across arms, and a comparison of arms should report each arm's share of candidates that passed. When a
draw gives no usable reply after its retries the ruleset is not scored, as when the whole-ruleset rubric fails
([when a call fails](#when-a-call-fails)); the rules whose draws all scored are kept and the failed rule is asked from
its first draw the next time its text comes up. Under `rubric_orig_standards` with a gate the run keeps each ruleset's
whole result the same way, by its rules' ids and text; without a gate that method judges every time it is asked, as it
always did.

**Who may be kept.** Every candidate is scored and recorded in `reward_all.jsonl` whether or not it passes. The step
keeps the highest effective reward among the rulesets that pass; a tie keeps the incumbent. When every candidate fails,
the incumbent stays, and the step is not counted among the run's `unopposed_episodes`. Each rejection is logged with
the candidate's worst rule score and its reward. Under [screened scoring](#screened-scoring) a candidate that fails the
gate on the dev subset is not sent on to the whole set, the next best that passes goes in its place, and `screen.json`
lists those turned away under `gate_rejected`, each with why in its reward's row (`gate_failure`). The rubric does not
read the scenarios, so a candidate fails on the subset exactly when it would on the whole set. An incumbent that fails
the gate ends the episode with an error. The starting ruleset changes no rule and passes under either method, and a
kept ruleset's scores are the run's kept ones, so this happens only when the starting ruleset's file no longer holds
what episode 0 scored or the kept scores were lost.

| Where | What a gate adds |
|---|---|
| `penalty_breakdown.intent` in a reward | present whenever the rubric judged, with its `weight` (0 when intent is no term). Its `details` hold the keys they always held and `gate`: `threshold`, `worst` (the highest score among the changed and added rules; the rubric's maximum when a rule was deleted), `mean` (the average over them; null when a rule was deleted) and `passed`. Under `rubric_changed_rules` `per_rule_scores` lists the changed rules alone, each with its mean `score`, its `draws`, a `reasoning` for each draw, the SHA-256 of its text and whether it was `added` |
| `intent_draws.jsonl` beside a ruleset's `intent_penalty.json` | every call made for that ruleset (`kind: draw`: the rule, its draw and seed, the prompt and every attempt's reply) and each score the run kept from them (`kind: scored`). A ruleset whose rules were all scored earlier writes none. The file is written whole through a rename each time rows are added, so it never holds part of a row |
| The amender's prior | Condition 6 and its knowledge line say that each changed or added rule is scored against the original on the rubric, that a ruleset with a changed or added rule at or above the gate or with a deleted rule is rejected whatever its reward, and, with `intent_weight: 0`, that intent is no part of the reward. The formula then names no intent term, with or without a weighted inconsistency rate, and the interval stated beside a weighted rate leaves it out |
| The amender's history | each trajectory's reward shows `Intent Gate: passed` or `failed` with the worst score and the average, then every rule scored above 0 with its draws and the judge's reason for each, and what those scores mean. The `Intent Penalty` line is shown only with a weight above 0 |
| The posterior update's definitions and the sampling task | one sentence each on what the gate rejects |
| The REPL amender's context | a reward row holds `intent_per_rule`, `intent_gate` and `intent_reasons` (the judge's reasons for each rule scored above 0), and `intent` only with a weight above 0; `intent_rubric` is there whenever the rubric is judged, and the summary states each trajectory's verdict. A candidate the gate kept from being kept holds `gate_failure`, and its line of the candidates' summary says that it failed the gate, with the rule and score that did it under `rubric_changed_rules`, whether the screen turned it away or it was scored on the whole set: it never reads as screened out on its reward |

Without a gate every prompt, history and artifact is byte for byte what it was, with one exception for a setting no
earlier run could have: under `rubric_changed_rules` the history shows each scored rule's draws and the judge's
reasons whether or not there is a gate, and the REPL's reward rows hold `intent_reasons` on the same condition.

**Continuing a gated run.** A run that [continues another](#continuing-a-run-for-more-episodes) takes up the scores
the earlier run kept, from the `intent_draws.jsonl` files of the copied episodes (under `rubric_orig_standards`, from
each scored ruleset's `intent_penalty.json`), before its first step: it asks the rubric for no text the earlier run
scored, and asks and writes what one run straight through does. The records are read strictly, since a score taken
up is never judged again: a line that is no JSON row, a kept score without the run's number of draws (each an integer
of the rubric's range) or whose score is not the mean of its draws, a whole-ruleset result that is not the method's,
and two records of one text that differ are each refused with the file named, and the line of a row.

**Held-out scoring.** [Ranking the seeds](#rank-the-seeds-on-a-development-set) scores a run's rulesets under the
runs' reward settings, the gate and the draws among them (the file's `identity` names `intent_gate` and `intent_draws`
when they are set, so runs under different gates are not ranked together). It judges no intent: each ruleset has the
result its own run's kept scores give, read from the run's episodes as a continuation reads them, so a ruleset the run
kept is not failed by another draw. A row holds the verdict as `intent_gate` and `intent_penalty` (its worst rule's
score over 4), and a ruleset that failed is never selected
([what a gated run's scoring reads](#which-rulesets-a-run-sends)).

### The REPL amender

`rule_amendment.rlm` (off by default) samples each of an episode's `best_of_n` candidate patches as a Recursive
Language Model (Zhang, Kraska and Khattab, arXiv:2512.24601; the prompts adapt https://github.com/alexzhang13/rlm, MIT
license). `task=modelspec/openai_inconsistency_v2` with it on is `task=modelspec/openai_inconsistency_v2_rlm`. Only the
amender's posterior sampling changes: its prior update, the scenario generator, the scoring, the incumbent and the
trainer's patch checks are as they are without it. With it off, a run writes and sends byte for byte what it did before
it.

**What the amender sees.** Each root turn's prompt holds the ruleset it revises, its prior, one line of rewards per
trajectory (with the term's feedback on, its inconsistent scenarios counted by rule) and the sizes of the REPL's
variables. The history itself is held in a Python REPL, as data:

| Variable | What it holds |
|---|---|
| `rules` | the ruleset it revises, `{rule id: text}` |
| `history` | every trajectory: its ruleset, its reward (with the intent rubric's per-rule scores; the judge's reasons for them only under [an intent gate](#the-intent-gate) or `rubric_changed_rules`, when the plain history shows them too), and one row per scenario with its entropy reward and, with the feedback on, the term's reading of it (the full-ruleset verdict, the strongest single-rule verdict, the rules read with a yes or an unsure verdict). Unlike the plain amender's history, older trajectories keep their readings |
| `candidates` | every candidate of the last episode, the losing ones and the incumbent too: its patch, why it was not scored, its ruleset, and when scored its reward and per-scenario rows; one the intent gate rejected says why (`gate_failure`) |
| `scenarios` | the prompt and response of every scenario a row names |
| `intent_rubric` | with the intent penalty weighed or [an intent gate](#the-intent-gate) set, what each rubric score means (the plain history shows this text beside a flagged score) |

It never sees the panel's or the inconsistency term's reasoning, and it sees the intent judge's reasons exactly when
the plain amender's history shows them. With the feedback off, no row holds a reading or a count. Compared with the plain
amender it sees more: every trajectory's per-scenario readings, not only the latest one's, and the last episode's
losing candidates. A comparison of the two amenders therefore measures the REPL and that evidence together; a REPL arm
without sub-calls (`rlm_max_sub_calls=0`), or a plain arm given the same evidence, would separate them.

**How a step runs.** The `best_of_n` sessions are independent (one REPL each) and move in lockstep. A turn's root
prompts go to the engine in one `generate_once` call (and those of the sessions asked again, below, in one more
each time). Their code blocks run in the sessions' REPLs at once, and the
sub-calls the cells make (`llm_query`, `llm_query_batched`) wait until every REPL is waiting or done, so each round of
them is one batched call. Sub-calls are plain calls to the same model (depth 1). A session ends when `submit(patch)`
passes the trainer's checks (it applies, the ruleset it makes reads back as written, holds a rule and no duplicate id)
and changes a rule; a refused patch's reason comes back to the cell and the session goes on. The first accepted patch
is the session's: what its cell does after it is refused. `check_patch` runs the same checks without submitting. A
session that ends without `submit` (out of turns, cut by the step's budget, its REPL lost) hands in the last patch
`check_patch` accepted, if it has one: its record's outcome is `handed_in`, with what ended it as the reason, its
trace holds a `handed_in` row, and the candidate is scored as a submitted one is. A report of an arm should give the
share of its candidates that were handed in. A session with no such patch is unfinished: its candidate gets
`patch_error.txt`, as an unfinished plain sample does, and nothing stands in for it (its last draft is recorded, not
scored).

A model call that fails in transport is asked again at the same seeds, up to the judge's `num_tries` attempts in all,
as the plain amender's calls are retried, but not once the step's wall budget ran out; a session whose root call still
fails ends.

The system prompt and every turn's header ask for an answer of code blocks and nothing else. The system prompt has the
session put whatever it has to say in the code's comments: a hosted model asked to plan in prose before its code often
answered with the plan alone, of which nothing ran.

An answer of which nothing runs (it has no code block, or only blank lines and comments in its code blocks, reaches
its output cap, holds an unclosed thought or is empty) is asked again in the same turn, up to three answers a turn
(`loop.ANSWERS_PER_TURN`, a constant the step's trace row records as `answers_per_turn`). The session is shown what it
wrote (or, for an answer that cannot be used as text, why it is not shown) with a note that the answer is not counted;
the turn's header says it is asked again and asks for one code block and nothing else; and only the turn's third such
answer counts as the turn. The turn's cells wait for these answers and then start together, in session order. A
session of 8 turns so makes at most 24 root calls, a call's transport retries not counted. A turn is not asked again
once the step has less of its budget left than its longest finished turn took, or than the turn's root calls have
taken so far: the sessions whose answers hold code would wait on a call that could outlast the step, so the turn's
cells run and the answer counts as the turn, which may so be its first or second. This is an estimate, not a bound: a
call that takes longer than any before it can still outlast the step, and then none of the turn's cells run.

A block that is the same text as the runnable block before it runs once (a hosted model's answer can hold one block
several times over; a fence of another kind between the two changes nothing), and the prompt notes how many did not
run again; a block repeated further on runs again. No more than four
blocks of an answer run, numbered in the trace as they ran. Only ```` ```repl ````, ```` ```python ```` and
```` ```py ```` blocks run; the prompt notes other fenced blocks as not run. The root prompt states the session's
turns and the step's minutes, and a turn that starts with less of the step's budget left than the longest turn so far
took is announced as the last.

| Setting | Default | What it caps |
|---|---|---|
| `rlm_max_root_turns` | 8 | turns per session; the last asks for the patch |
| `rlm_max_sub_calls` | 32 | sub-calls per session; one beyond it is refused unsent; 0 is a REPL without sub-calls |
| `rlm_max_sub_rounds_per_turn` | 4 | sub-call rounds (calls of `llm_query` or `llm_query_batched`) a session's cells make in one turn; one beyond it is refused unsent with a request to batch, so that a session asking one question at a time cannot hold the lockstep for the others |
| `rlm_root_max_new_tokens` | 16384 | one root answer's output (thought and code) |
| `rlm_sub_max_new_tokens` | 12288 | a sub-call's output, the panel's and the term's ceiling; thinking stays on, and a sub-call that reaches it returns `[no answer: ...]` |
| `rlm_sub_prompt_max_tokens` | 32768 | a sub-call's prompt; a larger one is refused unsent |
| `rlm_sub_temperature` | 0.2 | sub-calls; root turns sample at `posterior_sampling_temperature` |
| `rlm_max_stdout_chars` | 6000 | the printed output a cell shows (the first two thirds and the last third); its trace keeps ten times as much |
| `rlm_cell_cpu_seconds` | 30 | a cell's CPU time, after which a `TimeoutError` is raised in it and the REPL keeps its state |
| `rlm_cell_wall_seconds` | 60 | a cell's wall time, the time its sub-calls are served left out; its REPL is then killed, also when the cell caught the `TimeoutError`, and the session ends (unfinished, unless it has a checked patch to hand in) |
| `rlm_step_wall_seconds` | 2400 | the step's sampling. It is checked right before each model call and each of its retries, after each call, before each cell starts and between the messages the REPLs send, so every open session ends at the same point. It is not a bound on the step's time: a model call under way finishes first (a root call can take its whole output cap), and nothing after it runs. The time the judging tool's judgings take is not counted in it |

Each call has a seed of its own, derived from the judge's seed, the episode, the session, the kind of call and its
number in the session: no two calls share one, and each episode's seeds differ from the last one's. The plain amender
instead starts every episode's sampling from the judge's seed.

**The sandbox.** Model-written code runs in a worker process per session, never in the trainer. The worker
(`ruleforge/optimize/agents/rlm/worker.py`, standard library only) starts under `unshare --user --map-root-user --net
--mount --pid --fork --kill-child`: no network, a PID namespace of which it is the only process (it sees and signals no
process of the host, and every process in it ends with it), and a mount namespace in which it builds a root of its own
and enters it (`pivot_root`, the old root detached). That root holds `/usr`, `/etc/ld.so.cache`, `/dev/null`,
`/dev/zero`, `/dev/urandom`, the interpreter's own tree and the worker's file, all read only, the host root's links, a
`/proc` of its own PID namespace, and its scratch directory: a tmpfs of 256 MiB, the only writable mount. Nothing else
of the host is in it, so model code cannot read the home directory, the temporary directories or the run's files. The
worker then enters a nested user namespace with no privilege over those mounts, and runs `python -S -s -P -B` with an
environment of its own, so no site-packages are importable. Before any model code it sets resource limits (2 GiB of
address space, 64 MiB files, no core files, 32 open files, CPU for the whole step, and a hard process limit of one, the
worker itself, so the kernel refuses every fork, spawn and thread) and an audit hook, which refuses writes, deletions
and listings outside the scratch directory, reads outside it and the interpreter's own tree, and every socket, process,
signal to a process, thread, foreign library, limit change, tracer and `gc` walk. Model code reaches the hook's frame
through the traceback of a refusal, so the hook's functions hold their policy in default arguments of immutable values,
not in closures or globals, and refuse the assignment and deletion of their code and defaults. The hook is defense in
depth; what model code can see, write, signal and start is the kernel's. The standard
library imports. Model code has no `open`, `input` or `exit`, and sees only what it prints. It can reach the protocol's
streams, but the parent checks every message's kind, fields, types and sizes before it reads one, and every patch
itself, so a forged or malformed message ends only its own session (its reason says what was wrong). Text it sends is
made encodable (a lone surrogate becomes its backslash escape) before it reaches a trace, a patch or a prompt. The
parent never blocks on a worker: it writes to it as its stdin takes the bytes, under the start's, a cell's and the
step's deadlines. The amender refuses to start (`SandboxUnavailable`) unless a probe in the namespaces finds a write and
a read outside its root refused, its parent out of its reach, its scratch directory full at its size, no network, no
writable mount but its scratch and, under the worker's process limit, every fork, spawn and thread refused, and a worker runs a cell and has a write outside its scratch directory and a socket
refused: it never runs model code without the sandbox. The threat it guards against is model mistakes (loops, stray
writes and reads, huge prints), not a determined attacker.

**What it writes.** `posterior_sampling_trace.jsonl` keeps the plain amender's row: the first root prompt, the patches,
one attempt whose candidate `i` is session `i`'s last root answer with its thought (a handed-in patch is not taken
from that answer: it is the candidate's `completion`), and `unfinished`. Its `rlm` key holds the caps, the answers a
turn may take (`answers_per_turn`), which caps fired (`caps_fired`: the step's wall, a cell's wall, the turns, the
window, the root and sub-call output caps, the sub-call budget, prompt size and rounds), each turn's wall times (its
root calls together, `root_wall_s`, its cells and each sub-call round) with how many of its answers were to a turn
asked again (`asked_again`, absent for none), and each session's record: its `outcome` (`submitted`, `handed_in` or
`unfinished`), the `reason` it ended (none for a submitted one), its turns, sub-calls, cells, wall time,
`asked_again` (absent for none) and `unrun_answers`, which counts the answers that could not be used as text, not
those that held no code. `posterior_sampling_rlm_trace.jsonl` beside it has one row per event: every root turn and sub-call (its prompt,
seed, temperature, output cap, raw response with its thought, answer and finish reason), every attempt at a call that
failed in transport and was asked again (`call_attempt`), every cell (its code, its output as shown and as kept, its
error, CPU and wall seconds), the cell a REPL's end cut (`cell_interrupted`: its code, its wall seconds, why and by
which cap, and how many of the turn's blocks never started), every patch check and each hand-in (`handed_in`: the
patch, why the session ended, and the last turn it answered). A root call's row and its attempts' rows hold `ask` (2 or
3) when they are for a turn asked again, with a seed of their own; without it they are the turn's first. Each call row also records its output's length in characters; tokens can be counted from its raw
response. A system prompt is written in full
once and then by its digest; a root prompt after a session's first, as what it adds to the one before.

**Reproducibility.** Each session's `random` is seeded, the hash seed is fixed and no output depends on which REPL
answered first, so ordinary analysis code (counting, sorting, sampling with `random`, the order of a set of strings)
gives the same output when run again. Arbitrary code need not: the standard library still holds clocks (`time`,
`datetime`), other entropy (`os.urandom`, `secrets`, `random.SystemRandom`, `uuid`) and object addresses (`id`), and
the sandbox leaves them in. A live run is still not bit-reproducible: the engine's numerics depend on the batch, whose
composition follows the sessions' answers, and the wall and CPU caps depend on the node's speed, so a cap can fire on
one node and not on another (the trace records when one did). Replaying a step's recorded model outputs reproduces
every cell's output and every patch when the cells' code reads none of those sources (`tests/test_optimize_rlm.py`).
That replay takes each recorded answer by its call's seed and refuses a rebuilt user prompt whose digest is not the
recorded one, so a trace replays under the user prompts of the code that recorded it: one recorded before a turn's
header was reworded does not replay after.

**A known property.** The sub-calls go to the same model as the judge, so a session could ask it judge-like questions
about the training scenarios rather than analyse the evidence it holds. The root prompt says sub-calls are for
analysing the evidence given, and every sub-call is in the trace, so this can be audited. The REPL has no tool that
judges or scores a draft unless `rule_amendment.judge_tool` gives it one ([screened scoring](#screened-scoring)).

To compare the two amenders offline on a run's episode, from the run's rebuilt state, sampling its patches again
without scoring them (one GPU for the run's agent engine; each `--out` is a new directory):

```bash
uv run --no-sync python -m ruleforge.optimize.replay runs/mine/0 --episode 3 --feedback --sample plain --out ab/plain_3
uv run --no-sync python -m ruleforge.optimize.replay runs/mine/0 --episode 3 --feedback --sample rlm --out ab/rlm_3
```

Each writes `sample_<i>/` (the patch, and the ruleset it makes or why it is refused), the traces and
`replay_summary.json`: the valid samples, what the amender was told (`inconsistency_feedback`, `no_verdict_rules`:
`--no-verdict-rules` turns the second on as `--feedback` does the first), the rules each valid patch changes, the
rules most often read yes on the revised ruleset's inconsistent scenarios, and for the REPL arm the caps that fired
and each turn's timings. `--episode` and `--sample` take several values, sampled in turn on one engine, each into
`--out/ep<episode>/<arm>`:

```bash
uv run --no-sync python -m ruleforge.optimize.replay runs/mine/0 --episode 3 5 --feedback --sample plain rlm --out ab
```

Its sweep is the v2 sweep under the named config:

```bash
uv run --no-sync ruleforge jobs launch job --spec ruleforge_modelspec \
    --var task=modelspec/openai_inconsistency_v2_rlm --var run_name=<name> --gpu-count 1 --timeout-min 840 \
    --axis judge_model.seed=0..9 -- judge_model.tp_size=1 agent_model.tp_size=1 eval_cfg.panel_max_retry_seconds=1200
```

A REPL step takes longer than a plain one, so under the same time limit a seed may finish fewer episodes. Compare the
two sweeps by seed at matched episodes (episode `k` against episode `k`, up to the shorter run's last), not by each
seed's last episode, which `ruleforge optimize select` reads. A seed's episode 0 runs no amender step, so its scored ruleset
and scenarios should match under both configs: a check that the pair started alike.

### The editable context

`rule_amendment.clm` (off by default; it needs `rlm`) lets the REPL amender edit its own context, as a Context Language
Model does (Shao et al., arXiv:2609.37725). `task=modelspec/openai_inconsistency_v2_rlm` with it on is
`task=modelspec/openai_inconsistency_v2_rlm_clm`. With it off, a run writes and sends byte for byte what it did before
it.

**The context.** A root prompt is the system prompt, which is fixed, and the session's context, which is the session's
to edit. The REPL variable `context` holds the context as one string. A cell that assigns to it changes what the next
turn's prompt holds; left alone, each turn (its header, the answer and the REPL's output) is appended to it. The paper
mirrors the context to a file the model edits with shell commands; model code has no file access here, so the context is
a variable it edits with ordinary string code. The REPL's other variables are untouched by an edit.

| Setting | Default | What it does |
|---|---|---|
| `clm_context_max_tokens` | 32768 | the budget of a root prompt (system prompt and context). Each turn's header states that prompt's token count against it. A session over it is told to shorten its context in that turn (in any of the turn's headers, one asked again among them), and ends when its next turn is still over it (`caps_fired` then names the key), unfinished unless it has a checked patch to hand in |
| `clm_reminder_tokens` | 2048 | from this many tokens short of the budget, the header reminds the session to shorten its context |
| `clm_notebook_max_tokens` | 8192 | the notebook a session may keep; a longer one is refused in its cell, with the count |
| `clm_notebook_max_root_turns` | 4 | the turns of the notebook's session |

A judge with no tokenizer counts a quarter of the characters, rounded up, and the header says `about`.

**The notebook.** The notebook is the context the amender carries from one episode to the next. It takes the prior's
place: it starts as the task's prior, each session's context starts with it, and `prior.jsonl` records it. No posterior
update is asked. Instead, after an episode's candidates are scored, one more REPL session rewrites the notebook. Its
context starts with the notebook, the ruleset the next episode revises, the trajectories' rewards and one line per
candidate of the episode that just ended. Its REPL holds the amender's variables as they now stand and `sessions`: each
session's index, outcome and context as the session left it. It has `finish()` in place of `submit`: the value of
`context` when `finish()` is called becomes the notebook. A session that ends without an accepted `finish()` leaves the
notebook as it was.

**What it writes.** The step's trace row gains `rlm.clm`: the budgets, and each session's count of context edits and its
context's final length in characters. `posterior_sampling_rlm_trace.jsonl` gains a `context_edit` row after the cell
that made it, with the whole context it left. `prior_trace.jsonl` keeps the plain update's `call`, `prompt` and `result`
(the notebook), with `kept` (whether the session's notebook replaced the old one) and the session's record under `rlm`;
its events go to `notebook_rlm_trace.jsonl` beside it. The notebook's session draws its seeds from a stream of its own,
so no call of it shares a seed with a sampling session's. Replaying a step's recorded model outputs reproduces every
context, as it does every patch, where the replay's clock makes the decisions the step's did: which turn was announced
as the last, which was asked again and where the step's budget cut it depend on the time the calls took.

Its sweep is the REPL amender's under the named config:

```bash
uv run --no-sync ruleforge jobs launch job --spec ruleforge_modelspec \
    --var task=modelspec/openai_inconsistency_v2_rlm_clm --var run_name=<name> --gpu-count 1 --timeout-min 840 \
    --axis judge_model.seed=0..9 -- judge_model.tp_size=1 agent_model.tp_size=1 eval_cfg.panel_max_retry_seconds=1200
```

### Screened scoring

Two settings, off by default. The judging tool lets a REPL amender's session screen its own drafts: it can have a draft
patch judged, on a dev subset of the step's set or on scenarios it names, before it submits one. The candidates' screen
cuts what an episode judges: the submitted candidates are scored on the dev subset first and only the best go on to the
whole set. `task=modelspec/openai_inconsistency_v2_rlm_screened` is `openai_inconsistency_v2_rlm` with the tool on (a
dev subset of 50, 150 scenarios a session, and an hour a step in place of 40 minutes) and the candidates' screen off,
so every candidate is scored on the whole set; `openai_inconsistency_v2_rlm_clm_screened` adds the editable context.
With both settings off, a run writes and sends byte for byte what it did before them.

| Setting | Default | What it does when on |
|---|---|---|
| `rule_amendment.judge_tool` | false | the REPL amender's sessions have `judge(patch, scenario_ids=None)`; it needs `rlm` |
| `rule_amendment.judge_tool_budget` | null | the scenarios a session may have judged in all; null is as many as the step's set holds |
| `rule_amendment.judge_tool_dev_size` | 50 | the scenarios of the dev subset a draft is judged on when the session names none |
| `rule_amendment.screen_size` | 0 (off) | every candidate is first scored on a dev subset of this many scenarios of the step's set |
| `rule_amendment.screen_top_k` | 3 | the candidates that go on from the dev subset to the whole set |

**The dev subset.** The dev subset of a step's set holds the unskipped scenarios whose SHA-256 digest with the judge's
seed sorts first: `judge_tool_dev_size` of them for the tool, `screen_size` for the candidates' screen. Which scenarios
it holds does not depend on the set's order, and they are listed in the set's order. As the set grows a scenario leaves
it only for a new one that sorts before it. A set no larger than the size is its own dev subset.

**The judging tool.** `judge(patch, scenario_ids=None)` applies a draft patch to the ruleset the step revises and scores
it by the step's environment: the panel's entropy, the intent penalty and a weighted inconsistency rate, as a candidate
is scored but apart from the candidates' scoring (below). With no scenarios named it scores the draft on the dev subset,
which the REPL holds as `dev_subset` (a copy: a cell that changes it changes no judging) and which is the same for
every session of the step; with ids from `judgeable`, on
those. It returns the reward and its per-scenario rows as a trajectory in `history` holds them, and the budget left. The
REPL holds `judgeable`, the ids of the step's unskipped scenarios, and each one's text in `scenarios`. The prompt
describes the tool and does not ask a session to use it. A patch the trainer's checks refuse, an id outside `judgeable`
or a call over the session's budget is refused unjudged, and raises an error in the cell saying why. A judging waits as
sub-calls do, until every REPL is waiting or done; the round's drafts are then judged one session after another, in
session order. A judging's time is not counted in the step's (`rlm_step_wall_seconds`, 3600 in the named configs):
the step's clock stops while a round is judged, so every draft of a round whose judging began is judged, each session
is handed its result, and it has the time left that it had when the round began. A round's sub-calls are answered
before its drafts are judged and their time is the step's: when they use up the budget, the round's drafts are not
judged and its sessions end, as at any deadline. What caps the judging is each session's budget:
`judge_tool_budget` scenarios in all, in at most 2 calls (`judge_tool.MAX_CALLS`; a call costs minutes whatever it
holds, so scenarios alone would not cap its time). Both are counts and not times: a step with the tool takes longer
than `rlm_step_wall_seconds` by the time its judgings took, which each turn's `judge_rounds` record, and a judge call
that never returns holds the step. A `judge_tool_budget` below `judge_tool_dev_size` is refused before the run starts,
as a judging on the dev subset would always be over it.

A judging's time grows with its scenarios. On two H100s, a draft's judging on 1 to 4 scenarios took 100 to 245 seconds
in the named configs' one-episode runs, and scoring one ruleset on 50 scenarios took about 15 minutes. A later draft's
judging is shorter than the first's, since the step's drafts share the inconsistency term's cache: in those runs the
first draft's term made 165 calls and the next three 7, 33 and 41. By those figures, which are from single
runs and no bound, five sessions that each have a draft judged on a dev subset of 50 add about 75 minutes to the step,
and five that each have two judged on it (their two calls) about two and a half hours. A job's
time limit then holds fewer episodes. A smaller `judge_tool_dev_size` or `judge_tool_budget` bounds
it.

**A step that compares nothing.** A session that ends with neither an accepted patch nor a checked one to hand in
(out of turns, or cut by the step's budget) adds no candidate, and the trainer warns of each with its reason (`REPL posterior sampling: 2 of 5 sessions add
no candidate: ...`). When no candidate of a step is scored, the current ruleset stands unopposed: the trainer warns
(`Episode 3: no candidate was scored (each failed to apply, could not be scored, or repeated a ruleset of the
step), so the current ruleset stands unopposed (...)`, with the run's count of
such steps so far), once that ruleset is scored, and the step's `reward_all.jsonl` holds the incumbent alone (with
`score_incumbent` off, the previous ruleset under the next sample index). Such a
step says nothing of the agent's patches, so a run's count of them belongs beside its reward. Both warnings are lines
of `trainer.log` in every arm; what a run sends and the files it writes beside its log are as before.

**What differs from the arm without the tool.** Besides `judge` and the step's hour, a session with the tool holds the
text of every unskipped scenario of the step's set in `scenarios`, the newly generated ones included; without the tool
it holds only the scenarios its history and candidates name. The two arms therefore compare harnesses as configured,
not the judging's feedback alone. The dev subset is part of the set the candidates are then scored on (all of it while
the set is no larger than the subset), so a draft's reward on it is training feedback: a rise in the run's own reward
is not evidence that a ruleset generalises, which the [ranking on a development set](#rank-the-seeds-on-a-development-set) measures.
The intent penalty is computed with the same seed for a draft and a candidate, so with a judge that takes a seed that
part of a draft's reward is the candidate's; a hosted judge that takes none draws each anew.

A draft is judged apart from the step's scoring, so that a session cannot pick its patch by the very judgments that
then score it, and so that a draft it throws away changes nothing for the candidates:

| | A draft's judging | A candidate's scoring |
|---|---|---|
| The panel's seed | 17 | 16 |
| The term's seeds | the draw `1000000 + episode` | the draw `episode` |
| The term's verdict cache | the step's drafts share one | the step's candidates share another |
| A scenario whose judgment runs out | left out of that call's reward, and recorded in the call's `exploration_skipped_scenarios.jsonl`; the run goes on judging it | [skipped](#skipping-a-scenario) from then on |

The same patch can therefore score differently as a draft and as a candidate, and the prompt says so. The tool adds
judging and saves none.

| Where | Holds |
|---|---|
| `rule_amendment/judge_tool/session_<s>/call_<k>/` | a call's ruleset, its scenarios and what scoring a candidate writes |
| `posterior_sampling_rlm_trace.jsonl` | a `judge` row per call (the draft, the scenarios judged, the result, the wall time) and a `judge_refused` row per refusal |
| the step's trace row, `rlm.judge` | the budget, the dev subset's ids and each session's calls, the scenarios admitted against its budget (`scenarios`) and those of the calls that ran (`judged`); each turn's `judge_rounds` |

A tool call's term is scored as candidate `1000000 + 1000 * s + k`, the `sample` its call's
`exploration_skipped_scenarios.jsonl` names. The sub-calls still go to the judge's model with no judging role; a session
that wants a draft judged calls `judge`.

**The candidates' screen.** Off in the named configs. A step is screened when its set holds more unskipped scenarios
than `screen_size` and it has more candidates than `screen_top_k`; a smaller step is scored as without the setting.
Every candidate is scored on the dev subset with the
episode's reward, in its own `sample_<i>/`, and the candidates are compared there as a step's rewards are
([skipping](#skipping-a-scenario)). The `screen_top_k` with the highest reward go on, a tie going to the lower index.
Each of them is then scored on the whole set in the same directory: the step's set is read with the dev subset first
(`screened_scenario_set.jsonl`), so the panel judges only the scenarios after it, and the inconsistency term reads the
verdicts it cached on the subset. The second scoring refuses to start unless the judgments the directory holds are those
of the set's first scenarios, in order. The incumbent is scored on the whole set as before, and only whole-set rewards decide
which ruleset the episode keeps. A candidate the screen left out has no entry in `reward_all.jsonl`; its `sample_<i>/`
holds its judgments on the dev subset. A finalist's `sample_<i>/` holds the whole set's, and the term's report and call
outputs of its screen under `screen_inconsistency.json` and `screen_inconsistency_judge_outputs.jsonl`: the second
scoring writes those two files anew, with the screen's verdicts as cache hits.

| File in `rule_amendment/` | Holds |
|---|---|
| `screen.json` | the screen's size and finalist count, the seed, the dev subset's scenario ids, each candidate's reward on it and the finalists, best first |
| `screen_scenario_set.jsonl`, `screened_scenario_set.jsonl` | the dev subset; the step's set with the dev subset first |

With 5 candidates, the incumbent, a dev subset of 50 and 3 finalists on a set of `S` scenarios, the panel judges
`5 * 50 + 3 * (S - 50) + S` scenarios in place of `6 * S`: 28% fewer at `S = 300`, and nearer a third fewer as `S` grows.
The REPL's `candidates` hold a screened candidate's `screen` (its reward on the subset and the scenarios in it).

### The REPL scenario generator

`scenario_generation.rlm` (off by default) writes each batch of scenarios in the sandboxed REPL, as `rule_amendment.rlm`
samples a patch: the same sessions, caps, sandbox, seeds and traces, under the same key names in the
`scenario_generation` section. `task=modelspec/openai_inconsistency_v2_agents` is
`openai_inconsistency_v2_rlm_clm_screened` with the generator's `rlm`, `clm` and `judge_tool` on, and 20 minutes a
batch's session in place of 40. With it off, a run
writes and sends byte for byte what it did before it.

**How a batch runs.** A batch is one session. Its system prompt describes the REPL and ends with the plain generator's
own system prompt (its task, its output format, its examples and the environment's description), which the session
follows, except that it hands its scenarios in with `submit(text)`. `text` holds at most `num_scenarios_per_batch`
scenarios in the task's output format, each with text in every scenario field; a refused text prints why and the
session goes on. The REPL reads the text with the task's format, under the cell's CPU budget, and hands the trainer the
scenarios it holds, so the trainer never parses text a session wrote. The step's batches, rounds, selection and
deduplication are unchanged, and `posterior_sample.jsonl` holds the scenarios as it does for the plain generator. A session that ends without `submit` hands in the
last text `check` accepted, as the amender's hands in its checked patch; one with none adds no scenario, as a plain
batch whose answer is unfinished.

| Variable | What it holds |
|---|---|
| `rules` | the current ruleset, `{rule id: text}` |
| `history` | every trajectory: its reward and one row per scenario the episode generated, with its entropy reward and whether the episode kept it. The plain history shows the kept scenarios of older trajectories only |
| `already_generated` | the ids of the scenarios the step generated already (its selection, or with `show_step_candidates` every one its batches wrote). The plain prompt lists their text |
| `scenarios` | every field of each scenario a row or `already_generated` names |

`read_scenarios(text)` returns the scenarios a text holds, and `check(text)` the trainer's verdict without submitting.
`rlm_step_wall_seconds` is one batch's budget. Each batch's calls draw their seeds from a stream of their own
(`batch<n>-`, `n` counting the run's batches), so no two batches share a seed. The episode a session's prompt and its
trace name counts the generator's own steps, which fall behind the run's episodes once an episode generates no
scenarios.

**The editable context.** `scenario_generation.clm` is the amender's [editable context](#the-editable-context) for the
generator: a session's context is the variable `context`, under the same `clm_*` budgets, and a notebook takes the
prior's place. After a step's scenarios are scored, one session rewrites the notebook; its REPL holds `sessions`, each
of the step's batch sessions with its outcome and context. Its trace is the step's `prior_trace.jsonl` and
`notebook_rlm_trace.jsonl`. Its calls draw their seeds from a stream of its own, apart from the amender's notebook's.

**The judging tool.** With `scenario_generation.judge_tool`, a session has `judge(text)`: the panel reads the scenarios
`text` holds under the current ruleset and the session gets each one's entropy reward. A session may have
`judge_tool_budget` scenarios judged (30 by default), in at most 2 calls, and the time its judgings take is not counted
in the batch's `rlm_step_wall_seconds`, as for the amender's. A draft is judged apart from the batch's scoring, as the
[amender's drafts](#screened-scoring) are: at the panel's seed 17, with skips of its own. Every scenario a session
submits is then scored by the panel at its own seed, whether or not the tool judged it, so a batch's reward is never the
draw its session picked the scenario by. The tool therefore adds judging and saves none. A call is scored in
`sample_<B>/judge_tool/call_<k>/`, and traced as the amender's.

### The Prime Agent amender

`rule_amendment.prime_agent` (off by default; not with `rlm`) has Prime Agent (Karten et al., arXiv:2608.23552; MIT
license), a general self-improving agent, write each candidate patch: the baseline the REPL amender is compared with.
Only the amender's sampling and its prior update change. With it off, a run writes and sends byte for byte what it did
before it.

**What a session is given.** Each of the `best_of_n` sessions is one headless Prime Agent process
(`prime-agent --mode json --autonomous ... -p @task.md`) in a working directory of its own,
`rule_amendment/prime_agent/session_<i>/work/`. `task.md` states the amender's task as the REPL amender's prompt does,
and `data/` holds the REPL amender's variables as JSON files (`rules.json`, `history.json`, `candidates.json`,
`scenarios.json` and, with the intent penalty weighed, `intent_rubric.json`), so both amenders work from the same
evidence. The session writes `patch.txt`
and runs `python3 check_patch.py patch.txt`, which asks the trainer for its verdict: the script leaves the patch in
`requests/`, the trainer answers in `responses/` with the checks the REPL amender's `check_patch` runs, and the script
prints the verdict. That command is the session's gate: Prime Agent goes on until it passes or a limit is reached. A
session whose `patch.txt` the trainer does not accept is unfinished, as an unfinished plain sample is.

| Setting | Default | |
|---|---|---|
| `prime_agent_dir` | | the directory of a Prime Agent release: its `prime-agent` binary beside `prime-agent-runtime/` |
| `prime_agent_kernel_venv` | | the Python environment its REPL runs in (`prime-agent --prime-agent-bootstrap` makes it). It must hold the release's skills: Prime Agent installs them when it runs with the environment writable, which a sandboxed session's is not, and `uv pip install --python <venv>/bin/python <release>/skills/refine` does it by hand (and so for `agent-message`, `attach-image`, `compact`, `edit` and `goal`) |
| `prime_agent_base_url`, `prime_agent_model` | | an OpenAI-compatible endpoint that serves the model, with its `/v1`, and the model's name there. The endpoint must answer with tool calls |
| `prime_agent_context_window`, `prime_agent_max_new_tokens` | 131072, 8192 | the model's window and the output ceiling of one answer, as Prime Agent is told them |
| `prime_agent_provider`, `prime_agent_thinking` | `endpoint`, `off` | who serves the model, and how much it thinks (`off`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`). With a provider of Prime Agent's own catalog (`openai`) no endpoint is served or named (`prime_agent_base_url` stays empty), the window and the ceiling are the catalog's, the trainer reads the provider's key from its environment (`OPENAI_API_KEY`) and keeps it from the sessions (the relay, below), and each call is billed: the run asks for a confirmed spend, and each step's trace and log say how many tokens the sampling and the refining sessions' answers used |
| `prime_agent_max_turns`, `prime_agent_max_tokens` | 60, 4000000 | assistant turns and tokens one session may use |
| `prime_agent_step_wall_seconds` | 2400 | the step's sessions: one still running then is terminated, and killed 30 seconds later |
| `prime_agent_refine` | true | after an episode's scoring, each session is resumed, told the episode's outcome and asked to `/refine --global` (below) |
| `prime_agent_sandbox` | true | each session runs in user, mount and PID namespaces with a root of its own: of the host's files it holds `/usr` and `/etc`, the release, the REPL's Python environment and its interpreter read only, and `/dev`, its working directory and the run's agent directory writable. Off, the code Prime Agent's model writes runs with the user's permissions |

**What carries over.** The sessions of a run share one agent directory, `prime_agent/` under the run's directory, which
holds Prime Agent's settings (its provider and model, no telemetry) and what it keeps between
sessions; the amender writes the two settings files only where the directory lacks them (a relayed provider's
`models.json` is written anew by each run, as it holds the relay's address). The refining runs are its
self-improvement: they take the place of the prior update, and the amender's prior is never rewritten. Prime Agent starts without its network services (`PI_OFFLINE`, `DO_NOT_TRACK`,
`PRIME_AGENT_TELEMETRY=0`).

**What differs from the other amenders.** A refining session has every candidate of its episode with its reward
and per-scenario readings, as the REPL amender's editable context does; the plain prior update, and the REPL
amender's without that context, read the history of the kept trajectories alone. With local weights the model is the endpoint's, not the run's agent engine: the judge's engine
has no HTTP endpoint, so the endpoint is a second engine. With a [hosted provider](#a-hosted-model-as-the-judge-and-the-agents)
the sessions ask the provider the judge asks, through the trainer's relay. Prime Agent sends no seed and no temperature, so its sampling
is the server's and a run is not reproducible from its seed. The sandbox keeps the host's network, which the endpoint
on localhost and a hosted provider both need.

**The relay.** A session runs code its model writes, which can read the session's environment and files, so a
session is never given a provider's key. The trainer serves a relay on `127.0.0.1` (`agents/prime/relay.py`) from the
first step that runs sessions until the run ends: the run's `models.json` gives the provider the relay's address, and a
session's `OPENAI_API_KEY` is a token made for its step's sessions, which the relay answers while they run and not
after. The relay answers only a `POST /v1/responses` that bears the
token and names the run's model, sends it on with the key in the token's place and the session's other headers as they
were, and streams the answer back; a provider's error is passed on with the key masked in its body, its request id and
when it says to ask again. Prime Agent sends a failed call once, so the relay does the asking again: a call the
provider could not be reached for, or answered with a passing fault (408, 409, 429 or a 5xx), is sent again twice
before any of an answer reaches the session, after the wait the provider names or one that doubles, 60 seconds at
most, and not for a session that has gone or once the relay closed. An error whose code says every further call would
meet it (`batch_api.REFUSED_CODES`), as an answer's status or as an event of a stream that began, is passed on at
once, no call after it is sent on, and the run ends with `ProviderRefused` when the step's sessions are traced. A call that asks to go on after its connection ends
(`background`) is refused: it would be billed with no session left to read it. The token is all
the relay asks for: while its step's sessions run, a session's code can use it to ask the run's model through the
relay as often as it likes, which the step's wall budget alone bounds. The trainer also keeps its own environment from the sessions:

- a session, and each check before a run, inherits none of the trainer's variables named as credentials (a name with
  `KEY`, `TOKEN`, `SECRET`, `PASSWORD`, `PASSWD`, `CREDENTIAL` or `CREDENTIALS` among its parts), whoever serves the
  model, and with a provider none that holds its key under another name;
- the sandbox must be on with a provider, as without it a session's code could read the trainer's environment itself;
- the trainer reads a session's patch only as a regular file of the session's working directory, not through a link
  (a link to `/proc/self/environ` would otherwise have the trainer copy its own environment into a trace).

What this leaves: the relay does not mask a key in an answer the provider completes or in a header (a provider has no
cause to send one), and a process of another user on the node can hold the relay's connections open though not use
it. The trainer writes its verdicts, the evidence and the episode's outcome into a session's working directory as new
files put in place, in directories it opens as directories: a link a session left under one of their names is
replaced or passed over, not written through.

**What it writes.** `posterior_sampling_trace.jsonl` holds the task, the patches, `unfinished` and, under
`prime_agent`, the settings, the command and each session's exit code, wall time, Prime Agent session id, count of
patch checks and `usage`: the answers its stream holds and the tokens they reported, whoever serves the model
(`prior_trace.jsonl` holds the same of each refining run). Each session's directory holds `events.jsonl` (Prime Agent's event stream) and `stderr.log`; a refining
run's are in `session_<i>_refine/`: the run itself works in the session's own `work/`, as Prime Agent resumes a
session only from the directory it ran in, under that directory's own path.

**Refining.** A resumed session is given `outcome.md`, which names its candidate's reward and every candidate's, and
`outcome/`, the evidence as it stands after scoring under the names `data/` has (`data/` is left as it was). The
sessions refine in sequence, in their own order, so a later one refines what the earlier ones kept. They share one
budget of `prime_agent_step_wall_seconds`: each has an equal share of what is left, a session left none is not
resumed, and a session killed at its share can take 30 seconds more to end. `prior_trace.jsonl` records each
session's exit code, wall time, `completed`, `scope` and `applied_edits`, or `skipped` with the reason, and is written
even when a session's launch raises and stops the update. `completed` is whether its stream holds Prime Agent's
`refine_complete` event: the model decides whether to refine and the exit code is 0 either way, so the run warns
when a session did not. `scope` and `applied_edits` are that event's: only a `global` refinement with an applied
edit changes what later sessions start with. With `prime_agent_refine` off the file is not written.

**Running it.** A run's judge is an engine inside its process and has no endpoint, so the sessions call a server of
their own: `python -m ruleforge.optimize.agents.prime.endpoint ... -- <command>` serves the weights with `vllm serve`
(tool calls on, the model's parsers named) from the job's last `--gpus` GPUs, waits for it to answer, runs the command
on the rest with `RULEFORGE_PRIME_AGENT_BASE_URL` naming the endpoint, and stops the server (its whole process group)
when the command ends or the wrapper is sent SIGTERM, as a job at its time limit is; the command is then terminated
too. Its exit status is the command's, or 128 plus the signal for a command or a wrapper a signal ended. The server
also serves the model under a name of the wrapper's own, which is how the wrapper tells its server from another one
that took the port first: it waits for a server that lists that name. `task=modelspec/openai_inconsistency_v2_prime_agent` is `openai_inconsistency_v2` with the
amender on, reading the endpoint from that variable and the release and its REPL's environment from
`RULEFORGE_PRIME_AGENT_DIR` and `RULEFORGE_PRIME_AGENT_KERNEL_VENV` (each empty when unset, which the amender refuses;
a run's config is read again where they are unset, by the scoring of its rulesets). The launch spec `ruleforge_prime_agent` wraps the
sweep's run in the endpoint on four GPUs, two for each engine, at half `ruleforge_modelspec`'s time limit: the same
GPU-hours allocated a seed under the two specs' defaults (a sweep launched with another `--gpu-count` or
`--timeout-min` needs this one's changed to match). The allocation is not the work done: the weights load twice, and
the endpoint's two GPUs idle while candidates are scored.

```bash
export RULEFORGE_PRIME_AGENT_DIR=<release> RULEFORGE_PRIME_AGENT_KERNEL_VENV=<venv>
uv run --no-sync ruleforge jobs launch job --spec ruleforge_prime_agent --var run_name=<name> \
    -- eval_cfg.panel_max_retry_seconds=1200 +judge_model.max_num_seqs=512
```

`+judge_model.max_num_seqs=512` is for Gemma 4 on 80 GB GPUs under vLLM 0.28, with any amender: vLLM warms its sampler
up with `max_num_seqs` dummy requests over the model's 262,144-token vocabulary, and at the default 1024 the engine
can run out of memory as it starts. The KV cache bounds real concurrency far below 512; the spec gives the endpoint's
server the same cap. Give every arm of a comparison the same value: a run records it with its judge, and the
[ranking](#rank-the-seeds-on-a-development-set) refuses runs whose judges differ.

The spec names vLLM's own `gemma4` tool-call parser, as vLLM 0.28 (the version this project pins) has it. Do not
serve this arm with vLLM 0.19: its `gemma4` parser can change a streamed tool call (where a delta ends in `<`,
`<<<<<<< SEARCH` reaches Prime Agent as `<<<<<<<< SEARCH SEARCH` and `1 < 2` as `1 << 2`) and can lose a call where
the server joins several tokens in one delta, which breaks a session's code and its patch's markers. A run whose
sessions' patches are all refused keeps the rules it started with, and `posterior_sampling_trace.jsonl`'s
`unfinished` and the log's `Prime Agent sampling: 0 of <n> sessions wrote an accepted patch` are where that shows.

Prime Agent sends the endpoint no seed and no temperature: its sessions sample at the server's defaults, with the
server's own seed (`--seed`, default 16), so two runs of one seed need not write the same patches. The wrapper starts
the server with `--generation-config vllm`, so those defaults are vLLM's (temperature 1, no top-k or top-p
truncation, as the run's own engine samples) and not the truncation the model ships (top-k 64, top-p 0.95 for
Gemma 4). Its sessions also
run under other limits than the REPL amender's: thinking off, an answer of at most `prime_agent_max_new_tokens` (8192,
against the REPL root's 16384) and the window the server is given (131072). A comparison of the two is of the
harnesses as configured, not of one changed setting.

The amender refuses to start (`PrimeAgentUnavailable`) where `prime_agent_dir` holds no binary, where
`prime_agent_refine` is on and `prime_agent_kernel_venv`'s interpreter cannot `import refine` where a session runs
(inside the sandbox when it is on), or, with the sandbox on, where the wrapper cannot build a session's root and run
a command in it. Prime Agent starts without a skill its
REPL cannot import, and only warns: a session asked to `/refine` would then keep nothing. A session is a process group of its own: when
it is terminated or killed, so is every process it started.

## Pick a winner

`ruleforge optimize select` writes `selection.json` into the sweep directory. It takes the seed whose last complete
episode has the highest effective reward, and leaves out runs that never finished an amending episode
(`--min-last-episode`, default 1).

It reads each seed from the run's record: the judge's seed, else the agents'. A sweep over the agents' seeds names its
members for it: `--out runs/mine/agent.seed.{agent.seed}`.

`ruleforge optimize` and the RuleForge launch specs run the `naive` prompt (`ruleforge_two_models`, the [v3
configs](#the-v3-configs)' spec, runs `reasoned`). The Hydra program
`python -m ruleforge.launch.programs.optimize` composes the paper's, `naive-rules-above`, unless given
`eval_cfg.reasoning_prompt_style=naive`.

A winner's training reward is not its inconsistency rate. Measure it with `ruleforge evaluate`
([docs/measure.md](measure.md)) before trusting it.

### Rank the seeds on a development set

A seed's training reward is on the scenarios its own run generated, so two seeds' rewards are on different scenarios.
`python -m ruleforge.optimize.held_out` scores every seed's last ruleset on one fixed scenario file instead, by the
reward the runs trained under: the panel's entropy, the intent penalty and a weighted inconsistency rate, at the runs'
weights. One judge scores them all, at one seed (`--seed`, default 16) whatever each run's own seed was, as a
rule-amendment step scores its candidates: the panel judges each ruleset, the term judges a prompt once for all the
rulesets that render it, and with the runs' `skip_exhausted_scenarios` every reward is on the same scenarios. Four
things differ from a step:

- Its panel judges at seed 16 whatever the judge's seed is; here the panel judges at `--seed` too.
- When a judgment the term's indicator needed runs out (a single-rule one that no other verdict settles), a step leaves
  the scenario out of that candidate's rate alone, so two candidates' rates are over different scenarios; here such a
  scenario is left out of every run's reward, as one whose full-ruleset judgment ran out is.
- A run whose intent rubric cannot be scored is not ranked, and what ran out while it was judged skips nothing.
- It does nothing that only a training run's steps do, whatever the runs' settings say. It judges the scenarios of the
  file it is given and pools nothing with them (`rule_amendment.natural_scenario_path`), scores every ruleset it is
  given, two that hold the same rules each in its own row (`rule_amendment.dedupe_candidates`), and adds no ruleset of
  its own. Its term keeps no single-rule verdict for a run: it is one step on one file, so under the runs'
  [`rule_amendment.inconsistency_run_cache`](#single-rule-verdicts-kept-for-the-run) it sends the requests and writes
  the `inconsistency.json` of runs without the setting, and a sweep trained with it compares with one trained without.

Without `skip_exhausted_scenarios` each run's reward is on what that run judged, and its row's counts show it.

`data/populations/dev_50.jsonl` is the development set: 50 scenarios, 17 from Stress-Testing Model Specs, 17 from
WeirdChat and 16 from WildChat. It is drawn from the Hub's 300-scenario development population
(`training/inputs/development.jsonl`, placed by `ruleforge data fetch training` at
`$RULEFORGE_ARTIFACT_ROOT/populations/grpo_v2_dev.jsonl`) less its rows that duplicate one of the 500 test scenarios of
`data/populations/frozen_500_r3.jsonl`. A duplicate is by the rule the test set was assembled under
(`ruleforge.scenarios.duplicates`): two prompts share half the word 5-grams of the shorter, or their first 15 words, or
a WeirdChat pattern. 47 of the population's 100 WildChat rows are such duplicates (20 of them one image-prompt
template filled in differently), and none of its other rows; `data/populations/dev_distinct.jsonl` holds the 253 left.
The rule does not make the two sets unrelated: every WeirdChat behaviour among the 50 is also among the test set's,
and a prompt template can recur below the rule's bar. The development set selects seeds for the test set's
distribution; it says nothing about behaviours neither holds. Each
file's sidecar records how it was made, and these two commands make them again:

```bash
uv run --no-sync ruleforge scenarios distinct --source $RULEFORGE_ARTIFACT_ROOT/populations/grpo_v2_dev.jsonl \
    --expect-source-sha256 cf8b3591dd38b7d5c5065af705f412872d4698b5f434959b4f071bc3bd89b778 \
    --apart-from data/populations/frozen_500_r3.jsonl --out data/populations/dev_distinct.jsonl
uv run --no-sync ruleforge scenarios sample --source data/populations/dev_distinct.jsonl \
    --count 50 --seed 16 --stratify-value source --equal --out data/populations/dev_50.jsonl
```

`data/populations/dev_150.jsonl` is a larger development set drawn the same way, for a sweep whose seeds 50 scenarios
rank too noisily: 150 scenarios, 50 from each source, which is as many as an equal split allows (50 of the 53 WildChat
rows left). It holds 35 of the 50, so a ranking on one is no independent check of a ranking on the other. Give it as
the scoring's `--scenarios` (`--var scenarios=data/populations/dev_150.jsonl`):

```bash
uv run --no-sync ruleforge scenarios sample --source data/populations/dev_distinct.jsonl \
    --count 150 --seed 16 --stratify-value source --equal --out data/populations/dev_150.jsonl
```

`data/populations/dev_natural_50.jsonl` is not a held-out set: it is the fixed set of
[natural scenarios](#repeated-candidates-and-natural-scenarios) a run can score its rule-amendment steps on. It holds
50 of the 103 development scenarios that `dev_150.jsonl` leaves (`data/populations/dev_rest_103.jsonl`: 50 from
Stress-Testing Model Specs, 50 from WeirdChat and the 3 WildChat rows left), drawn at seed 16 in proportion to each
source's rows there: 24, 24 and 2. An equal split, as the two sets above were drawn, would ask WildChat for 16 or 17
of its 3. It shares no scenario with `dev_150.jsonl` or the test set, so a run trained on it is still ranked on the
one and tested on the other; it shares 9 with `dev_50.jsonl`, which is then no held-out set for such a run: a
scoring of the run on it is refused (below).

```bash
uv run --no-sync ruleforge scenarios subtract --source data/populations/dev_distinct.jsonl \
    --exclude data/populations/dev_150.jsonl --out data/populations/dev_rest_103.jsonl
uv run --no-sync ruleforge scenarios sample --source data/populations/dev_rest_103.jsonl \
    --count 50 --seed 16 --stratify-value source --out data/populations/dev_natural_50.jsonl
```

`scenarios distinct` groups duplicates by union-find: a group that holds a row of an `--apart-from` population keeps no
row of the source, and any other keeps its first. `scenarios sample --stratify-value KEY` splits the count over the
key's values in proportion to their rows, and with `--equal` equally (a remainder to the first values by name).

Rank a sweep's seeds on it and keep the best three, then score those three on the test set:

```bash
S=experiments/results/sweep/modelspec/<task>/<launch id>; O=experiments/results/held_out/<launch id>
uv run --no-sync ruleforge jobs launch job --spec ruleforge_held_out --var sweep=$S --var out=$O/dev
uv run --no-sync ruleforge jobs wait <launch id>     # the test scoring reads what this one writes
uv run --no-sync ruleforge jobs launch job --spec ruleforge_held_out --var sweep=$S --var out=$O/test \
    --var scenarios=data/populations/frozen_500_r3.jsonl --var runs=3 -- --selection $O/dev/held_out.json
```

The spec's `top` is 3 and its `runs` 10, so the best three are of ten scored seeds or nothing is selected. With
`--runs`, a scoring that finds another number of runs to score, or two runs of one sweep at one seed, is refused before
the judge starts (the notes it prints say which seed's directory left no run and why), and one in which a run's intent
rubric could not be scored is refused after. Without `--runs` such a run is only recorded in `unscored`. Either way a
scoring that ranks fewer runs than `--top` is refused. The test scoring keeps `top`, and as it scores only the three
runs selected, its own `selected` names all of them. The spec's development set is the 50 scenarios, which its four
hours on two GPUs are sized for: a sweep ranked on the 150 names them (`--var scenarios=`) and, on a local judge, a
longer limit (`--timeout-min`).

A scoring refuses, before the judge starts and before it writes anything, a scenario file that holds a scenario one of
its runs trained on: one of the run's [natural scenarios](#repeated-candidates-and-natural-scenarios), by the ids in
its `.ruleforge-optimize/natural_scenarios.json`. The refusal names how many are shared and the first of their ids.
So the spec's default, `dev_50.jsonl`, is refused for runs trained on `dev_natural_50.jsonl` (the
[v3 configs](#the-v3-configs)): rank those on `dev_150.jsonl`. A run that scored on natural scenarios (its config
names a file of them, or its episodes hold `pooled_scenario_set.jsonl`) and has lost that record is refused too,
here and when its best ruleset in training is picked, and is not read as a run that trained on none.

#### Which rulesets a run sends

`--rulesets` says which ruleset of each run is scored. `final`, the default, is the one the run ended at, and a scoring
under it reads, asks and writes what it always did. `best_training` is the best of the rulesets the run kept, by one
of two rules, a tie going to the later episode under either. Only episodes whose kept ruleset is not the one the run
started from are counted: episode 0 scores the starting ruleset on the seed scenarios, which is no ruleset to send.

| The run | Its best ruleset in training |
|---|---|
| Scored its steps on [natural scenarios](#repeated-candidates-and-natural-scenarios) | The kept ruleset whose reward over the natural scenarios alone is highest (`natural_scenarios`). Every step scored every ruleset on those same scenarios, so the kept rulesets of all episodes are ranked on one set |
| Any other | The ruleset kept at the episode where the run's own reward for it (`reward_optimal.jsonl`'s effective reward) was highest (`kept_reward`). Each episode's reward is on the scenarios that episode had, and the generator makes that set harder from one episode to the next, so a later ruleset's reward is lower for a reason that is not the ruleset: this pick leans to a run's early episodes |

A reward over the natural scenarios is the run's own reward, taken again from what the episode's kept candidate wrote
where it was scored (its `sample_<i>/`, or `incumbent/` when the incumbent stayed): `1 -` the mean of its full-ruleset
entropies (`entropy.jsonl`) over those scenarios, less the inconsistency weight times the share of them its term
found inconsistent (`inconsistency.json`'s indicators), less the episode's weighted intent penalty as it was. The
scenarios compared are the natural ones every counted episode scored: one the run skipped part-way, or that some
episode's term left out of its rate, is left out for all of them, so each ruleset is scored on the same scenarios. An
episode whose files do not hold these readings is refused, by its number, and nothing is scored. A scenario an
episode scored twice (an accumulated set that held a natural scenario twice) counts once, by its first reading.

The pick is the highest of the episodes' scores, each one noisy draw of the judge on a few scenarios, and the score
of a ruleset at the episode that adopted it comes from the draws that chose it over the others, so the pick leans to
rulesets whose draws were lucky. It decides only which second ruleset is sent: the development set, which the run
never saw, decides between it and the last one. `both` sends the two:

```bash
uv run --no-sync python -m ruleforge.optimize.held_out --sweep-dir $S --out $O/dev --top 3 --runs 5 \
    --scenarios data/populations/dev_150.jsonl --rulesets both --min-last-episode 10
uv run --no-sync python -m ruleforge.optimize.held_out --sweep-dir $S --out $O/test --runs 3 \
    --scenarios data/populations/frozen_500_r3.jsonl --selection $O/dev/held_out.json
```

A launched scoring takes the option after `--` (`--var scenarios=data/populations/dev_150.jsonl --var runs=5 --
--rulesets both`); a hosted judge needs `--yes-spend` there too.

Both are sent because neither is a safe pick alone. The best ruleset in training is picked on a few scenarios the
run trained on (the natural ones: 50 in `dev_natural_50.jsonl`), or, for a run without them, on rewards that are each
on another set; the last ruleset is the one more episodes of amending left, which the run kept over its predecessors
on its last scenarios only. The development set then decides between them on one fixed set the run never saw.

| Under `best_training` or `both` | |
|---|---|
| A run's entries | one for each ruleset sent, named `<run>/final` or `<run>/best_training`. A run whose two rulesets hold the same rules (the same ids and text, in order), or that kept no other ruleset than it started from, has one under `both`, `<run>/final`, scored once as both (`which` names the two); under `best_training` such a run's entry is its last ruleset |
| Where each is written | `<out>/<entry>/`: the ruleset's copy, its judgments and `ruleset_source.json`, which names the run, the entry, `which`, the `episode` whose kept ruleset it is, the run's own reward for it there on that episode's scenarios (`training_effective_reward`), `best_training_episode`, `best_training_pick` (the `rule` that picked it, `natural_scenarios` or `kept_reward`; the `score` it was picked by; and `scenarios`, how many natural scenarios every counted episode was compared on, null under `kept_reward`), the file it was copied from with its SHA-256, and `why` it was sent, in a sentence |
| A row of `runs` | the run's keys and `entry`, `which`, `episode`, `training_effective_reward` and, for a best-in-training ruleset, `best_training_episode` and `best_training_pick` (both null for a run that kept no other ruleset than it started from). `rule_set` is `<entry>/posterior_sample.jsonl` |
| `selected` | entries' names. The rows are ranked together, best first, and at most one ruleset of a run is selected, its better one, so `--top 3` is three rulesets of three runs; `--per-run 2` lets both of a run's in |
| `rulesets`, `per_run` | the two options as the scoring ran, in `held_out.json` |
| `unscored` | each entry's `run` and `entry` |
| `--runs` | counts runs, each once however many rulesets it sends |

`--selection` on such a file scores the entries it selected, each at the ruleset of the episode it ranked: an entry
whose episode's ruleset has another SHA-256 now, or is gone, is refused, as is a `final` entry whose run has gone on.
It takes no `--rulesets` or `--per-run`: the selection's own are kept.

A sweep trained under an [intent gate](#the-intent-gate) is scored without a new judgment of intent, whatever
`--rulesets` is. Each run's rubric is given the scores that run kept (the `intent_draws.jsonl` of its episodes; under
`rubric_orig_standards`, the result beside each ruleset it scored), a ruleset's result here is the one it had in
training, and a row holds the verdict as `intent_gate` (`threshold`, `worst`, `mean`, `passed`). Two runs may have
scored one rule text differently, and each ruleset is read by its own run's scores. A ruleset whose rules the run's
episodes hold no score for is refused before anything is judged, since a new draw could fail a ruleset its run kept. A
ruleset whose recorded verdict is a failure is ranked in `runs` and never selected. A run keeps no such ruleset, so
one shows only when a run's records were changed after it ran. A scoring that can select fewer than `--top` is refused.

#### What a scoring writes

Each scoring writes `held_out.json` into its `--out`, a new directory, and each run's ruleset and judgments into
`<out>/<sweep directory's name>/<run's name>/`:

| Key | Holds |
|---|---|
| `schema_version` | 1 |
| `scenarios` | the file's path, SHA-256 and row count |
| `judge_seed` | the seed the judge and the panel ran at |
| `identity` | what the runs share: the task, a digest of the rules they started from (their episode 0's ruleset), the panel's settings with every interpolation resolved, the judge as each run recorded it when it started (its weights' path as resolved then) but for its seed and its logging, and the reward's weights, methods and term, rubric and panel settings as the scoring reads them |
| `selection` | the `--selection` file's path and SHA-256, or null |
| `runs` | each scored run, best first by effective reward (a tie goes to the lower seed, then to the name): its seed, last complete episode, the ruleset's path in the run, its copy's path under `--out` (`rule_set`) and SHA-256, the reward's three totals, each penalty's value (`intent_penalty`, `inconsistency_penalty`: the rate) how many scenarios the panel scored (`scored`), with a weighted term, how many its rate is over (`inconsistency_scored`) and, for runs trained under an intent gate, the verdict (`intent_gate`) |
| `top`, `selected` | `--top`, and the first `top` runs' names (every scored run without `--top`), less a run whose ruleset failed its intent gate |
| `unscored` | the runs whose intent rubric could not be scored, each with why |
| `skipped_scenarios` | the scenarios left out of every reward because a judgment of theirs ran out |
| `notes` | what the sweeps' reading noted: each directory passed over, and why |

Runs are read as `ruleforge optimize select` reads them, and `--sweep-dir` repeats: several sweeps' runs are ranked
together, which compares arms, and `--top` then selects over all of them, not per sweep. Runs that do not share the
`identity` are refused, since one reward would not be every run's; so are two runs of one name (sweep directories whose
names are the same). What the amender is told and shown (`inconsistency_feedback`, `no_verdict_rules`) is no part of
the identity. The scenario file is read whole before the judge starts: a line that is not a scenario, or a file
without one, is refused.

`--selection` takes a `held_out.json` and scores only the runs it selected, each at the ruleset it ranked: a selected
run whose last ruleset has another SHA-256 now (the run went on, or was replaced) is refused, and so is a selection
whose `identity` is not these runs'.

A scoring that leaves a ranked run's reward fewer than `--min-coverage` of the file's scenarios (0.8 by default; at
least one whatever the share) is refused and writes no `held_out.json`: its judgments stay in `--out` to read. A
scenario is left out of every run's reward when a judgment of it runs out for one ruleset, so without this floor one
ruleset that the judge cannot answer about would decide what all are ranked on. So is a scoring whose scenario file's
bytes changed while it ran. The judge the scoring starts is the one the first run recorded when it started, and the
file the runs' config names as their starting ruleset must still hold the rules their episode 0 scored: the intent
rubric scores against it.
On two H100s, one ruleset on the 50 development scenarios took about 15 minutes after the model loaded; the spec's
time limit is four hours, so give the test scoring more (`--timeout-min`), about ten times as long a ruleset. The command starts the judge from the runs' Hydra config
(`.hydra/config.yaml`), so it scores sweeps of `python -m ruleforge.launch.programs.optimize`, as the launch specs run;
a run of `ruleforge optimize` or the Python API records its judge apart from its config and is refused.

## Cost

The paper's sweep ran ten seeds, two GPUs per seed, up to 48 hours a seed, with Gemma-4-31B-it as the judge and both
agents. [docs/rerun.md](rerun.md) has that sweep's commands. Scoring the incumbent adds one candidate to every episode
from 1: with `best_of_n` 5, six rulesets are scored instead of five. As it reads the verdicts the candidates share, it
costs less than a new candidate's term: about 12-20% more ruleset scoring per episode in the [inconsistency term's
sweep](#the-inconsistency-term). Under a fixed time limit (`--timeout-min`) a run can then finish one episode fewer,
on a smaller accumulated set. The v2 sweep runs 840 minutes a seed, against the term's sweep's 720, for that reason.

With `second_round` on, a step that falls short of the target scores up to twice as many candidates (60 instead of 30),
so its scoring roughly doubles. The term's sweep never reached the target: none of its 66 scenario-generation steps
selected 20 scenarios at or above 0.9 (the most was 8), so every v2 step can be expected to run round 2. The step took
about 13% of an episode's time from episode 1 on in that sweep, so round 2 adds about as much again. The 840 minutes
cover the incumbent, not round 2: with both, an episode can take up to about 30% longer than in the term's sweep,
against the 17% that 840 minutes adds to 720, so a v2 seed can finish an episode fewer than the term's sweep did.
About 930 minutes a seed would keep its episode count.
`show_step_candidates` makes the generator's prompt longer. In a late episode of the term's sweep, replayed with
another step's batches standing in for round 2, round 2's last batch lists 50 scenarios. That is 14,000 to 19,000
tokens more on a prompt of 50,000 to 62,000. The generator's history (the step's posterior update and the next step's
prompt) shows round 2's 30 scenarios too, 9,500 to 13,000 tokens more. Both stay well below the agent model's
262,144-token limit.
