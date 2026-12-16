"""Drive the staged sweep: each arm's ten seeds run to a cut, share their kept edits, and are continued.

    uv run --no-sync --with modal python results/editing_harness/drive.py --stages 2,5,8,10 [--arms a,b] [--go]

Without --go every launch is a dry run and nothing is written to the volume. Nothing here throttles the judge: two arms'
twenty runs ask for more tokens a minute than its limit gives, so the limit sets the pace and a refused call waits.
More arms at once (--at-once) finish no sooner, cost more Modal time and bring a stage near Modal's 24 hours. An arm's
state is a JSON file beside this one, so a driver that stopped is started again with the same command: a stage with a
launch id is followed, never launched twice, and one whose launch was cut short (`launching` without an id) stops its
arm until a person has looked.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = next(p for p in HERE.parents if (p / "pyproject.toml").is_file())
ROOT = REPO / "experiments/results"
VOLUME = os.environ.get("RULEFORGE_MODAL_VOLUME", "ruleforge-editing-harness")
COMMIT = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
ARMS = ["rlm_screened", "plain", "rlm", "rlm_clm", "rlm_clm_screened", "agents", "prime_agent_hosted"]
SEEDS = 10
LOCK = threading.Lock()


def say(arm, text):
    with LOCK:
        line = f"{time.strftime('%m-%d %H:%M:%S', time.gmtime())} [{arm}] {text}"
        print(line, flush=True)
        with open(HERE / "drive.log", "a") as log:
            log.write(line + "\n")


def run(args, tries=1):
    """Run a command in the repo and return its output; the last of `tries` failures raises."""
    for attempt in range(tries):
        done = subprocess.run(args, cwd=REPO, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        if done.returncode == 0:
            return done.stdout
        time.sleep(30 * (attempt + 1) if attempt + 1 < tries else 0)
    raise RuntimeError(f"{' '.join(map(str, args[:8]))} ... exited {done.returncode}: {done.stdout[-1500:]}")


def task_of(arm):
    return "openai_inconsistency_v3" + ("" if arm == "plain" else f"_{arm}")


def judge_args(qwen):
    if qwen:
        return ["--secret", "RULEFORGE_CHAT_SERVER_URL", "--secret", "RULEFORGE_CHAT_SERVER_KEY"]
    return ["--secret", "ANTHROPIC_API_KEY"]


def launch(arm, stage, to, before, options):
    """Launch the arm's seeds to episode `to`, continuing the launch `before` with its shared files; its id."""
    task = task_of(arm)
    args = ["ruleforge", "jobs", "launch", "job", "--spec", "ruleforge_two_models", "--backend", "modal",
            "--allow-dirty", "--expect-commit", COMMIT, *judge_args(options.qwen), "--secret", "OPENAI_API_KEY",
            "--axis", f"judge_model.seed+agent_model.seed=1..{SEEDS}", "--var", f"task=modelspec/{task}",
            "--var", f"run_name=sweep3_{arm}_to{to}", "--output", "sweep/{task}/{launch_id}/{member}"]
    if options.qwen:
        args += ["--var", "judge=qwen4-35b-a3b"]
    if not options.go:
        args.append("--dry-run")
    args += ["--", f"max_episodes={to}", "scenario_generation.termination_episodes=12",
             f"judge_model.max_concurrency={options.concurrency}", "+confirm_spend=true"]
    if before:
        args += [f"+continue_from=experiments/results/sweep/modelspec/{task}/{before}/{{member}}",
                 f"rule_amendment.shared_edits_path=experiments/results/shared_edits/{before}/{{member}}.jsonl"]
    out = run(args)
    if not options.go:
        assert out.count("python -m ruleforge.launch.programs.optimize") == SEEDS, out[-800:]
        return "DRY"
    return re.search(r"== launch (\S+) \(modal", out).group(1)


def wait(arm, launch_id):
    """Return once every run of the launch succeeded; raises for one that ended otherwise."""
    last = None
    while True:
        states = json.loads(run(["ruleforge", "jobs", "status", "--json", launch_id], tries=6).strip().splitlines()[-1])
        states = {name: job["state"] for name, job in states["states"].items()}
        if states != last:
            say(arm, f"{launch_id}: {states}")
            last = states
        if all(state == "succeeded" for state in states.values()):
            return
        if all(state not in ("running", "pending", "submitted") for state in states.values()):
            raise RuntimeError(f"{launch_id} ended with {states}")
        time.sleep(120)


def mirror(task, launch_id, episode, into):
    """Copy from the volume the few files of each run that `ruleforge.optimize.shared_edits` reads."""
    import modal

    volume = modal.Volume.from_name(VOLUME)
    for member in range(SEEDS):
        run_dir = f"sweep/modelspec/{task}/{launch_id}/{member}"
        names = [entry.path for folder in (".hydra", ".ruleforge-optimize")
                 for entry in volume.listdir(f"{run_dir}/{folder}") if entry.type == modal.volume.FileEntryType.FILE]
        names.append(f"{run_dir}/episode_0/rule_amendment/sample_0/posterior_sample.jsonl")
        names += [f"{run_dir}/episode_{number}/rule_amendment/{name}.jsonl" for number in range(episode + 1)
                  for name in ("optimal_rule_set", "reward_optimal")]
        for name in names:
            target = into / str(member) / Path(name).relative_to(run_dir)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b"".join(volume.read_file(name)))


def share(arm, launch_id, episode, upload=True):
    """Write each seed's file of the other seeds' kept edits and put them on the volume."""
    task, files, copies = task_of(arm), ROOT / "shared_edits" / launch_id, HERE / "mirror" / launch_id
    if not files.exists():
        part = files.with_name(files.name + ".part")
        if part.exists() or copies.exists():
            raise RuntimeError("Partial exchange exists. Inspect the interrupted stage before resuming.")
        mirror(task, launch_id, episode, copies)
        for member in range(SEEDS):
            others = [arg for other in range(SEEDS) if other != member for arg in ("--run", str(copies / str(other)))]
            out = run([sys.executable, "-m", "ruleforge.optimize.shared_edits", *others, "--for",
                       str(copies / str(member)), "--episode", str(episode), "--out", str(part / f"{member}.jsonl")])
            say(arm, "sharing file " + re.sub(r".*/", "", out.strip().splitlines()[-1])[:60])
        part.rename(files)
    if upload:
        run(["modal", "volume", "put", "--force", VOLUME, str(files), f"shared_edits/{launch_id}"], tries=3)


def drive(arm, stages, options):
    """Take the arm through its stages; a failure stops this arm alone."""
    path = HERE / "state" / f"{arm}.json"
    state = json.loads(path.read_text()) if path.exists() and options.go else {}

    def keep():
        path.parent.mkdir(exist_ok=True)
        path.with_suffix(".tmp").write_text(json.dumps(state, indent=1))
        path.with_suffix(".tmp").replace(path)

    before = None
    try:
        for index, to in enumerate(stages):
            stage = state.setdefault(str(to), {})
            if stage.get("launching") and not stage.get("launch"):
                raise RuntimeError(f"stage to episode {to} was being launched when the driver stopped: look for its "
                                   "launch before anything else, then write its id into the state file")
            if not stage.get("launch"):
                if before and options.go:
                    share(arm, before, stages[index - 1])
                if options.go:
                    stage["launching"] = True
                    keep()
                stage["launch"] = launch(arm, index, to, before, options)
                say(arm, f"stage to episode {to}: {stage['launch']}")
                if options.go:
                    keep()
            before = stage["launch"]
            if options.go and not stage.get("ended"):
                wait(arm, before)
                stage["ended"] = True
                keep()
        say(arm, "done" if options.go else "dry run passed")
        return True
    except Exception as error:
        say(arm, f"STOPPED: {error}")
        return False


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stages", default="2,5,8,10")
    parser.add_argument("--arms", default=",".join(ARMS))
    parser.add_argument("--at-once", type=int, default=2)
    parser.add_argument("--concurrency", type=int, default=64)
    parser.add_argument("--qwen", action="store_true", help="use the configured low-effort Qwen4 server")
    parser.add_argument("--go", action="store_true", help="launch paid runs")
    options = parser.parse_args()
    arms, stages = options.arms.split(","), [int(x) for x in options.stages.split(",")]
    assert set(arms) <= set(ARMS) and stages == sorted(set(stages)), "unknown arm, or stages out of order"
    os.environ["RULEFORGE_MODAL_VOLUME"] = VOLUME
    with ThreadPoolExecutor(options.at_once) as pool:
        results = list(pool.map(lambda arm: drive(arm, stages, options), arms))
    sys.exit(0 if all(results) else 1)
