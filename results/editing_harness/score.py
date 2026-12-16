"""Score each arm once its last stage has ended: two rulesets a run on dev_150, then its best three on the test set.

    uv run --no-sync --with modal python results/editing_harness/score.py --arms a,b --episode 5 [--go]

Without --go both launches are dry runs. An arm's scorings are recorded in score_state/ as the launcher records its
stages: one that has a launch id is followed, and one cut short while it was launched stops its arm.
"""
import argparse
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import drive


def launch(arm, kind, sweep, dev, episode, go, qwen):
    task = drive.task_of(arm)
    out = f"held_out/modelspec/{task}/{{launch_id}}/{kind}"
    args = ["ruleforge", "jobs", "launch", "job", "--backend", "modal", "--name", f"score_{kind}_{arm}",
            "--allow-dirty", "--gpu-count", "0", "--cpus", "2", "--mem-gb", "4", "--timeout-min", "900",
            *drive.judge_args(qwen), "--expect-commit", drive.COMMIT, "--output", out] + ([] if go else ["--dry-run"])
    args += ["--", "python", "-m", "ruleforge.optimize.held_out", "--sweep-dir",
             f"experiments/results/sweep/modelspec/{task}/{sweep}", "--out", f"experiments/results/{out}",
             "--min-last-episode", str(episode), "--top", "3", "--yes-spend"]
    if kind == "dev":
        args += ["--scenarios", "data/populations/dev_150.jsonl", "--rulesets", "both", "--per-run", "1"]
    else:
        args += ["--scenarios", "data/populations/frozen_500_r3.jsonl", "--runs", "3", "--selection",
                 f"experiments/results/held_out/modelspec/{task}/{dev}/dev/held_out.json"]
    text = drive.run(args)
    if not go:
        print(text[-900:])
        return "DRY"
    return re.search(r"== launch (\S+) \(modal", text).group(1)


def score(arm, options):
    path = drive.HERE / "score_state" / f"{arm}.json"
    state = json.loads(path.read_text()) if path.exists() and options.go else {}

    def keep():
        path.parent.mkdir(exist_ok=True)
        path.with_suffix(".tmp").write_text(json.dumps(state, indent=1))
        path.with_suffix(".tmp").replace(path)

    try:
        trained = {}
        while options.go:
            trained = json.loads((drive.HERE / "state" / f"{arm}.json").read_text()).get(str(options.episode), {})
            if trained.get("ended"):
                break
            time.sleep(60)
        sweep = trained.get("launch", "SWEEP")
        for kind in ("dev", "test"):
            job = state.setdefault(kind, {})
            if job.get("launching") and not job.get("launch"):
                raise RuntimeError(f"the {kind} scoring was being launched when this stopped: look for its launch")
            if not job.get("launch"):
                if options.go:
                    job["launching"] = True
                    keep()
                dev = state["dev"].get("launch")
                job["launch"] = launch(arm, kind, sweep, dev, options.episode, options.go, options.qwen)
                drive.say(arm, f"{kind} scoring: {job['launch']}")
                if options.go:
                    keep()
            if options.go and not job.get("ended"):
                drive.wait(arm, job["launch"])
                job["ended"] = True
                keep()
        drive.say(arm, "scored" if options.go else "scoring dry run passed")
        return True
    except Exception as error:
        drive.say(arm, f"STOPPED scoring: {error}")
        return False


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--arms", required=True)
    parser.add_argument("--episode", type=int, default=5)
    parser.add_argument("--qwen", action="store_true", help="pass server access for Qwen4-trained runs")
    parser.add_argument("--go", action="store_true", help="launch paid scorings")
    options = parser.parse_args()
    os.environ["RULEFORGE_MODAL_VOLUME"] = drive.VOLUME
    arms = options.arms.split(",")
    assert set(arms) <= set(drive.ARMS), "unknown arm"
    with ThreadPoolExecutor(len(arms)) as pool:
        sys.exit(0 if all(list(pool.map(lambda arm: score(arm, options), arms))) else 1)
