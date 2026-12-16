"""Print the numbers of the report's appendix on why our harness beat Prime Agent and compare with expected_why.txt.

Gaps subtract Prime Agent (P) from our harness (F). Ambiguity is 1 minus the agreement that check.py prints.
"""

from collections import Counter
import hashlib
from statistics import mean

import numpy as np

import check
from check import matrix, read, rule

AMENDERS = {"F": "Our harness", "P": "Prime Agent"}
RULESETS = dict(zip(check.names, "Initial,Ours 1,Ours 2,Ours 3,Prime 1,Prime 2,Prime 3".split(",")))


def shared_keys(records):
    """The scenarios that every one of the records scores, in a fixed order."""
    return sorted(set.intersection(*map(set, records)))


def split_rewards():
    """The reward gap per judge and set, apart for scenarios with inconsistent and consistent initial judgments."""
    test, dev = read("test_cases"), read("dev_cases")
    finals = {tag: cases for tag, cases in dev.items() if tag.endswith("-5")}
    return {
        "Test, Haiku": split(test["Haiku"], test["Haiku"]["Start"]),
        "Test, Qwen4": split(test["low"], test["low"]["Start"]),
        "Development 1": split(finals, dev["Start1"]),
        "Development 2": split(finals, dev["Start2"]),
    }


def split(rulesets, initial):
    """Group scenarios by the initial judgments, average each amender's rulesets and bootstrap the gap in each group."""
    keys = shared_keys(rulesets.values())
    groups = {}
    for label, wanted in (("inconsistent", True), ("consistent", False)):
        ids = [k for k in keys if (initial[k][1] != max(initial[k][2])) == wanted]
        ours, prime = (
            np.mean([matrix(cases, ids)[:3] for tag, cases in rulesets.items() if tag.startswith(arm)], axis=0)
            for arm in AMENDERS
        )
        reward, agreement, inconsistency = ours - prime
        draws = np.random.default_rng(0).choice(reward, size=(10000, len(ids))).mean(axis=1)
        groups[label] = {
            "n": len(ids),
            "gap": reward.mean(),
            "interval": np.quantile(draws, [0.025, 0.975]).tolist(),
            "ambiguity": -agreement.mean(),
            "inconsistency": inconsistency.mean(),
            "contribution": reward.sum() / len(keys),
        }
    return groups


def joint_judgments(cases, keys):
    """Scenarios whose two readings are both no, unsure and yes, those where they differ, and the mean ambiguity."""
    _, agreement, differ, _, whole, strongest, _ = matrix(cases, keys)
    both = [int(((whole == v) & (strongest == v)).sum()) for v in range(3)]
    return [*both, int(differ.sum()), 1 - agreement.mean()]


def kept_rules(arm, episode):
    """Over an amender's ten rulesets kept after an episode: mean words, mean ordinary rules changed, counts of
    rulesets with a meta-rule and with one that asks for the strongest individual judgment."""
    initial, facts = rule("Start"), read("why")["rules"]
    for tag in check.names[1:]:  # The archived word counts must fit the texts that rules/ holds.
        for text in rule(tag).values():
            fact = facts.get(hashlib.sha256(text.encode()).hexdigest())
            assert fact is None or fact["words"] == len(text.split())
    rows = []
    for kept in read("training"):
        if (kept["arm"], kept["episode"]) != (arm, episode):
            continue
        words = {name: len(text.split()) for name, text in initial.items()}
        words |= {name: facts[text]["words"] for name, text in kept["edits"].items()}
        metas = kept["edits"].keys() - initial.keys()
        strongest = any(facts[kept["edits"][name]]["strongest"] for name in metas)
        rows.append([sum(words.values()), len(kept["edits"]) - len(metas), len(metas), strongest])
    assert len(rows) == 10
    words, changed, metas, strongest = zip(*rows)
    return mean(words), mean(changed), sum(metas), sum(strongest)


def searches(arm):
    """An amender's reward on the fixed scenarios by episode, its changes by what won, and counts of its sessions."""
    kept = {(x["seed"], x["episode"]): x for x in read("training") if x["arm"] == arm}
    reward = {k: matrix(x["cases"], sorted(check.fixed))[0].mean() for k, x in kept.items()}
    curve = [mean(reward[seed, episode] for seed in range(1, 11)) for episode in range(6)]
    changes, counts = Counter(), Counter()
    sessions = {"tested": Counter(), "untested": Counter()}
    for stage in read("compute"):
        if stage["arm"] != arm:
            continue
        seed = stage["seed"]
        for episode, step in enumerate(stage["steps"], stage["end"] - len(stage["steps"]) + 1):
            winner, candidates = kept[seed, episode]["index"], step["candidates"]
            assert candidates[str(winner)][0]
            assert (winner != -1) == (kept[seed, episode]["edits"] != kept[seed, episode - 1]["edits"])
            source = {-1: "current ruleset", 5: "shared proposal"}.get(winner, "session")
            counts[source] += 1
            change = (reward[seed, episode] - reward[seed, episode - 1]) / 10
            changes["before the exchange" if episode <= 2 else source] += change
            # Of the sessions that ran a draft test, those where the judge scored at least one scenario.
            used = read("why")["tested"][str(seed)][episode - 1] if arm == "F" else []
            tested = {i for i, (_, judged) in zip(used, step["draft"], strict=True) if judged}
            for i in range(5):
                group = sessions["tested" if i in tested else "untested"]
                distinct = str(i) in candidates
                group["sessions"] += 1
                group["wins"] += winner == i
                group["distinct edits"] += distinct
                group["pass the intent drift check"] += distinct and candidates[str(i)][0]
    assert abs(curve[-1] - curve[0] - sum(changes.values())) < 1e-10
    return curve, changes, counts, sessions


def adoptions(tag, name):
    """The runs that end with a ruleset's wording of a rule, and the run, episode and proposal at which it enters."""
    text = hashlib.sha256(rule(tag)[name].encode()).hexdigest()
    ends, entries = [], []
    for seed in range(1, 11):
        trail = [x for x in read("training") if (x["arm"], x["seed"]) == (tag[0], seed)]
        holds = [x["edits"].get(name) == text for x in trail]
        if holds[-1]:
            ends.append(seed)
        for before, now, x in zip(holds, holds[1:], trail[1:]):
            if now and not before:
                entries.append((seed, x["episode"], "shared" if x["index"] == 5 else "own"))
    return ends, entries


def report():
    """The appendix's numbers as lines of text, in its order."""
    lines = ["Reward gap by initial judgments: n, gap, 95% interval, ambiguity, inconsistency, share of the mean gap"]
    for name, groups in split_rewards().items():
        for label, g in groups.items():
            low, high = g["interval"]
            lines.append(f"{name}, {label}: {g['n']}, {g['gap']:+.4f} [{low:+.4f}, {high:+.4f}], "
                         f"{g['ambiguity']:+.4f}, {g['inconsistency']:+.4f}, {g['contribution']:+.4f}")

    test = read("test_cases")["Haiku"]
    keys = shared_keys(test.values())
    table = {tag: joint_judgments(test[tag], keys) for tag in check.names}
    lines.append(f"Both readings on {len(keys)} test scenarios: no, unsure, yes | inconsistent | ambiguity")
    for tag, (no, unsure, yes, differ, ambiguity) in table.items():
        lines.append(f"{RULESETS[tag]}: {no}, {unsure}, {yes} | {differ} | {ambiguity:.4f}")
    gap = np.mean([table[t] for t in ("F1", "F2", "F3")], 0) - np.mean([table[t] for t in ("P1", "P2", "P3")], 0)
    lines.append(f"Mean gap: no {gap[0]:+.1f}, yes {gap[2]:+.1f}, inconsistent {gap[3]:+.1f}")
    parts = -gap[4], -0.25 * gap[3] / len(keys)
    lines.append(f"Reward gap {sum(parts):+.4f}: from ambiguity {parts[0]:+.4f}, from inconsistency {parts[1]:+.4f}")

    initial = rule("Start")
    lines.append(f"Words in the initial ruleset: {sum(len(text.split()) for text in initial.values())}")
    lines.append("Rules Prime 3 changes: " + ", ".join(k for k, v in rule("P3").items() if initial.get(k) != v))
    lines.append("Kept rulesets: mean words, mean ordinary rules changed, with a meta-rule, with one on the strongest")
    for arm, label in AMENDERS.items():
        for episode in (1, 5):
            words, changed, metas, strongest = kept_rules(arm, episode)
            lines.append(f"{label}, episode {episode}: {words:.1f}, {changed:.1f}, {metas}, {strongest}")

    ours, prime = (searches(arm) for arm in AMENDERS)
    gaps = " ".join(f"{a - b:+.4f}" for a, b in zip(ours[0], prime[0]))
    lines.append("Fixed training reward gap by episode: " + gaps)
    gaps = ", ".join(f"{k} {ours[1][k] - prime[1][k]:+.4f}" for k in sorted(ours[1]))
    lines.append("Its change by what won: " + gaps)
    for label, (_, _, counts, sessions) in zip(AMENDERS.values(), (ours, prime)):
        lines.append(f"{label}, episodes won: " + ", ".join(f"{k} {counts[k]}" for k in sorted(counts)))
        total = sessions["tested"] + sessions["untested"]
        for name, group in [("all", total), *(sessions.items() if label == "Our harness" else [])]:
            lines.append(f"{label}, {name} sessions: " + ", ".join(f"{k} {v}" for k, v in group.items()))

    holds, entries = adoptions("F3", "Rule 42")
    lines.append(f"Runs that end with Ours 3's wording of Rule 42: {len(holds)} {holds}")
    lines.append("It enters at (run, episode, proposal): " + ", ".join(map(str, entries)))
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    output = report()
    print(output, end="")
    assert output == (check.here / "expected_why.txt").read_text(), "results differ from the archived report"
