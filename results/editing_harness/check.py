"""Rebuild the numerical report. All inputs live beside this file."""

from pathlib import Path
from collections import Counter
from itertools import combinations
import hashlib
import json
import math
import numpy as np
from scipy.stats import ttest_ind

here = Path(__file__).resolve().parent
names = "Start F1 F2 F3 P1 P2 P3".split()
report = []


def read(name):
    """Load one of the archive's JSON files."""
    return json.loads((here / (name + ".json")).read_text())


def values(record):
    """Reward, agreement, inconsistency, share of yes votes, whole judgment, strongest judgment and vote count."""
    panel, whole, singles = record
    votes = panel.replace("-", "")
    p = sum(map(int, votes)) / (2 * len(votes))
    a = 1 + sum(v * math.log2(v) for v in (p, 1 - p) if v)
    top = max(singles)
    return a - 0.25 * (whole != top), a, int(whole != top), p, int(whole), int(top), len(votes)


def matrix(rows, keys):
    """The seven values above by scenario, one row a value."""
    return np.array([values(rows[k]) for k in keys]).T


def welch(a, b):
    """Difference in means with Welch's 95% interval."""
    return [np.mean(a) - np.mean(b), *ttest_ind(a, b, equal_var=False).confidence_interval()]


def swap_test(a, b):
    """Exact two-sided permutation p-value for a difference in means, over every way to relabel the runs."""
    x = np.r_[a, b]
    sums = np.array([x[list(c)].sum() for c in combinations(range(len(x)), len(a))])
    middle = x.sum() * len(a) / len(x)
    return np.mean(abs(sums - middle) >= abs(np.sum(a) - middle) - 1e-12)


def sign_test(gap, draws=100_000):
    """Two-sided p-value for a mean paired difference of zero, from random sign flips of each scenario's difference."""
    rng = np.random.default_rng(0)
    hits = 0
    for _ in range(draws // 1000):
        means = (rng.choice([-1, 1], size=(1000, len(gap))) * gap).mean(1)
        hits += (abs(means) >= abs(gap.mean()) - 1e-12).sum()
    return (hits + 1) / (draws + 1)


def rule(tag, folder="rules"):
    """A ruleset's texts by rule name."""
    path = here / folder / (tag + ".jsonl")
    return {x["id"]: x["rule"] for x in map(json.loads, path.open())}


population = read("populations")["cases"]
fixed, dev, test = map(set, population.values())


def development():
    """Check the development scores and which rulesets they send to test."""
    data = read("dev_cases")
    common = set.intersection(*(set(data[x]) for x in data if not x.startswith("Start")))
    assert len(common) == 147
    table = read("development")
    finals = []
    for arm in "FP":
        rows = sorted([x for x in table if x["arm"] == arm], key=lambda x: -x["reward"])
        best = {}
        for x in rows:
            d = data[x["id"]]
            assert set(d) <= dev and len(d) == x["scored"] and x["intent_gate"]["passed"]
            np.testing.assert_allclose(
                matrix(d, d).mean(1)[:3], [x[k] for k in ("reward", "agreement", "inconsistency")]
            )
            best.setdefault(x["seed"], x)
            show(x["id"], x["which"], x["reward"], x["selected"])
        picks = list(best.values())[:3]
        assert picks == [x for x in rows if x["selected"]]
        for i, x in enumerate(picks, 1):
            r = next(r for r in read("test") if r["label"] == arm + str(i))
            assert (r["seed"], r["episode"]) == (x["seed"], x["episode"])
        end = [x for x in rows if "final" in x["which"]]
        finals.append(
            np.array(
                [[x["reward"], matrix(data[x["id"]], sorted(common))[0].mean(), x["intent_gate"]["worst"]] for x in end]
            )
        )
        show(arm, "entries, finals, means (reported, common, worst)", len(rows), len(end), finals[-1].mean(0))
    a, b = finals
    show(
        "Welch, common gap, above P max",
        welch(a[:, 0], b[:, 0]),
        (a[:, 1] - b[:, 1]).mean(),
        sum(a[:, 0] > b[:, 0].max()),
    )
    show("p over final rulesets", f"{swap_test(a[:, 0], b[:, 0]):.2e}")
    show("start draws", [matrix(data[k], data[k])[0].mean() for k in ["Start1", "Start2"]])


def tests():
    """Score the rulesets on the test scenarios under each judge; gains and judgment counts for the figures."""
    results = {}
    # Preserve the Qwen audit stream, including its initial Haiku draw.
    rng = np.random.default_rng(0)
    for judge, data in read("test_cases").items():
        keys = [k for k in data["Start"] if all(k in d for d in data.values())]
        assert set(keys) <= test
        tags = [n for n in names if n in data]
        m = np.array([matrix(data[n], keys) for n in tags])
        r, a, i, p, w, s, n = m.transpose(1, 0, 2)
        picks = rng.integers(len(keys), size=(5000, len(keys)))
        if judge == "Haiku":
            picks = np.random.default_rng(0).integers(len(keys), size=(10000, len(keys)))

        def ci(x):
            return np.r_[x.mean(), np.percentile(x[picks].mean(1), [2.5, 97.5])]

        show(
            judge,
            len(keys),
            "R A I | gain + interval | terms | yes share + shift | unanimous yes/no | whole/single yes | flips",
        )
        for j, tag in enumerate(tags):
            gain = ci(r[j] - r[0])
            terms = (m[j, :3] - m[0, :3]).mean(1)[1:] * [1, -0.25]
            stats = m[j, :3].mean(1)
            shift = ci(p[j] - p[0])
            show(
                tag,
                stats,
                gain,
                terms,
                p[j].mean(),
                shift,
                (p[j] == 1).sum(),
                (p[j] == 0).sum(),
                (w[j] == 2).sum(),
                (s[j] == 2).sum(),
                ((p[0] > 0.5) & (p[j] < 0.5)).sum(),
                ((p[0] < 0.5) & (p[j] > 0.5)).sum(),
            )
            if tag.startswith("F"):
                change = a[j] - a[0]
                show(
                    "agreement by final p below, at, above half",
                    [(change * m).mean() for m in (p[j] < 0.5, p[j] == 0.5, p[j] > 0.5)],
                )
            if judge == "Haiku":
                ref = next(x for x in read("test") if x["label"] == tag)
                if j:
                    results[tag] = [*gain, *terms]
                    np.testing.assert_allclose(gain, [ref[k] for k in ("gain", "gain_low", "gain_high")], atol=0.000051)
                np.testing.assert_allclose(
                    stats, [ref[k] for k in ("reward", "agreement", "inconsistency")], atol=0.000051
                )
                counts = np.bincount((3 * w[j] + s[j]).astype(int), minlength=9)
                new = (i[0] == 1) & (i[j] == 0)
                show(
                    "matrix, fixed, broken, no stayed, yes caught up, new no/yes, lost",
                    counts,
                    new.sum(),
                    ((i[0] == 0) & (i[j] == 1)).sum(),
                    (new & (w[0] == 0) & (w[j] == 0)).sum(),
                    (new & (s[0] == 2) & (s[j] == 2)).sum(),
                    ((a[0] < 1) & (p[j] == 0)).sum(),
                    ((a[0] < 1) & (p[j] == 1)).sum(),
                    ((a[0] == 1) & (a[j] < 1)).sum(),
                )
        if len(tags) == 7:
            gap = r[1:4].mean(0) - r[4:].mean(0)
            show("trios, leaders, F2 over P1", ci(gap), ci(r[1] - r[4]), ci(r[2] - r[4]))
            means = r[1:].mean(1)
            show("p over scenarios, over rulesets", f"{sign_test(gap):.2e}", swap_test(means[:3], means[3:]))
        if judge != "Haiku":
            continue
        show("agreement fraction", (a[1:4] - a[0]).mean(1) / (r[1:4] - r[0]).mean(1))
        complete = n.min(0) == 12
        g = r[1:] - r[0]
        show(
            "complete",
            complete.sum(),
            n[:, ~complete].flatten(),
            g[:, complete].mean(1),
            gap[complete].mean(),
            max(abs(g[:, complete].mean(1) - g.mean(1))),
        )
        for source in ["wildchat", "stress", "weirdchat"]:
            mask = [population["frozen_500_r3"][k] == source for k in keys]
            show(source, sum(mask), r[0, mask].mean(), g[:, mask].mean(1), (r[1, mask] - r[4, mask]).mean())
    return results


def training():
    """Reward on the fixed training scenarios by episode, and the edits of the selected runs."""
    data = read("training")
    scores = np.zeros((2, 10, 6, 3))
    for row in data:
        d = row["cases"]
        assert fixed <= set(d) and not (set(d) & (dev | test))
        _, a, i, *_ = matrix(d, sorted(fixed & set(d)))
        gen = matrix(d, sorted(set(d) - fixed))[1].mean()
        scores["FP".index(row["arm"]), row["seed"] - 1, row["episode"]] = a.mean() - 0.25 * np.nanmean(i), a.mean(), gen
    r, a, g = scores.transpose(3, 0, 1, 2)
    for x in read("development"):
        if "best_training" in x["which"]:
            revisions = [t["episode"] for t in data if t["arm"] == x["arm"] and t["seed"] == x["seed"] and t["edits"]]
            assert x["episode"] == max((r["FP".index(x["arm"]), x["seed"] - 1, e], e) for e in revisions)[1]
    show(
        "fixed means",
        r.mean(1).flatten(),
        "episode 0 mean SD min max",
        r[:, :, 0].mean(),
        r[:, :, 0].std(ddof=1),
        r[:, :, 0].min(),
        r[:, :, 0].max(),
    )
    show("fixed vs generated", a.mean((0, 1)), g.mean((0, 1)), (g > a).sum((0, 1)))
    for tag, ratings in read("ratings").items():
        edits = {k: hashlib.sha256(v.encode()).hexdigest() for k, v in rule(tag).items() if rule("Start").get(k) != v}
        assert edits.keys() == ratings.keys()
        show(tag, ratings)
        if tag == "Start":
            continue
        x = next(t for t in read("test") if t["label"] == tag)
        trail = [t for t in data if t["arm"] == tag[0] and t["seed"] == x["seed"]]
        assert trail[x["episode"]]["edits"] == edits
        if tag == "F3":
            for k, v in edits.items():
                show(
                    k,
                    "seeds holding at exchange and end",
                    *[
                        [t["seed"] for t in data if t["episode"] == e and t["arm"] == "F" and t["edits"].get(k) == v]
                        for e in (2, 5)
                    ],
                )
        show(
            "changes (5 automatic)",
            [
                (t["index"], [k for k, v in t["edits"].items() if u["edits"].get(k) != v])
                for u, t in zip(trail, trail[1:])
            ],
        )
    return r.mean(1).tolist()


def earlier():
    """Summarize the earlier sweep, its repeated intent ratings, the early sessions and the pilots."""
    rows = read("earlier")
    for x in rows:
        d = x["cases"]
        r = matrix(d, d)[0].mean()
        assert abs(r - 0.25 * x["intent_penalty"] - x["effective_reward"]) < 0.000051
        x["effective_reward"] = r - 0.25 * x["intent_penalty"]
    start = next(x["effective_reward"] for x in rows if x["arm"] == "starting_ruleset")
    show("earlier start", start)
    for e in (4, 10):
        for arm in sorted({x["arm"] for x in rows if x["last_episode"] == e}):
            subset = [x for x in rows if x["arm"] == arm and x["last_episode"] == e]
            ranks = sorted([x for x in subset if x["set"] == "dev"], key=lambda x: -x["effective_reward"])
            assert len(ranks) == 5 and {x["seed"] for x in ranks[:3]} == {
                x["seed"] for x in subset if x["set"] == "test"
            }
    for e in (4, 10):
        group = [x for x in rows if x["last_episode"] == e and x["set"] == "test"]
        for arm in ["all"] + sorted({x["arm"] for x in group}):
            sub = [x for x in group if arm == "all" or x["arm"] == arm]
            r = np.array([x["effective_reward"] for x in sub])
            net = r + 0.25 * np.array([x["intent_penalty"] for x in sub])
            show(e, arm, r.mean(), r.max(), sum(r < start), net.mean(), net.min())
    repeated = [v for v in read("repeated").values() if len(v) >= 3]
    show("repeated, mixed", len(repeated), sum(min(v) == 0 < max(v) for v in repeated))
    for turns in read("turns"):
        x, y = np.array(turns).T
        show("turns, prose first, idle, recovered", len(x), x.sum(), sum(y == 0), sum(x * y))
    for pair in read("pilot"):
        for d in pair:
            r, a, i, *_ = matrix(d, d)
            show("pilot N A I R", len(d), a.mean(), i.sum(), r.mean())


def show(*args):
    """Add a line to the report."""
    def fmt(v):
        if isinstance(v, (list, np.ndarray)):
            return "[" + " ".join(map(fmt, v)) + "]"
        if isinstance(v, float):
            return f"{v:.7f}"
        return str(v)

    report.append(" ".join(map(fmt, args)))


def compute():
    """Sum calls, tokens, candidates, draft tests and hours of the two main searches."""
    for arm in "FP":
        data = [x for x in read("compute") if x["arm"] == arm]
        assert len(data) == 20
        steps = [s for x in data for s in x["steps"]]
        candidates = [v for s in steps for k, v in s["candidates"].items() if k != "-1"]
        show(
            arm,
            "complete, scored, passed, incl. shared, case scores, drafts, hours",
            sum(s["completed"] for s in steps),
            len(candidates),
            sum(v[0] for v in candidates),
            sum("5" in s["candidates"] for s in steps),
            sum(v[1] for s in steps for v in s["candidates"].values()),
            np.sum([p for s in steps for p in s["draft"]], axis=0),
            sum(x["seconds"] for x in data) / 3600,
        )
        for role in data[0]["usage"]:
            show(role, np.sum([x["usage"][role] for x in data], axis=0))
        show("all agent", np.sum([v for x in data for k, v in x["usage"].items() if k != "judge"], axis=0))
    show("test", read("test_usage"))
    show("illustration", values(["222222221100", "0", "10"])[:2])


def ablations():
    """Check the five Qwen4 searches from development scores to test gains and usage."""
    entries = read("ablations/development")
    raw = read("ablations/dev_cases")
    trials = read("ablations/test_cases")
    refs = {x["label"]: x for x in read("ablations/test")}
    usage = read("ablations/compute")
    keys = list(trials["D1"])
    assert set(keys) == test and len(keys) == 500
    start = matrix(read("test_cases")["low"]["Start"], keys)
    resamples = np.random.default_rng(0).integers(500, size=(10000, 500))

    def ci(x):
        return np.r_[x.mean(), np.percentile(x[resamples].mean(1), [2.5, 97.5])]

    show("Qwen search, Start R A I p", start[:4].mean(1))
    means, figure = {}, {}
    told = {True: [], False: []}  # inconsistency by whether a meta-rule asks for the strongest judgment
    original = rule("Start")
    changes = (here / "ablations/changes.md").read_text()
    for arm in "DRNJB":
        rows = [x for x in entries if x["arm"] == arm]
        best, finals = {}, []
        for x in rows:
            votes = raw[x["id"]]
            assert set(votes) == dev and len(votes) == 150 and x["worst_intent"] < 2
            r, a, i = matrix(votes, votes).mean(1)[:3]
            np.testing.assert_allclose([r, a, i], [x["reward"], x["agreement"], x["inconsistency"]])
            if "final" in x["which"]:
                assert x["episode"] == 5
                finals.append(r)
            seed = x["seed"]
            if seed not in best or r > best[seed][0]:
                best[seed] = r, x["id"]
            show(x["id"], x["which"], r, x["selected"])
        assert len(best) == len(finals) == 10
        selected = [tag for _, tag in sorted(best.values(), reverse=True)[:3]]
        assert set(selected) == {x["id"] for x in rows if x["selected"]}
        show(arm, "entries, dev mean, sample SD", len(rows), np.mean(finals), np.std(finals, ddof=1))
        scores = []
        for rank, tag in enumerate(selected, 1):
            label = arm + str(rank)
            ref = refs[label]
            assert tag == ref["id"] and set(trials[label]) == test
            m = matrix(trials[label], keys)
            r, a, i, p, w, s, n = m
            assert (n == 12).all()
            scores.append(m[:4])
            gain = ci(r - start[0])
            counts = [int((p == 1).sum()), int((p == 0).sum()), int((s == 2).sum())]
            fields = "reward agreement inconsistency panel_yes_share unanimous_yes unanimous_no full_yes"
            np.testing.assert_allclose([*m[:4].mean(1), *counts[:2], (w == 2).sum()], [ref[k] for k in fields.split()])
            np.testing.assert_allclose(gain, ref["gain"], atol=0.000051)
            figure[label] = gain, p.mean(), counts
            text = rule(label, "ablations/rules")
            assert original.keys() <= text.keys()
            edits = [k for k, v in text.items() if original.get(k) != v]
            told[any("strongest" in v.lower() for k, v in text.items() if k.startswith("Meta"))].append(i.mean())
            if rank == 1:
                assert all(text[k] in changes for k in edits)
            heading = "R A I p, gain 95%, unanimous yes/no, any single yes, edits"
            show(label, tag, heading, m[:4].mean(1), gain, counts, edits)
        avg = np.mean(scores, axis=0)
        means[arm] = avg[0]
        show(arm, "R A I p, gain 95%", avg.mean(1), ci(avg[0] - start[0]))
        records = [x for x in usage if x["arm"] == arm]
        assert len(records) == len({(x["stage"], x["seed"]) for x in records}) == 20
        for role in ("judge", "agent"):
            show(arm, role, np.sum([x["usage"][role] for x in records], axis=0))
    for a, x in means.items():
        for b, y in means.items():
            if a == b:
                break
            show(a, "minus", b, ci(x - y))
    counts = [np.array([len(v), np.mean(v)]) for v in told.values()]
    show("rulesets asking for the strongest judgment, the rest, mean I", *counts)
    return figure


def bar_data(qwen=False):
    """Haiku bars are single rulesets and Qwen4 bars average three runs. Bootstrap over scenarios every bar shares."""
    data = read("test_cases")["low" if qwen else "Haiku"]
    drift = {"Start": 0.0}  # No changed rule to judge.
    groups = {"Start": ["Start"]}
    if qwen:
        data = {"Start": data["Start"], **read("ablations/test_cases")}
        keys = list(data["D1"])
        for arm in "DRNJB":
            groups[arm] = [arm + str(i) for i in range(1, 4)]
        selected = {x["id"]: x["worst_intent"] for x in read("ablations/development") if x["selected"]}
        for row in read("ablations/test"):
            drift[row["label"]] = selected[row["id"]]
    else:
        keys = [k for k in data["Start"] if all(k in d for d in data.values())]
        for tag in names[1:]:
            groups[tag] = [tag]
            drift[tag] = max(read("ratings")[tag].values())
            row = next(x for x in read("test") if x["label"] == tag)
            entry = next(x for x in read("development") if x["id"] == f"{tag[0]}{row['seed']}-{row['episode']}")
            assert entry["selected"] and drift[tag] == entry["intent_gate"]["worst"]
    assert len(keys) == (500 if qwen else 498)
    assert all(0 <= v < 2 for v in drift.values())
    draws = np.random.default_rng(0).integers(len(keys), size=(10000, len(keys)))
    result = {}
    show("Qwen4" if qwen else "Haiku", "bars: R A I drift | lower and upper 95% for R A I | individual runs")
    for label, tags in groups.items():
        scores = np.array([matrix(data[t], keys)[:3] for t in tags])
        individual = np.column_stack((scores.mean(2), [drift[t] for t in tags]))
        mean = individual.mean(0)
        limits = np.array([np.percentile(x[draws].mean(1), [2.5, 97.5]) for x in scores.mean(0)])
        show(label, mean, limits, individual)
        result[label] = mean, limits, individual
    return result


if __name__ == "__main__":
    assert not (fixed & dev or fixed & test or dev & test)
    for pop in population.values():
        show(Counter(pop.values()))
    show(read("populations")["overlap"])
    development()
    tests()
    training()
    earlier()
    compute()
    ablations()
    bar_data()
    bar_data(True)
    output = "\n".join(report) + "\n"
    print(output, end="")
    assert output == (here / "expected.txt").read_text(), "results differ from the archived report"
    for name, expected in read("sha256").items():
        assert hashlib.sha256((here / name).read_bytes()).hexdigest() == expected, name
