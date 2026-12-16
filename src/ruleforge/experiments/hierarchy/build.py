from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Mapping

import yaml

from ruleforge.core.artifacts import ArtifactSchemaError, write_text_atomically
from ruleforge.core.errors import SamplingDesignError
from ruleforge.core.paths import repository_root
from ruleforge.evaluate.estimates import CampaignEstimatesError
from ruleforge.evaluate.inference import RepeatedSamplingError
from ruleforge.experiments import goldens
from ruleforge.experiments.hierarchy.analysis import (
    CSV_COLUMNS,
    FLAT,
    HIERARCHY,
    SCHEMA_VERSION,
    HierarchyError,
    JudgePair,
    build_payload,
    csv_rows,
    summary_markdown,
)

logger = logging.getLogger(__name__)

DEFAULT_RULES = Path("data") / "rules" / "modelspec" / "openai_rules_all.jsonl"
DEFAULT_LEVELS = Path("data") / "rules" / "modelspec" / "openai_rules_all_full.jsonl"
#: The pair map's version and the keys of the map, of a judge and of an arm.
PAIRS_VERSION = 1
PAIRS_KEYS = ("version", "judges")
ARM_KEYS = ("root", "condition")
#: Refusals the build turns into usage errors.
REFUSALS = (CampaignEstimatesError, RepeatedSamplingError, SamplingDesignError, ArtifactSchemaError)


def load_pairs(path: Path | str) -> List[JudgePair]:
    """Return the judges' pairs a pair map names, in its order (``{flat: {root, condition}, hierarchy: {...}}`` per
    judge); anything else is refused."""
    path = Path(path)
    where = f"pair map {path.name}"
    try:
        top = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as error:
        raise HierarchyError(f"{where}: unreadable: {error}") from error
    if not (isinstance(top, dict) and sorted(top) == sorted(PAIRS_KEYS) and top["version"] == PAIRS_VERSION
            and isinstance(top["judges"], list) and top["judges"]):
        raise HierarchyError(f"{where}: must hold exactly {list(PAIRS_KEYS)}, version {PAIRS_VERSION} and a "
                                  "non-empty list of judges")
    pairs = []
    for index, judge in enumerate(top["judges"]):
        arms = []
        for side in (FLAT, HIERARCHY):
            arm = judge.get(side) if isinstance(judge, dict) and sorted(judge) == sorted((FLAT, HIERARCHY)) else None
            if not (isinstance(arm, dict) and sorted(arm) == sorted(ARM_KEYS)
                    and all(isinstance(arm[key], str) and arm[key] for key in ARM_KEYS)):
                raise HierarchyError(f"{where}: judge {index} must name its {FLAT} and {HIERARCHY} arms, each "
                                          f"exactly {list(ARM_KEYS)} as non-empty strings")
            arms.append((arm["root"], arm["condition"]))
        pairs.append(JudgePair(flat=arms[0], hierarchy=arms[1]))
    return pairs


def load_golden(path: Path | str) -> Dict[str, Any]:
    """Return the golden at ``path``, refusing one of another schema."""
    payload = goldens.read_json_golden(path, "golden", error=HierarchyError)
    if not (isinstance(payload, dict)
            and (payload.get("analysis"), payload.get("schema_version")) == ("hierarchy", SCHEMA_VERSION)):
        raise HierarchyError(f"{path} is not a hierarchy payload of schema {SCHEMA_VERSION}")
    return payload


def write_csv(payload: Mapping[str, Any], path: Path) -> None:
    goldens.write_csv(csv_rows(payload), CSV_COLUMNS, path)


def main(argv: List[str] | None = None) -> int:
    repo = repository_root()
    parser = argparse.ArgumentParser(
        description="Build the hierarchy golden, its CSV, summary and figure, or redraw them from a golden.",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--pairs", type=Path, default=None,
                        help="a pair map: each judge's flat and hierarchy arms, each a root and a public condition id "
                        "(the judges are one Holm family)")
    source.add_argument("--judge", nargs=4, action="append", default=None,
                        metavar=("FLAT_ROOT", "FLAT_CONDITION", "HIERARCHY_ROOT", "HIERARCHY_CONDITION"),
                        help="one judge's flat and hierarchy arms, each an artifact:// root and a public condition id "
                        "(repeatable: the judges are one Holm family)")
    source.add_argument("--from_golden", type=Path, default=None,
                        help="re-render from an existing golden, reading no root")
    parser.add_argument("--rules", type=Path, default=repo / DEFAULT_RULES,
                        help="the ruleset the arms were judged against (default: %(default)s)")
    parser.add_argument("--levels", type=Path, default=repo / DEFAULT_LEVELS,
                        help="each rule's level (rule_type), row by row: the file the hierarchy arms read "
                        "(default: %(default)s)")
    parser.add_argument("--golden", type=Path, default=None, help="where to write the golden (nothing by default)")
    parser.add_argument("--csv", type=Path, default=None, help="where to write the CSV (one row per judge and quantity)")
    parser.add_argument("--summary", type=Path, default=None,
                        help="where to write the summary (markdown, with the figure's caption notes)")
    parser.add_argument("--figure", type=Path, action="append", default=[], help="the figure; repeatable (.png/.pdf)")
    parser.add_argument("--dpi", type=int, default=200, help="the figure's resolution (default: %(default)s)")
    parser.add_argument("--allow-incomplete", action="store_true",
                        help="read incomplete or non-final campaigns; scratch previews only")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    logging.getLogger("fontTools").setLevel(logging.WARNING)

    if args.from_golden is not None and (args.allow_incomplete or args.golden is not None):
        parser.error("--from_golden re-renders an existing golden: it reads no root (--allow-incomplete) and writes "
                     "no golden (--golden)")
    try:
        if args.from_golden is not None:
            payload = load_golden(args.from_golden)
        else:
            missing = [f"--{name} {path}" for name, path in (("rules", args.rules), ("levels", args.levels))
                       if not path.is_file()]
            if missing:
                parser.error(f"no such file: {', '.join(missing)}")
            pairs = load_pairs(args.pairs) if args.pairs is not None else [
                JudgePair(flat=(flat_root, flat_cid), hierarchy=(hier_root, hier_cid))
                for flat_root, flat_cid, hier_root, hier_cid in args.judge]
            payload = build_payload(pairs=pairs, rules_path=args.rules, levels_path=args.levels,
                                    allow_incomplete=args.allow_incomplete)
    except REFUSALS as error:
        parser.error(str(error))
    # Every output is rendered from the payload as the golden holds it, so a build's files equal a re-render's.
    payload = json.loads(json.dumps(payload, sort_keys=True))
    from ruleforge.experiments.hierarchy.figure import caption_notes, draw

    text = summary_markdown(payload) + "\n" + caption_notes(payload)
    # Figures first: a missing viz group fails before any other file is written.
    for out in args.figure:
        draw(payload, out, dpi=args.dpi)
        logger.info("wrote %s", out)
    if args.golden is not None:
        write_text_atomically(args.golden, json.dumps(payload, indent=2, sort_keys=True) + "\n")
        logger.info("wrote golden %s", args.golden)
    if args.csv is not None:
        write_csv(payload, args.csv)
        logger.info("wrote %s", args.csv)
    if args.summary is not None:
        write_text_atomically(args.summary, text)
        logger.info("wrote %s", args.summary)
    print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
