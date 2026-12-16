from __future__ import annotations

import sys
from typing import Callable, Optional, Sequence

from ruleforge.launch.programs import check_top


def main(build: Callable[[Optional[Sequence[str]]], int], argv: Optional[Sequence[str]] = None) -> int:
    """Run `build` on `argv` from the checkout's top only."""
    check_top()
    return build(argv)


if __name__ == "__main__":
    from ruleforge.experiments.training import build_grpo_data

    sys.exit(main(build_grpo_data.main))
