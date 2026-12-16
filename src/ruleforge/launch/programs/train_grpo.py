from __future__ import annotations

import logging
import os
from pathlib import Path

from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

from ruleforge.grpo.trainer import export_submitit_distributed_env, run_grpo
from ruleforge.launch.programs import run_program
from ruleforge.optimize.job_logging import ensure_job_logging

logger = logging.getLogger(__name__)

CONFIG_NAME = "training/grpo/qwen3_8b"


def run(cfg: DictConfig) -> None:
    """Run one rank of the run (or its preflight)."""
    ensure_job_logging(out_dir=Path(HydraConfig.get().runtime.output_dir), cfg=cfg)
    exported = export_submitit_distributed_env(os.environ)
    if exported is not None:
        logger.info("submitit task -> torch.distributed rank %s of %s", exported["RANK"], exported["WORLD_SIZE"])
    run_grpo(OmegaConf.to_container(cfg, resolve=True))


def main() -> None:
    """Run `run` under Hydra from the checkout's top."""
    run_program(run, CONFIG_NAME)


if __name__ == "__main__":
    main()
