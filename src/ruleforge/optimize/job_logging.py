import logging
import logging.config
import sys
from pathlib import Path

from omegaconf import OmegaConf, DictConfig
from omegaconf.errors import OmegaConfBaseException

logger = logging.getLogger(__name__)

def log_with_header(content: str) -> None:
    logger.info("=" * 60)
    logger.info(content)
    logger.info("=" * 60)

def ensure_job_logging(out_dir: Path, cfg: DictConfig):
    """Re-attach the console and file handlers when a library has reset the root logger."""
    root = logging.getLogger()

    has_stream = any(isinstance(h, logging.StreamHandler) for h in root.handlers)
    has_file = any(isinstance(h, logging.FileHandler) for h in root.handlers)
    if has_stream and has_file:
        return

    job_logging_cfg = None
    try:
        if cfg is not None:
            hydra_subcfg = getattr(cfg, "hydra", None)
            if hydra_subcfg is not None and "job_logging" in hydra_subcfg:
                job_logging_cfg = hydra_subcfg["job_logging"]
    except Exception:
        job_logging_cfg = None

    if job_logging_cfg is not None:
        try:
            cfg_dict = OmegaConf.to_container(job_logging_cfg, resolve=True)
            logging.config.dictConfig(cfg_dict)  # type: ignore[arg-type]
            logging.captureWarnings(True)
            return
        except (OmegaConfBaseException, ValueError, TypeError, AttributeError, ImportError):
            # A config that cannot be resolved or applied: fall through to manual setup
            pass

    while root.handlers:
        try:
            h = root.handlers.pop()
            try:
                h.close()
            except Exception:
                pass
        except Exception:
            break

    root.setLevel(logging.DEBUG)

    formatter = logging.Formatter(
        fmt="[%(asctime)s][%(name)s][%(levelname)s] %(message)s"
    )

    file_path = Path(out_dir) / "trainer.log"
    fh = logging.FileHandler(filename=file_path, mode="a", encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(formatter)
    root.addHandler(fh)

    ch = logging.StreamHandler(stream=sys.stderr)
    ch.setLevel(logging.INFO)
    ch.setFormatter(formatter)
    root.addHandler(ch)

    logging.captureWarnings(True)
