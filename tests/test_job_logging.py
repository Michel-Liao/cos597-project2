from __future__ import annotations

import logging
import logging.config
import subprocess
import sys
import textwrap
from types import SimpleNamespace

import pytest
from omegaconf import OmegaConf

from ruleforge.optimize import job_logging

JOB_LOGGING = {"version": 1, "root": {"level": "${log_level}"}, "disable_existing_loggers": False}
WITH_JOB_LOGGING = {"log_level": "WARNING", "hydra": {"job_logging": JOB_LOGGING}}
APPLIED = {**JOB_LOGGING, "root": {"level": "WARNING"}}


@pytest.fixture
def root(monkeypatch):
    """The root logger with no handlers, its handlers and level put back after the test."""
    logger = logging.getLogger()
    handlers, level = logger.handlers, logger.level
    logger.handlers = []
    applied, captured = [], []
    monkeypatch.setattr(logging.config, "dictConfig", applied.append)
    monkeypatch.setattr(logging, "captureWarnings", captured.append)
    yield SimpleNamespace(logger=logger, applied=applied, captured=captured)
    for handler in list(logger.handlers):
        handler.close()
    logger.handlers = handlers
    logger.setLevel(level)


def test_the_banner_logs_its_text_between_two_rules(caplog):
    with caplog.at_level(logging.INFO, logger=job_logging.__name__):
        job_logging.log_with_header("Episode 3")
    assert [record.getMessage() for record in caplog.records] == ["=" * 60, "Episode 3", "=" * 60]


def test_a_root_logger_with_a_console_and_a_file_handler_is_left_alone(root, tmp_path):
    console, file = logging.StreamHandler(sys.stderr), logging.FileHandler(tmp_path / "job.log")
    root.logger.handlers = [console, file]
    job_logging.ensure_job_logging(tmp_path, None)
    assert root.logger.handlers == [console, file] and root.applied == [] and root.captured == []


def test_the_task_configs_job_logging_is_applied_resolved(root, tmp_path):
    job_logging.ensure_job_logging(tmp_path, OmegaConf.create(WITH_JOB_LOGGING))
    assert root.applied == [APPLIED] and root.captured == [True]
    assert not any(isinstance(handler, logging.FileHandler) for handler in root.logger.handlers)  # none of its own


def _manual_setup(root, tmp_path) -> None:
    """The job's own handlers: everything to ``trainer.log`` under the job's directory, INFO and up to stderr."""
    file, console = root.logger.handlers[-2:]
    assert isinstance(file, logging.FileHandler) and file.baseFilename == str(tmp_path / "trainer.log")
    assert (file.level, console.level, console.stream, root.logger.level) == (
        logging.DEBUG, logging.INFO, sys.stderr, logging.DEBUG)
    assert file.formatter._fmt == console.formatter._fmt == "[%(asctime)s][%(name)s][%(levelname)s] %(message)s"
    assert root.captured == [True]


def test_a_job_logging_config_that_does_not_apply_falls_back_to_the_jobs_own_handlers(root, tmp_path, monkeypatch):
    """The handlers a model stack left are closed and removed first, one that fails to close included."""
    def refuse(config):
        raise ValueError("Unable to configure handler")

    class Unclosable(logging.Handler):
        def close(self):
            raise OSError("already closed")

    monkeypatch.setattr(logging.config, "dictConfig", refuse)
    left = [logging.NullHandler(), Unclosable()]
    root.logger.handlers = list(left)
    job_logging.ensure_job_logging(tmp_path, OmegaConf.create(WITH_JOB_LOGGING))
    assert len(root.logger.handlers) == 2 and not set(left) & set(root.logger.handlers)
    _manual_setup(root, tmp_path)


def test_with_no_job_logging_config_the_job_gets_its_own_handlers(root, tmp_path):
    """The task config (here holding no ``job_logging``) has none; Hydra's own is never read."""
    job_logging.ensure_job_logging(tmp_path, OmegaConf.create({"hydra": {}}))
    assert root.applied == [] and len(root.logger.handlers) == 2
    _manual_setup(root, tmp_path)


def test_a_task_config_that_cannot_be_read_counts_as_none(root, tmp_path):
    class Unreadable:
        def __contains__(self, key):
            raise RuntimeError("not a mapping")

    job_logging.ensure_job_logging(tmp_path, SimpleNamespace(hydra=Unreadable()))
    assert root.applied == []
    _manual_setup(root, tmp_path)


def test_a_handler_list_that_cannot_be_emptied_is_kept_and_the_jobs_handlers_join_it(root, tmp_path):
    class Unpoppable(list):
        def pop(self, *args):
            raise RuntimeError("held by another thread")

    kept = logging.NullHandler()
    root.logger.handlers = Unpoppable([kept])
    job_logging.ensure_job_logging(tmp_path, None)
    assert root.logger.handlers[0] is kept and len(root.logger.handlers) == 3
    _manual_setup(root, tmp_path)


def test_a_job_logging_config_that_cannot_be_resolved_falls_back_to_the_jobs_own_handlers(root, tmp_path):
    unresolvable = {"hydra": {"job_logging": {"version": 1, "root": {"level": "${no_such_key}"}}}}
    job_logging.ensure_job_logging(tmp_path, OmegaConf.create(unresolvable))
    assert root.applied == []
    _manual_setup(root, tmp_path)


def test_an_error_that_is_no_bad_config_is_not_swallowed(root, tmp_path, monkeypatch):
    def fail(config):
        raise RuntimeError("a bug, not a bad config")

    monkeypatch.setattr(logging.config, "dictConfig", fail)
    with pytest.raises(RuntimeError, match="a bug"):
        job_logging.ensure_job_logging(tmp_path, OmegaConf.create(WITH_JOB_LOGGING))


def test_the_task_config_s_logging_applies_in_a_process_without_hydra(tmp_path):
    """With Hydra blocked, the module still imports ``logging.config`` and applies the config."""
    program = textwrap.dedent(f"""
        import importlib.util, logging, sys
        from pathlib import Path
        sys.modules["hydra"] = None
        from omegaconf import OmegaConf
        spec = importlib.util.spec_from_file_location("job_logging", {job_logging.__file__!r})
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        config = OmegaConf.create({{"hydra": {{"job_logging": {{
            "version": 1, "disable_existing_loggers": False,
            "handlers": {{"marked": {{"class": "logging.NullHandler"}}}},
            "root": {{"level": "WARNING", "handlers": ["marked"]}}}}}}}})
        module.ensure_job_logging(Path({str(tmp_path)!r}), config)
        assert [type(handler) for handler in logging.getLogger().handlers] == [logging.NullHandler]
        assert not (Path({str(tmp_path)!r}) / "trainer.log").exists()
    """)
    subprocess.run([sys.executable, "-c", program], check=True, capture_output=True, text=True)
