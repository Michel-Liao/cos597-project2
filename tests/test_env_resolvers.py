from __future__ import annotations

import pytest
from omegaconf import OmegaConf
from omegaconf.errors import InterpolationResolutionError

from ruleforge import env


@pytest.fixture(autouse=True)
def _unset(monkeypatch):
    monkeypatch.delenv("RULEFORGE_THING", raising=False)
    env.register_resolvers()


def test_rf_env_reads_its_variable_then_its_default(monkeypatch):
    config = OmegaConf.create({"plain": "${rf.env:THING}", "default": "${rf.env:THING,null}",
                               "path": "${rf.env:THING}/x"})
    with pytest.raises(InterpolationResolutionError, match="RULEFORGE_THING is unset"):
        config.plain
    assert config.default is None
    monkeypatch.setenv("RULEFORGE_THING", "/new")
    assert config.path == "/new/x" and config.plain == "/new" and config.default == "/new"


def test_rf_pkg_finds_a_packaged_config_and_the_checkout_s_data():
    config = OmegaConf.create({"conf": "${rf.pkg:configs/evaluate.yaml}",
                               "rules": "${rf.pkg:data/rules/modelspec/openai_rules_all.jsonl}"})
    assert config.conf == str(env.PACKAGE_DIR / "configs" / "evaluate.yaml")
    assert config.rules.endswith("data/rules/modelspec/openai_rules_all.jsonl")


@pytest.mark.parametrize("relative", ["", "/etc/passwd", "../outside", "configs/../../x"])
def test_rf_pkg_refuses_a_path_out_of_the_package(relative):
    with pytest.raises(env.PackageResourceError, match="not a path below the package"):
        env.package_path(relative)


def test_rf_pkg_refuses_what_neither_the_package_nor_its_checkout_holds(monkeypatch):
    with pytest.raises(env.PackageResourceError, match="no packaged nothing/here"):
        env.package_path("nothing/here")
    from ruleforge.core import paths
    from ruleforge.core.errors import ArtifactRootError

    def installed():
        raise ArtifactRootError("no checkout")

    monkeypatch.setattr(paths, "repository_root", installed)
    with pytest.raises(env.PackageResourceError, match=r"looked in .*nothing/here\)$"):
        env.package_path("nothing/here")


def test_registering_twice_changes_nothing():
    env.register_resolvers()
    env.register_resolvers()
    assert OmegaConf.has_resolver(env.ENV_RESOLVER) and OmegaConf.has_resolver(env.PACKAGE_RESOLVER)
