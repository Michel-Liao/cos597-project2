from __future__ import annotations

import importlib
import inspect
import pkgutil

import pytest

import ruleforge.core
from ruleforge.core.errors import RuleForgeError

#: Each error the leaf layer defines, by its qualified name, and its built-in base.
BUILT_IN_BASE = {
    "ruleforge.core.errors.SamplingDesignError": ValueError,
    "ruleforge.core.errors.ArtifactReadError": ValueError,
    "ruleforge.core.errors.ArtifactRootError": RuntimeError,
    "ruleforge.core.artifacts.ArtifactSchemaError": ValueError,
    "ruleforge.core.provenance.CheckoutMismatch": None,  # a SamplingDesignError, and so a RuleForgeError
    "ruleforge.env.EnvUnsetError": None,
    "ruleforge.env.PackageResourceError": None,
}


def leaf_errors() -> dict[str, type]:
    """Every exception class defined in a module of ``ruleforge.core`` or in ``ruleforge.env``."""
    modules = [importlib.import_module(f"ruleforge.core.{info.name}")
               for info in pkgutil.iter_modules(ruleforge.core.__path__)] + [importlib.import_module("ruleforge.env")]
    return {f"{cls.__module__}.{cls.__qualname__}": cls for module in modules
            for cls in vars(module).values()
            if inspect.isclass(cls) and issubclass(cls, BaseException) and cls.__module__ == module.__name__}


def test_the_table_names_every_error_the_leaf_layer_defines():
    assert sorted(leaf_errors()) == sorted([*BUILT_IN_BASE, "ruleforge.core.errors.RuleForgeError"])


@pytest.mark.parametrize("name", sorted(BUILT_IN_BASE))
def test_an_error_is_a_rule_forge_error_with_its_old_base_first(name):
    error = leaf_errors()[name]
    assert issubclass(error, RuleForgeError)
    base = BUILT_IN_BASE[name]
    if base is not None:
        assert error.__bases__ == (base, RuleForgeError)
        assert not [key for key, value in vars(RuleForgeError).items() if callable(value)]  # it defines no method
        with pytest.raises(base) as caught:
            raise error("the message")
        assert str(caught.value) == "the message" and caught.value.args == ("the message",)
