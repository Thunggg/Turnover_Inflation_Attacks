import importlib
import pkgutil

import tia

LIGHT = ["tia.threat_model", "tia.processes", "tia.envs", "tia.methods", "tia.attacks", "tia.baselines",
         "tia.metrics", "tia.theory", "tia.theory.checks", "tia.experiments.runner", "tia.experiments.factory",
         "tia.experiments.export_paper_data", "tia.experiments.plot_previews", "tia.experiments.demo",
         "tia.experiments.verify_theory", "tia.experiments.aggregate", "tia.cli", "tia.utils.provenance"]


def test_version_and_title():
    assert tia.__version__
    assert tia.PAPER_TITLE.startswith("Draining the Fee Budget")


def test_light_modules_import_without_torch():
    for name in LIGHT:
        importlib.import_module(name)


def test_every_module_imports():
    """Every module of the package imports (torch-backed modules import torch lazily)."""
    for mod in pkgutil.walk_packages(tia.__path__, "tia."):
        importlib.import_module(mod.name)
