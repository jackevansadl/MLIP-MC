"""Tests for explicit foundation-model backend selection and loading."""

from __future__ import annotations

import sys
from types import ModuleType

import pytest

from mlip_mc.main import (
    _infer_backend_from_model_path,
    _load_model,
    _resolve_orb_variant,
)


def test_infer_nequip_backend_from_compiled_model():
    assert _infer_backend_from_model_path("model.nequip.pt2") == "nequip"
    assert _infer_backend_from_model_path("model.nequip.pth") == "nequip"


def test_infer_sevennet_backend_from_pinned_filename():
    assert _infer_backend_from_model_path("SevenNet-0_11Jul2024.pth") == "sevennet"


def test_ambiguous_pth_is_not_guessed():
    assert _infer_backend_from_model_path("model.pth") is None


def test_nequip_package_requires_compilation():
    with pytest.raises(ValueError, match="must be compiled"):
        _load_model("NequIP-OAM-L-0.1.nequip.zip", "cpu", backend="nequip")


def test_load_nequip_compiled_calculator(monkeypatch):
    class FakeCalculator:
        @classmethod
        def from_compiled_model(cls, **kwargs):
            return kwargs

    nequip = ModuleType("nequip")
    integrations = ModuleType("nequip.integrations")
    ase_module = ModuleType("nequip.integrations.ase")
    ase_module.NequIPCalculator = FakeCalculator
    monkeypatch.setitem(sys.modules, "nequip", nequip)
    monkeypatch.setitem(sys.modules, "nequip.integrations", integrations)
    monkeypatch.setitem(sys.modules, "nequip.integrations.ase", ase_module)

    calculator = _load_model("model.nequip.pt2", "cpu", backend="nequip")
    assert calculator == {
        "compile_path": "model.nequip.pt2",
        "device": "cpu",
        "chemical_species_to_atom_type_map": True,
    }


def test_load_sevennet_calculator(monkeypatch):
    class FakeCalculator:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    sevenn = ModuleType("sevenn")
    calculator_module = ModuleType("sevenn.calculator")
    calculator_module.SevenNetCalculator = FakeCalculator
    monkeypatch.setitem(sys.modules, "sevenn", sevenn)
    monkeypatch.setitem(sys.modules, "sevenn.calculator", calculator_module)

    calculator = _load_model("SevenNet-0_11Jul2024.pth", "cpu", backend="sevennet")
    assert calculator.kwargs == {
        "model": "SevenNet-0_11Jul2024.pth",
        "device": "cpu",
    }


def test_infer_orb_backend_from_checkpoint_name():
    assert _infer_backend_from_model_path(
        "orb-v3-conservative-omol-20250820.ckpt") == "orb-models"
    assert _infer_backend_from_model_path(
        "orb-v3-conservative-inf-omat-20250404.ckpt") == "orb-models"


def test_orb_variant_resolution():
    assert _resolve_orb_variant(None, "orb-v3-conservative-omol-20250820.ckpt") == "omol"
    assert _resolve_orb_variant(None, "orb-v3-conservative-inf-omat-20250404.ckpt") == "omat"
    # Earlier versions always loaded OMat, so an unrecognised name keeps it.
    assert _resolve_orb_variant(None, "weights.ckpt") == "omat"
    assert _resolve_orb_variant(None, None) == "omat"
    # An explicit choice wins over the filename.
    assert _resolve_orb_variant("omat", "orb-v3-conservative-omol-20250820.ckpt") == "omat"
    with pytest.raises(ValueError, match="Unknown ORB variant"):
        _resolve_orb_variant("omat24", None)


def _fake_orb_models(monkeypatch):
    """Install stand-ins for orb_models that record which loader was used."""
    calls = []

    def make_loader(name):
        def loader(**kwargs):
            calls.append((name, kwargs))
            return name
        return loader

    class FakeORBCalculator:
        def __init__(self, model, device):
            self.model = model
            self.seen_info = None

        def calculate(self, atoms=None, properties=None, system_changes=None):
            self.seen_info = dict(atoms.info)

    pretrained = ModuleType("orb_models.forcefield.pretrained")
    pretrained.orb_v3_conservative_inf_omat = make_loader("omat")
    pretrained.orb_v3_conservative_omol = make_loader("omol")
    calculator = ModuleType("orb_models.forcefield.calculator")
    calculator.ORBCalculator = FakeORBCalculator
    forcefield = ModuleType("orb_models.forcefield")
    forcefield.pretrained = pretrained
    monkeypatch.setitem(sys.modules, "orb_models", ModuleType("orb_models"))
    monkeypatch.setitem(sys.modules, "orb_models.forcefield", forcefield)
    monkeypatch.setitem(sys.modules, "orb_models.forcefield.pretrained", pretrained)
    monkeypatch.setitem(sys.modules, "orb_models.forcefield.calculator", calculator)
    return calls


def test_orb_omol_loads_omol_model_at_neutral_singlet(monkeypatch, tmp_path):
    from ase.build import molecule

    calls = _fake_orb_models(monkeypatch)
    checkpoint = tmp_path / "orb-v3-conservative-omol-20250820.ckpt"
    checkpoint.write_bytes(b"")

    calc = _load_model(str(checkpoint), "cpu", backend="orb-models")
    assert calls == [("omol", {"device": "cpu", "precision": "float32-high",
                               "weights_path": str(checkpoint)})]

    atoms = molecule("CO2")
    calc.calculate(atoms)
    assert calc.seen_info["charge"] == 0 and calc.seen_info["spin"] == 1

    # Values a structure already carries are kept.
    charged = molecule("CO2")
    charged.info.update(charge=1, spin=2)
    calc.calculate(charged)
    assert calc.seen_info["charge"] == 1 and calc.seen_info["spin"] == 2


def test_orb_omat_does_not_set_charge_or_spin(monkeypatch):
    from ase.build import molecule

    calls = _fake_orb_models(monkeypatch)
    calc = _load_model(None, "cpu", backend="orb-models")
    assert calls == [("omat", {"device": "cpu", "precision": "float32-high"})]

    # Models not conditioned on charge and spin must not receive them.
    atoms = molecule("CO2")
    calc.calculate(atoms)
    assert "charge" not in calc.seen_info and "spin" not in calc.seen_info
