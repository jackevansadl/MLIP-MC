"""Tests for explicit foundation-model backend selection and loading."""

from __future__ import annotations

import sys
from types import ModuleType

import pytest

from mlip_mc.main import _infer_backend_from_model_path, _load_model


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
