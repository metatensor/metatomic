from typing import Optional

import metatensor as mts
import numpy as np
import pytest
import torch
from metatensor.torch import Labels, TensorBlock, TensorMap

import metatomic
import metatomic.torch as mta
from metatomic import execute_model
from metatomic.torch import TorchScriptModel


PAIRS_OPTIONS = metatomic.PairListOptions(cutoff=5.0, full_list=False, strict=True)


class HarmonicPairs(torch.nn.Module):
    """E = 1/2 * k * sum_ij |r_ij|^2, over all pairs in the list"""

    def __init__(self):
        super().__init__()
        self.k = torch.nn.Parameter(torch.tensor(2.0))
        self.options = mta.PairListOptions(cutoff=5.0, full_list=False, strict=True)

    def requested_pair_lists(
        self, requested_outputs: list[mta.Quantity]
    ) -> list[mta.PairListOptions]:
        return [self.options]

    def requested_inputs(
        self, requested_outputs: list[mta.Quantity]
    ) -> list[mta.Quantity]:
        return [mta.Quantity(name="test::input", unit="eV", sample_kind="atom")]

    def forward(self, system: mta.System) -> torch.Tensor:
        vectors = system.pairs(self.options).values.reshape(-1, 3)
        return 0.5 * self.k * (vectors**2).sum()


class OtherInput(torch.nn.Module):
    """Requests the same input as `HarmonicPairs`, with a different unit"""

    def requested_inputs(
        self, requested_outputs: list[mta.Quantity]
    ) -> list[mta.Quantity]:
        return [mta.Quantity(name="test::input", unit="kcal/mol", sample_kind="atom")]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


class PairModel(TorchScriptModel):
    def __init__(self):
        super().__init__()
        self.pairs = HarmonicPairs()

    def capabilities(self) -> mta.ModelCapabilities:
        return mta.ModelCapabilities(
            atomic_types=[1, 6, 8],
            interaction_range=5.0,
            length_unit="angstrom",
            supported_devices=["cpu"],
            dtype="float32",
            outputs=[mta.Quantity(name="energy", unit="eV", sample_kind="system")],
        )

    def metadata(self) -> mta.ModelMetadata:
        return mta.ModelMetadata(name="pair model")

    def requested_pair_lists(
        self, requested_outputs: list[mta.Quantity]
    ) -> list[mta.PairListOptions]:
        # same as the one requested by `HarmonicPairs`
        return [mta.PairListOptions(cutoff=5.0, full_list=False, strict=True)]

    def forward(
        self,
        systems: list[mta.System],
        selected_atoms: Optional[Labels],
        outputs: list[mta.Quantity],
    ) -> list[TensorMap]:
        results: list[TensorMap] = []
        for request in outputs:
            assert request.name == "energy"
            # gradients are computed with autograd
            assert len(request.gradients) == 0

            energies = [self.pairs(system) for system in systems]
            # `Labels.range` can not be used in models saved with TorchScript
            block = TensorBlock(
                values=torch.stack(energies).reshape(-1, 1),
                samples=Labels("system", torch.arange(len(systems)).reshape(-1, 1)),
                components=[],
                properties=Labels("energy", torch.tensor([[0]])),
            )
            results.append(TensorMap(Labels("_", torch.tensor([[0]])), [block]))

        return results


@pytest.fixture
def system():
    positions = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 2.0, 0.0]])
    system = metatomic.System(
        np.array([1, 6, 8], dtype=np.int32),
        positions.astype(np.float32),
        np.zeros((3, 3), dtype=np.float32),
        np.array([False, False, False]),
        length_unit="angstrom",
    )

    pairs = np.array([[0, 1, 0, 0, 0], [0, 2, 0, 0, 0]], dtype=np.int32)
    vectors = positions[pairs[:, 1]] - positions[pairs[:, 0]]
    block = mts.TensorBlock(
        values=vectors.reshape(-1, 3, 1).astype(np.float32),
        samples=mts.Labels(
            [
                "first_atom",
                "second_atom",
                "cell_shift_a",
                "cell_shift_b",
                "cell_shift_c",
            ],
            pairs,
        ),
        components=[mts.Labels.range("xyz", 3)],
        properties=mts.Labels.range("distance", 1),
    )
    system.add_pairs(PAIRS_OPTIONS, block)

    custom = mts.TensorBlock(
        values=np.zeros((3, 1), dtype=np.float32),
        samples=mts.Labels(["system", "atom"], np.array([[0, 0], [0, 1], [0, 2]])),
        components=[],
        properties=mts.Labels.range("_", 1),
    )
    system.add_custom_data(
        "test::input", mts.TensorMap(mts.Labels.range("_", 1), [custom])
    )

    return system


def check_model_methods(model):
    """Check the methods of a PairModel, either in Python or in TorchScript"""
    # the capabilities only contain what the model itself declares
    capabilities = model.capabilities()
    assert capabilities.length_unit == "angstrom"
    assert capabilities.outputs[0].gradients == []

    assert model.metadata().name == "pair model"

    # requests contain the ones from the model and all sub-modules, merged together
    requested = model.requested_pair_lists(capabilities.outputs)
    assert len(requested) == 1
    assert requested[0].cutoff == 5.0
    assert requested[0].requested_by == ["PairModel", "PairModel.pairs"]

    inputs = model.requested_inputs(capabilities.outputs)
    assert len(inputs) == 1
    assert inputs[0].name == "test::input"


def test_model_methods():
    check_model_methods(PairModel())


def test_execute_model_view():
    """Check the model as seen by execute_model, through the mta_model_t callbacks"""
    model = PairModel()
    # non-owning view of `model`, which must stay alive
    view = metatomic.ExternalModel(model._as_mta_model_t())

    # gradients that can be computed with autograd are added
    capabilities = view.capabilities()
    assert isinstance(capabilities, metatomic.ModelCapabilities)
    assert capabilities.outputs[0].gradients == ["positions", "strain"]

    assert view.metadata() == metatomic.ModelMetadata(name="pair model")

    # requests from the sub-module are collected
    requested = view.requested_pair_lists(capabilities.outputs)
    assert requested == [PAIRS_OPTIONS]
    assert requested[0].requested_by == ["PairModel", "PairModel.pairs"]

    assert view.requested_inputs(capabilities.outputs) == [
        metatomic.Quantity(name="test::input", unit="eV", sample_kind="atom")
    ]


def test_execute(system):
    model = PairModel()
    request = metatomic.Quantity(
        name="energy", unit="eV", sample_kind="system", gradients=["positions"]
    )
    (energy,) = execute_model(model, [system], [request], check_consistency=True)

    # E = 1/2 * 2 * (1^2 + 2^2)
    block = energy.block()
    np.testing.assert_allclose(block.values, [[5.0]])

    # dE/dr_i = k * sum_j (r_i - r_j)
    gradient = block.gradient("positions")
    expected = 2.0 * np.array([[-1.0, -2.0, 0.0], [1.0, 0.0, 0.0], [0.0, 2.0, 0.0]])
    np.testing.assert_allclose(gradient.values.reshape(3, 3), expected)


def test_save(tmp_path):
    model = PairModel()
    modules = list(model.named_modules())

    path = tmp_path / "model.pt"
    model.save(path)

    # the model is not modified by save()
    assert list(model.named_modules()) == modules

    # the scripted methods behave like the Python ones
    loaded = torch.jit.load(path)
    check_model_methods(loaded)
    assert loaded.state_dict().keys() == model.state_dict().keys()


def test_script_directly():
    check_model_methods(torch.jit.script(PairModel()))


def test_inputs_conflict(tmp_path):
    model = PairModel()
    model.other = OtherInput()
    outputs = model.capabilities().outputs

    message = (
        "the input 'test::input' is requested with different unit by "
        "'PairModel.other' \\(unit='kcal/mol'\\) and 'PairModel.pairs' "
        "\\(unit='eV'\\)"
    )
    with pytest.raises(ValueError, match=message):
        model.requested_inputs(outputs)

    path = tmp_path / "model.pt"
    model.save(path)
    loaded = torch.jit.load(path)
    with pytest.raises(torch.jit.Error, match=message):
        loaded.requested_inputs(outputs)


class OuterModel(TorchScriptModel):
    """Model containing another TorchScriptModel"""

    def __init__(self):
        super().__init__()
        self.inner = PairModel()

    def capabilities(self) -> mta.ModelCapabilities:
        return self.inner.capabilities()

    def metadata(self) -> mta.ModelMetadata:
        return mta.ModelMetadata(name="outer model")

    def forward(
        self,
        systems: list[mta.System],
        selected_atoms: Optional[Labels],
        outputs: list[mta.Quantity],
    ) -> list[TensorMap]:
        return self.inner(systems, selected_atoms, outputs)


def check_nested_requests(model):
    outputs = model.capabilities().outputs

    # requests from the nested TorchScriptModel and its sub-modules are only
    # counted once
    requested = model.requested_pair_lists(outputs)
    assert len(requested) == 1
    assert requested[0].requested_by == ["OuterModel.inner", "OuterModel.inner.pairs"]

    inputs = model.requested_inputs(outputs)
    assert len(inputs) == 1

    # the nested model still gives all the requests at its own level
    requested = model.inner.requested_pair_lists(outputs)
    assert requested[0].requested_by == ["PairModel", "PairModel.pairs"]


def test_nested_models(tmp_path):
    model = OuterModel()
    check_nested_requests(model)

    path = tmp_path / "model.pt"
    model.save(path)
    check_nested_requests(torch.jit.load(path))
