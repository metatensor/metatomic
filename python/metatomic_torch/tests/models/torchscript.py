import os
import re
import subprocess
import sys
from typing import Dict, List, Optional

import metatensor as mts
import numpy as np
import pytest
import torch
from metatensor.torch import Labels, TensorBlock, TensorMap

import metatomic
import metatomic.torch as mta
from metatomic import MetatomicError, execute_model
from metatomic.torch import TorchScriptModel
from metatomic.torch.utils import torchscript_plugin_path

from .._tests_utils import can_use_mps_backend


PAIRS_OPTIONS = metatomic.PairListOptions(cutoff=5.0, full_list=False, strict=True)

DEVICES = ["cpu"]
if torch.cuda.is_available():
    DEVICES.append("cuda")

if can_use_mps_backend():
    DEVICES.append("mps")

# metatomic name for torch devices, when they differ
METATOMIC_DEVICES = {"mps": "metal"}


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
        # the model must be on the same device as the systems
        assert self.k.device == system.positions.device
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
        self.supported_devices = ["cpu", "cuda", "metal"]

    def capabilities(self) -> mta.ModelCapabilities:
        return mta.ModelCapabilities(
            atomic_types=[1, 6, 8],
            interaction_range=5.0,
            length_unit="angstrom",
            supported_devices=self.supported_devices,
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

            energies = torch.stack([self.pairs(system) for system in systems])
            device = energies.device
            # `Labels.range` can not be used in models saved with TorchScript
            block = TensorBlock(
                values=energies.reshape(-1, 1),
                samples=Labels(
                    "system",
                    torch.arange(len(systems), device=device).reshape(-1, 1),
                ),
                components=[],
                properties=Labels("energy", torch.tensor([[0]], device=device)),
            )
            keys = Labels("_", torch.tensor([[0]], device=device))
            results.append(TensorMap(keys, [block]))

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


@pytest.mark.parametrize("device", DEVICES)
def test_device(system, device):
    # the model is on CPU, and moved to the device of the systems when running
    model = PairModel()

    system.arrays_backend = "torch"
    system = system.to(device=device)

    request = metatomic.Quantity(
        name="energy", unit="eV", sample_kind="system", gradients=["positions"]
    )
    (energy,) = execute_model(model, [system], [request], check_consistency=True)
    assert model.pairs.k.device.type == device

    block = energy.block()
    assert block.values.device.type == device
    np.testing.assert_allclose(block.values.cpu(), [[5.0]])

    gradient = block.gradient("positions")
    assert gradient.values.device.type == device
    expected = 2.0 * np.array([[-1.0, -2.0, 0.0], [1.0, 0.0, 0.0], [0.0, 2.0, 0.0]])
    np.testing.assert_allclose(gradient.values.reshape(3, 3).cpu(), expected)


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


def test_plugin(tmp_path, system):
    metatomic.load_plugin(torchscript_plugin_path)

    # the plugin recognizes the files exported by TorchScriptModel
    path = str(tmp_path / "model.pt")
    PairModel().save(path)
    model = metatomic.load_model(path)

    assert model.metadata() == metatomic.ModelMetadata(name="pair model")

    # gradients that can be computed with autograd are added
    capabilities = model.capabilities()
    assert capabilities.length_unit == "angstrom"
    assert capabilities.outputs[0].gradients == ["positions", "strain"]

    request = metatomic.Quantity(
        name="energy",
        unit="eV",
        sample_kind="system",
        gradients=["positions", "strain"],
    )

    # requests from the sub-module are collected
    requested = model.requested_pair_lists([request])
    assert requested == [PAIRS_OPTIONS]
    assert requested[0].requested_by == ["PairModel", "PairModel.pairs"]

    assert model.requested_inputs([request]) == [
        metatomic.Quantity(name="test::input", unit="eV", sample_kind="atom")
    ]

    # the outputs and gradients are the same as when running the model in Python
    (energy,) = execute_model(model, [system], [request], check_consistency=True)
    (expected,) = execute_model(PairModel(), [system], [request])

    block = energy.block()
    expected_block = expected.block()
    np.testing.assert_allclose(block.values, expected_block.values)
    for parameter in ["positions", "strain"]:
        np.testing.assert_allclose(
            block.gradient(parameter).values,
            expected_block.gradient(parameter).values,
        )
        assert block.gradient(parameter).samples == (
            expected_block.gradient(parameter).samples
        )

    # E = 1/2 * 2 * (1^2 + 2^2)
    np.testing.assert_allclose(block.values, [[5.0]])

    # options not handled by the plugin are given to the model
    message = "unknown options for PairModel: dtype"
    with pytest.raises(MetatomicError, match=message):
        metatomic.load_model(path, {"dtype": "float32"}, plugin_name="torchscript")

    message = "invalid device 'not-a-device'"
    with pytest.raises(MetatomicError, match=message):
        metatomic.load_model(
            path, {"device": "not-a-device"}, plugin_name="torchscript"
        )

    message = "unsupported device 'meta', expected a 'cpu', 'cuda' or 'mps' device"
    with pytest.raises(MetatomicError, match=message):
        metatomic.load_model(path, {"device": "meta"}, plugin_name="torchscript")

    # the model only supports "cpu"
    cpu_only_path = str(tmp_path / "cpu-only-model.pt")
    model = PairModel()
    model.supported_devices = ["cpu"]
    model.save(cpu_only_path)

    message = "the model does not support the 'cuda' device, it supports cpu"
    with pytest.raises(MetatomicError, match=message):
        metatomic.load_model(
            cpu_only_path, {"device": "cuda"}, plugin_name="torchscript"
        )

    if not torch.cuda.is_available():
        message = "the 'cuda' device is not available on this machine"
        with pytest.raises(MetatomicError, match=message):
            metatomic.load_model(path, {"device": "cuda"}, plugin_name="torchscript")

    message = "plugin 'torchscript' could not load the model"
    not_a_model = tmp_path / "not-a-model.pt"
    not_a_model.write_text("this is not a TorchScript archive")
    with pytest.raises(MetatomicError, match=message):
        metatomic.load_model(str(not_a_model), plugin_name="torchscript")

    # files exported by AtomisticModel (with a 0.1 version) are left to the
    # legacy plugin
    extra_files = {"extensions": "[]", "extensions-deps": "[]"}
    legacy = str(tmp_path / "legacy.pt")
    torch.jit.save(
        torch.jit.script(torch.nn.Linear(1, 1)),
        legacy,
        _extra_files={"metatomic-version": "0.1.18", **extra_files},
    )
    with pytest.raises(MetatomicError, match=message):
        metatomic.load_model(legacy, plugin_name="torchscript")

    # other TorchScript modules are rejected
    other = str(tmp_path / "other.pt")
    torch.jit.save(
        torch.jit.script(torch.nn.Linear(1, 1)),
        other,
        _extra_files={"metatomic-version": mta.__version__, **extra_files},
    )
    message = "does not define a 'capabilities' method"
    with pytest.raises(MetatomicError, match=message):
        metatomic.load_model(other, plugin_name="torchscript")


def test_plugin_autoload(tmp_path):
    path = str(tmp_path / "model.pt")
    PairModel().save(path)

    # use separate processes, where no plugin is registered yet
    load = f"import metatomic; print(metatomic.load_model({path!r}).metadata().name)"
    env = {**os.environ, "METATOMIC_PYTHON": sys.executable}
    result = subprocess.run(
        [sys.executable, "-c", load], env=env, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines()[-1] == "pair model"

    # giving a plugin name never loads plugins automatically
    load_with_name = (
        f"import metatomic; metatomic.load_model({path!r}, plugin_name='torchscript')"
    )
    result = subprocess.run(
        [sys.executable, "-c", load_with_name], env=env, capture_output=True, text=True
    )
    assert result.returncode != 0
    assert "no plugin named 'torchscript' is registered" in result.stderr

    # the Python interpreter that should tell us where the plugin is does not exist
    not_python = str(tmp_path / "not-python")
    env["METATOMIC_PYTHON"] = not_python
    result = subprocess.run(
        [sys.executable, "-c", load], env=env, capture_output=True, text=True
    )
    assert result.returncode != 0
    assert "but none could load the model" in result.stderr
    assert (
        "could not automatically load the 'torchscript' plugin: invalid parameter: "
        f"failed to run the Python interpreter at '{not_python}' "
        "(from METATOMIC_PYTHON)"
    ) in result.stderr


def check_outputs(energy, system, device):
    """Check that `energy` is on `device`, and the same as running PairModel on CPU"""
    energy_request = metatomic.Quantity(
        name="energy",
        unit="eV",
        sample_kind="system",
        gradients=["positions", "strain"],
    )

    (expected,) = execute_model(PairModel(), [system], [energy_request])
    expected_block = expected.block()

    # the values can be numpy arrays (always on CPU) or torch tensors
    block = energy.block()
    values = torch.as_tensor(block.values)
    assert values.device.type == device
    np.testing.assert_allclose(values.cpu(), expected_block.values, rtol=1e-6)
    for parameter in ["positions", "strain"]:
        gradient = torch.as_tensor(block.gradient(parameter).values)
        assert gradient.device.type == device
        np.testing.assert_allclose(
            gradient.cpu(), expected_block.gradient(parameter).values, rtol=1e-6
        )


@pytest.mark.parametrize("device", DEVICES)
def test_set_options_device(system, device):
    model = PairModel()
    model.supported_devices = [METATOMIC_DEVICES.get(device, device)]

    # non-owning view of `model`, to get the capabilities seen by execute_model
    view = metatomic.ExternalModel(model._as_mta_model_t())
    if device != "cpu":
        assert "cpu" not in view.capabilities().supported_devices

    options = {"device": device}
    model.set_options(options)
    assert options == {"device": device}
    assert model.pairs.k.device.type == device

    # engines can keep the systems on CPU
    assert "cpu" in view.capabilities().supported_devices
    # the capabilities declared by the model are not modified
    if device != "cpu":
        assert "cpu" not in model.capabilities().supported_devices

    # the systems stay on CPU, the model moves them to `device` and moves the
    # outputs back to CPU, with the gradients computed through the moves
    energy_request = metatomic.Quantity(
        name="energy",
        unit="eV",
        sample_kind="system",
        gradients=["positions", "strain"],
    )
    (energy,) = execute_model(model, [system], [energy_request], check_consistency=True)
    check_outputs(energy, system, "cpu")


class OptionsModel(PairModel):
    """PairModel with an option changing its supported devices"""

    def set_options(self, options: dict[str, str]) -> None:
        for name, value in options.items():
            if name == "supported_devices":
                self.supported_devices = value.split(",")
            else:
                raise ValueError("unknown option for OptionsModel: " + name)


def check_options_model(set_options):
    """
    Check the options of OptionsModel, with ``set_options(options)`` creating a new
    model with these options.
    """
    # the options of the model are applied before checking the device
    model = set_options({"supported_devices": "cpu", "device": "cpu"})
    assert model.capabilities().supported_devices == ["cpu"]

    model = set_options({})
    assert model.capabilities().supported_devices == ["cuda"]

    message = "the model does not support the 'cpu' device, it supports cuda"
    with pytest.raises((ValueError, MetatomicError), match=message):
        set_options({"device": "cpu"})

    message = "unknown option for OptionsModel: foo"
    with pytest.raises((ValueError, MetatomicError), match=message):
        set_options({"foo": "1"})


def test_set_options_override():
    def set_options(options):
        model = OptionsModel()
        model.supported_devices = ["cuda"]
        model.set_options(options)

        return model

    check_options_model(set_options)


def test_plugin_set_options_override(tmp_path):
    metatomic.load_plugin(torchscript_plugin_path)

    path = str(tmp_path / "model.pt")
    model = OptionsModel()
    model.supported_devices = ["cuda"]
    model.save(path)

    def set_options(options):
        return metatomic.load_model(path, options, plugin_name="torchscript")

    check_options_model(set_options)


def test_set_options_errors():
    model = PairModel()
    model.set_options({})

    message = "unknown options for PairModel: dtype"
    with pytest.raises(ValueError, match=message):
        model.set_options({"dtype": "float32"})

    message = "unknown options for PairModel: foo"
    with pytest.raises(ValueError, match=message):
        model.set_options({"device": "cpu", "foo": "1"})
    assert model._requested_device is None

    message = "invalid device 'not-a-device'"
    with pytest.raises(ValueError, match=message):
        model.set_options({"device": "not-a-device"})

    message = "unsupported device 'meta', expected a 'cpu', 'cuda' or 'mps' device"
    with pytest.raises(ValueError, match=message):
        model.set_options({"device": "meta"})

    if not torch.cuda.is_available():
        message = "the 'cuda' device is not available on this machine"
        with pytest.raises(ValueError, match=message):
            model.set_options({"device": "cuda"})
        assert model._requested_device is None

    model = PairModel()
    model.supported_devices = ["cpu"]

    message = "the model does not support the 'cuda' device, it supports cpu"
    with pytest.raises(ValueError, match=message):
        model.set_options({"device": "cuda"})
    assert model._requested_device is None


@pytest.mark.parametrize("device", DEVICES)
def test_plugin_device(tmp_path, system, device):
    metatomic.load_plugin(torchscript_plugin_path)

    model = PairModel()
    model.supported_devices = [METATOMIC_DEVICES.get(device, device)]

    path = tmp_path / "model.pt"
    model.save(path)

    model = metatomic.load_model(path, {"device": device}, plugin_name="torchscript")
    # engines can keep the systems on CPU
    assert "cpu" in model.capabilities().supported_devices

    energy_request = metatomic.Quantity(
        name="energy",
        unit="eV",
        sample_kind="system",
        gradients=["positions", "strain"],
    )

    (energy,) = execute_model(model, [system], [energy_request], check_consistency=True)
    # the outputs have the same device as the systems
    check_outputs(energy, system, "cpu")

    system.arrays_backend = "torch"
    device_system = system.to(device=device)
    (energy,) = execute_model(
        model, [device_system], [energy_request], check_consistency=True
    )
    check_outputs(energy, system, device)


class TypingAnnotationsModel(PairModel):
    def requested_inputs(
        self, requested_outputs: List[mta.Quantity]
    ) -> List[mta.Quantity]:
        return []

    def set_options(self, options: Dict[str, str]) -> None:
        pass

    def forward(
        self,
        systems: List[mta.System],
        selected_atoms: Optional[Labels],
        outputs: List[mta.Quantity],
    ) -> List[TensorMap]:
        return []


class StringAnnotationsModel(PairModel):
    def metadata(self) -> "mta.ModelMetadata":
        return mta.ModelMetadata()

    def forward(
        self,
        systems: "list[mta.System]",
        selected_atoms: "Optional[Labels]",
        outputs: "list[mta.Quantity]",
    ) -> "list[TensorMap]":
        return []


@pytest.mark.parametrize(
    "model_class", [TypingAnnotationsModel, StringAnnotationsModel]
)
def test_annotations(model_class):
    torch.jit.script(model_class())


def test_annotations_errors():
    class BadModel(PairModel):
        def forward(
            self,
            systems: list[mta.System],
            outputs: list[mta.Quantity],
            selected_atoms: Optional[Labels],
        ) -> list[TensorMap]:
            return []

    message = (
        "BadModel.forward\\(\\) takes unexpected arguments: expected \\(systems, "
        "selected_atoms, outputs\\), got \\(systems, outputs, selected_atoms\\)"
    )
    with pytest.raises(TypeError, match=message):
        BadModel()

    # ================================================================================ #
    class BadModel(PairModel):
        def forward(
            self,
            systems: list[mta.System],
            selected_atoms: Labels,
            outputs: list[mta.Quantity],
        ) -> list[TensorMap]:
            return []

    message = (
        "the `selected_atoms` argument of BadModel.forward() must be annotated with "
        "`Optional[Labels]`, not `Labels`"
    )
    with pytest.raises(TypeError, match=re.escape(message)):
        BadModel()

    # ================================================================================ #
    class BadModel(PairModel):
        def forward(
            self,
            systems: list[mta.System],
            selected_atoms: Optional[Labels],
            outputs: list[mta.Quantity],
        ) -> dict[str, TensorMap]:
            return {}

    message = (
        "the return type of BadModel.forward() must be annotated with "
        "`list[TensorMap]`, not `dict[str, TensorMap]`"
    )
    with pytest.raises(TypeError, match=re.escape(message)):
        BadModel()

    # ================================================================================ #
    class BadModel(PairModel):
        def requested_inputs(self, requested_outputs) -> list[mta.Quantity]:
            return []

    message = (
        "the `requested_outputs` argument of BadModel.requested_inputs() must be "
        "annotated with `list[Quantity]`, but it has no annotation"
    )
    with pytest.raises(TypeError, match=re.escape(message)):
        BadModel()

    # ================================================================================ #
    class BadModel(PairModel):
        def set_options(self, options: dict[str, int]) -> None:
            pass

    message = (
        "the `options` argument of BadModel.set_options() must be annotated with "
        "`dict[str, str]`, not `dict[str, int]`"
    )
    with pytest.raises(TypeError, match=re.escape(message)):
        BadModel()

    # ================================================================================ #
    class BadModel(PairModel):
        def forward(
            self,
            systems: list[mta.System],
            selected_atoms: "Labels | None",
            outputs: list[mta.Quantity],
        ) -> list[TensorMap]:
            return []

    message = "could not resolve the type annotations of BadModel.forward\\(\\): "
    with pytest.raises(TypeError, match=message):
        BadModel()
