import os
import re
import zipfile
from typing import Dict, List, Optional

import pytest
import torch
from metatensor_torch import Labels, TensorBlock, TensorMap

from metatomic_torch import (
    AtomisticModel,
    LegacyModelCapabilities,
    ModelEvaluationOptions,
    ModelMetadata,
    ModelOutput,
    PairListOptions,
    System,
    check_atomistic_model,
    is_atomistic_model,
    load_atomistic_model,
    load_model_extensions,
    read_model_metadata,
)

from .._tests_utils import torchscript_warning
from ._future_annotations import FutureAnnotationsModel


class MinimalModel(torch.nn.Module):
    """The simplest possible metatomic model"""

    def forward(
        self,
        systems: List[System],
        outputs: Dict[str, ModelOutput],
        selected_atoms: Optional[Labels] = None,
    ) -> Dict[str, TensorMap]:
        if "tests::dummy::long_name" in outputs:
            block = TensorBlock(
                values=torch.tensor([[0.0]], dtype=torch.float64),
                samples=Labels("s", torch.tensor([[0]])),
                components=torch.jit.annotate(List[Labels], []),
                properties=Labels("p", torch.tensor([[0]])),
            )
            tensor = TensorMap(Labels("_", torch.tensor([[0]])), [block])
            return {
                "tests::dummy::long_name": tensor,
            }
        else:
            return {}

    def requested_neighbor_lists(self) -> List[PairListOptions]:
        return [
            PairListOptions(cutoff=1.2, full_list=False, strict=True),
            PairListOptions(cutoff=4.3, full_list=True, strict=True),
            PairListOptions(cutoff=1.2, full_list=False, strict=False),
        ]


def _create_quantity(
    systems: List[System],
    request: ModelOutput,
    property_name: str,
    dtype: torch.dtype,
) -> TensorMap:
    samples_list: List[List[int]] = []
    for s, system in enumerate(systems):
        for a in range(len(system)):
            samples_list.append([s, a])

    per_atom_samples = Labels(
        ["system", "atom"],
        (torch.tensor(samples_list) if len(samples_list) > 0 else torch.empty((0, 2))),
    )

    per_system_samples = Labels(["system"], torch.arange(len(systems)).reshape(-1, 1))

    if request.sample_kind == "atom":
        block = TensorBlock(
            values=torch.zeros((1, 1), dtype=dtype),
            samples=per_atom_samples,
            components=[],
            properties=Labels(property_name, torch.tensor([[0]])),
        )
    else:
        block = TensorBlock(
            values=torch.zeros((1, 1), dtype=dtype),
            samples=per_system_samples,
            components=[],
            properties=Labels(property_name, torch.tensor([[0]])),
        )

    return TensorMap(Labels("_", torch.tensor([[0]])), [block])


class CustomOutputModel(torch.nn.Module):
    """A model that produces any output requested by the engine, with dummy data"""

    _outputs: List[str]
    _property_names: Dict[str, str]
    _extra_outputs: List[str]

    def __init__(
        self, outputs, dtype=torch.float64, propertie_names=None, extra_outputs=None
    ):
        super().__init__()
        self._outputs = outputs
        self._extra_outputs = extra_outputs or []
        self._dtype = dtype

        if propertie_names is None:
            propertie_names = {
                output: output.split("::")[0].split("/")[0] for output in self._outputs
            }
            propertie_names.update(
                {
                    extra_output: extra_output.split("::")[0].split("/")[0]
                    for extra_output in self._extra_outputs
                }
            )
        self._property_names = propertie_names

    def forward(
        self,
        systems: List[System],
        outputs: Dict[str, ModelOutput],
        selected_atoms: Optional[Labels] = None,
    ) -> Dict[str, TensorMap]:
        assert selected_atoms is None

        results: Dict[str, TensorMap] = {}
        for name, requested in outputs.items():
            if name not in self._outputs:
                continue

            results[name] = _create_quantity(
                systems,
                requested,
                self._property_names[name],
                self._dtype,
            )

        for name in self._extra_outputs:
            results[name] = _create_quantity(
                systems,
                ModelOutput(sample_kind="system"),
                self._property_names[name],
                self._dtype,
            )

        return results


class CustomInputModel(torch.nn.Module):
    def __init__(self, inputs: List[str]):
        super().__init__()
        self._inputs = inputs

    def requested_inputs(self) -> Dict[str, ModelOutput]:
        return {input: ModelOutput(sample_kind="atom") for input in self._inputs}

    def forward(
        self,
        systems: List[System],
        outputs: Dict[str, ModelOutput],
        selected_atoms: Optional[Labels],
    ) -> Dict[str, TensorMap]:
        assert selected_atoms is None
        assert len(systems) == 1
        system = systems[0]

        results = {}
        for name in outputs.keys():
            input_name = name[7:]  # remove "input::" prefix
            assert input_name in self._inputs
            results[name] = system.custom_data(input_name)

        return results


@pytest.fixture
def model():
    model = MinimalModel()
    model.train(False)

    capabilities = LegacyModelCapabilities(
        length_unit="angstrom",
        atomic_types=[1, 2, 3],
        interaction_range=4.3,
        outputs={
            "tests::dummy::long_name": ModelOutput(sample_kind="system"),
        },
        supported_devices=["cpu"],
        dtype="float64",
    )

    metadata = ModelMetadata()
    return AtomisticModel(model, metadata, capabilities)


@pytest.fixture
def system():
    return System(
        positions=torch.zeros((1, 3), dtype=torch.float64),
        types=torch.tensor([1]),
        cell=torch.eye(3, dtype=torch.float64),
        pbc=torch.tensor([True, True, True]),
        length_unit="angstrom",
    )


def test_save(model, tmp_path, monkeypatch):
    os.chdir(tmp_path)
    model.save("export.pt")

    with zipfile.ZipFile("export.pt") as file:
        assert "export/extra/metatomic-version" in file.namelist()
        assert "export/extra/torch-version" in file.namelist()
        recorded = file.read("export/extra/metatomic-version").decode("utf8")
        assert recorded.startswith("0.1.")

    check_atomistic_model("export.pt")

    # Legacy AtomisticModel exports use `0.1.999` when saving from a
    # dev build or a recent version of metatomic
    monkeypatch.setattr(
        "metatomic_torch._legacy._model.metatomic_version", "0.2.0.dev1"
    )
    model.save("export_02.pt")
    with zipfile.ZipFile("export_02.pt") as file:
        assert (
            file.read("export_02/extra/metatomic-version").decode("utf8") == "0.1.999"
        )
    check_atomistic_model("export_02.pt")

    monkeypatch.setattr("metatomic_torch._legacy._model.metatomic_version", "0.1.19")
    model.save("export_01.pt")
    with zipfile.ZipFile("export_01.pt") as file:
        assert file.read("export_01/extra/metatomic-version").decode("utf8") == "0.1.19"
    check_atomistic_model("export_01.pt")


def test_recreate(model, tmp_path):
    os.chdir(tmp_path)
    model.save("export.pt")
    model_loaded = load_atomistic_model("export.pt")
    model_loaded.save("export_new.pt")

    with zipfile.ZipFile("export_new.pt") as file:
        assert "export_new/extra/metatomic-version" in file.namelist()
        assert "export_new/extra/torch-version" in file.namelist()

    check_atomistic_model("export_new.pt")


def test_torch_script():
    # make sure functions that have side effects are properly included in the
    # TorchScript code

    @torch.jit.script
    def test_function(path: str):
        check_atomistic_model(path)

    assert "ops.metatomic.check_atomistic_model" in test_function.code

    @torch.jit.script
    def test_function(path: str, extensions_directory: Optional[str]):
        load_model_extensions(path, extensions_directory)

    assert "ops.metatomic.load_model_extensions" in test_function.code


def test_training_mode():
    model = MinimalModel()
    model.train(True)
    capabilities = LegacyModelCapabilities(supported_devices=["cpu"], dtype="float64")

    message = "module should not be in training mode"
    with pytest.raises(ValueError, match=message):
        AtomisticModel(model, ModelMetadata(), capabilities)


def test_save_warning_length_unit(model):
    model._capabilities.length_unit = ""
    match = r"No length unit was provided for the model."
    with pytest.warns(UserWarning, match=match):
        model.save("export.pt")


def test_export(model, tmp_path):
    os.chdir(tmp_path)
    match = r"`export\(\)` is deprecated, use `save\(\)` instead"
    with pytest.warns(DeprecationWarning, match=match):
        model.export("export.pt")


class ExampleModule(torch.nn.Module):
    def __init__(self, name):
        super().__init__()
        self._name = name

    def forward(
        self,
        systems: List[System],
        outputs: Dict[str, ModelOutput],
        selected_atoms: Optional[Labels],
    ) -> Dict[str, TensorMap]:
        return {}

    def requested_neighbor_lists(self) -> List[PairListOptions]:
        return [PairListOptions(1.0, False, True, requested_by=[self._name])]


class OtherModule(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(
        self,
        systems: List[System],
        outputs: Dict[str, ModelOutput],
        selected_atoms: Optional[Labels],
    ) -> Dict[str, TensorMap]:
        return {}

    def requested_neighbor_lists(self) -> List[PairListOptions]:
        return [PairListOptions(2.0, True, False, requested_by=["other module"])]


class FullModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.first = ExampleModule("first module")
        self.second = ExampleModule("second module")
        self.other = OtherModule()

    def forward(
        self,
        systems: List[System],
        outputs: Dict[str, ModelOutput],
        selected_atoms: Optional[Labels],
    ) -> Dict[str, TensorMap]:
        result = self.first(systems, outputs, selected_atoms)
        result.update(self.second(systems, outputs, selected_atoms))
        result.update(self.other(systems, outputs, selected_atoms))

        return result


def test_requested_neighbor_lists(tmpdir):
    model = FullModel()
    model.train(False)

    capabilities = LegacyModelCapabilities(
        interaction_range=0.0,
        length_unit="A",
        supported_devices=["cpu"],
        dtype="float64",
    )
    atomistic = AtomisticModel(model, ModelMetadata(), capabilities)
    requests = atomistic.requested_neighbor_lists()

    assert len(requests) == 2

    assert requests[0].cutoff == 1.0
    assert not requests[0].full_list
    assert requests[0].strict
    assert requests[0].requested_by == [
        "first module",
        "FullModel.first",
        "second module",
        "FullModel.second",
    ]

    assert requests[1].cutoff == 2.0
    assert requests[1].full_list
    assert not requests[1].strict
    assert requests[1].requested_by == [
        "other module",
        "FullModel.other",
    ]

    # check these are still around after serialization/reload
    atomistic.save(os.path.join(tmpdir, "model.pt"))
    loaded = torch.jit.load(os.path.join(tmpdir, "model.pt"))
    requests = loaded.requested_neighbor_lists()

    assert len(requests) == 2

    assert requests[0].cutoff == 1.0
    assert not requests[0].full_list
    assert requests[0].strict
    assert requests[0].requested_by == [
        "first module",
        "FullModel.first",
        "second module",
        "FullModel.second",
    ]

    assert requests[1].cutoff == 2.0
    assert requests[1].full_list
    assert not requests[1].strict
    assert requests[1].requested_by == [
        "other module",
        "FullModel.other",
    ]


def test_bad_capabilities():
    model = FullModel()
    model.train(False)

    capabilities = LegacyModelCapabilities(
        supported_devices=["cpu"],
        dtype="float64",
    )
    message = (
        "`capabilities.interaction_range` was not set, "
        "but it is required to run simulations"
    )
    with pytest.raises(ValueError, match=message):
        AtomisticModel(model, ModelMetadata(), capabilities)

    capabilities = LegacyModelCapabilities(
        interaction_range=12,
        dtype="float64",
    )
    message = (
        "`capabilities.supported_devices` was not set, "
        "but it is required to run simulations"
    )
    with pytest.raises(ValueError, match=message):
        AtomisticModel(model, ModelMetadata(), capabilities)

    capabilities = LegacyModelCapabilities(
        interaction_range=float("nan"),
        supported_devices=["cpu"],
        dtype="float64",
    )
    message = (
        "`capabilities.interaction_range` should be a float between 0 and infinity"
    )
    with pytest.raises(ValueError, match=message):
        AtomisticModel(model, ModelMetadata(), capabilities)

    capabilities = LegacyModelCapabilities(
        interaction_range=12.0,
        supported_devices=["cpu"],
    )
    message = "`capabilities.dtype` was not set, but it is required to run simulations"
    with pytest.raises(ValueError, match=message):
        AtomisticModel(model, ModelMetadata(), capabilities)

    message = (
        "invalid model output name 'not-a-standard': this is not a known quantity. "
        "Variant names should look like '<quantity>/<variant>'. "
        "Non-standard names should look like '<domain>::<quantity>[/<variant>]'"
    )
    with pytest.raises(ValueError, match=re.escape(message)):
        LegacyModelCapabilities(outputs={"not-a-standard": ModelOutput()})


def test_annotation_check():
    class BadModel(torch.nn.Module):
        def forward(self, x: int) -> int:
            return x

    message = (
        "`module.forward()` takes unexpected arguments, expected signature is "
        "`forward(self, systems: List[System], outputs: Dict[str, ModelOutput], "
        "selected_atoms: Optional[Labels]) -> Dict[str, TensorMap]`, got "
        "`forward(self, x: int) -> int`"
    )
    model = BadModel().eval()
    with pytest.raises(TypeError, match=re.escape(message)):
        _ = AtomisticModel(model, ModelMetadata(), LegacyModelCapabilities())

    model = torch.jit.script(model)
    with pytest.raises(TypeError, match=re.escape(message)):
        _ = AtomisticModel(model, ModelMetadata(), LegacyModelCapabilities())

    # ================================================================================ #
    class BadModel(torch.nn.Module):
        def forward(self, systems: int, outputs: int, selected_atoms: int) -> int:
            return 0

    message = "`systems` argument must be a list of metatomic `System`, not `int`"
    model = BadModel().eval()
    with pytest.raises(TypeError, match=re.escape(message)):
        _ = AtomisticModel(model, ModelMetadata(), LegacyModelCapabilities())

    model = torch.jit.script(model)
    with pytest.raises(TypeError, match=re.escape(message)):
        _ = AtomisticModel(model, ModelMetadata(), LegacyModelCapabilities())

    # ================================================================================ #
    class BadModel(torch.nn.Module):
        def forward(
            self, systems: List[System], outputs: int, selected_atoms: int
        ) -> int:
            return 0

    message = "`outputs` argument must be `Dict[str, ModelOutput]`, not `int`"
    model = BadModel().eval()
    with pytest.raises(TypeError, match=re.escape(message)):
        _ = AtomisticModel(model, ModelMetadata(), LegacyModelCapabilities())

    model = torch.jit.script(model)
    with pytest.raises(TypeError, match=re.escape(message)):
        _ = AtomisticModel(model, ModelMetadata(), LegacyModelCapabilities())

    # ================================================================================ #
    class BadModel(torch.nn.Module):
        def forward(
            self,
            systems: List[System],
            outputs: Dict[str, ModelOutput],
            selected_atoms: int,
        ) -> int:
            return 0

    message = "`selected_atoms` argument must be `Optional[Labels]`, not `int`"
    model = BadModel().eval()
    with pytest.raises(TypeError, match=re.escape(message)):
        _ = AtomisticModel(model, ModelMetadata(), LegacyModelCapabilities())

    model = torch.jit.script(model)
    with pytest.raises(TypeError, match=re.escape(message)):
        _ = AtomisticModel(model, ModelMetadata(), LegacyModelCapabilities())

    # ================================================================================ #
    class BadModel(torch.nn.Module):
        def forward(
            self,
            systems: List[System],
            outputs: Dict[str, ModelOutput],
            selected_atoms: Optional[Labels],
        ) -> int:
            return 0

    message = "`forward()` must return a `Dict[str, TensorMap]`, not `int`"
    model = BadModel().eval()
    with pytest.raises(TypeError, match=re.escape(message)):
        _ = AtomisticModel(model, ModelMetadata(), LegacyModelCapabilities())

    model = torch.jit.script(model)
    with pytest.raises(TypeError, match=re.escape(message)):
        _ = AtomisticModel(model, ModelMetadata(), LegacyModelCapabilities())


class BuiltinAnnotationsModel(torch.nn.Module):
    def forward(
        self,
        systems: list[System],
        outputs: dict[str, ModelOutput],
        selected_atoms: Optional[Labels],
    ) -> dict[str, TensorMap]:
        return {}


@pytest.mark.parametrize("scripted", [False, True])
@pytest.mark.parametrize(
    "model_class", [BuiltinAnnotationsModel, FutureAnnotationsModel]
)
def test_builtin_annotations(scripted, model_class):
    model = model_class().eval()
    if scripted:
        model = torch.jit.script(model)
    wrapped = AtomisticModel(
        model,
        ModelMetadata(),
        LegacyModelCapabilities(
            interaction_range=0.0, supported_devices=["cpu"], dtype="float64"
        ),
    )
    assert wrapped.module is model


@pytest.mark.parametrize(
    "systems, outputs, result",
    [
        (list[System], Dict[str, ModelOutput], dict[str, TensorMap]),
        (List[System], dict[str, ModelOutput], Dict[str, TensorMap]),
    ],
)
def test_mixed_builtin_and_typing_annotations(systems, outputs, result):
    model = BuiltinAnnotationsModel().eval()

    # Give this test its own function so parametrization cannot mutate a shared one.
    def forward(self, systems, outputs, selected_atoms):
        return {}

    forward.__annotations__ = {
        "systems": systems,
        "outputs": outputs,
        "selected_atoms": Optional[Labels],
        "return": result,
    }
    model.forward = forward.__get__(model)
    AtomisticModel(
        model,
        ModelMetadata(),
        LegacyModelCapabilities(
            interaction_range=0.0, supported_devices=["cpu"], dtype="float64"
        ),
    )


@pytest.mark.parametrize("nested", [False, True])
def test_string_annotations(nested):
    model = BuiltinAnnotationsModel().eval()

    def forward(self, systems, outputs, selected_atoms):
        return {}

    if nested:
        forward.__annotations__ = {
            "systems": List["System"],
            "outputs": Dict[str, "ModelOutput"],
            "selected_atoms": Optional[Labels],
            "return": Dict[str, "TensorMap"],
        }
    else:
        forward.__annotations__ = {
            "systems": "list[System]",
            "outputs": "dict[str, ModelOutput]",
            "selected_atoms": "Optional[Labels]",
            "return": "dict[str, TensorMap]",
        }
    model.forward = forward.__get__(model)
    AtomisticModel(
        model,
        ModelMetadata(),
        LegacyModelCapabilities(
            interaction_range=0.0, supported_devices=["cpu"], dtype="float64"
        ),
    )


@pytest.mark.parametrize(
    "argument, annotation, message",
    [
        ("systems", list, "`systems` argument"),
        ("systems", list[int], "`systems` argument"),
        ("systems", "list[int]", "`systems` argument"),
        ("outputs", dict, "`outputs` argument"),
        ("outputs", dict[int, ModelOutput], "`outputs` argument"),
        ("outputs", dict[str, TensorMap], "`outputs` argument"),
        ("return", dict, "`forward()` must return"),
        ("return", dict[int, TensorMap], "`forward()` must return"),
        ("return", dict[str, ModelOutput], "`forward()` must return"),
    ],
)
def test_invalid_builtin_annotations(argument, annotation, message):
    model = BuiltinAnnotationsModel().eval()

    def forward(self, systems, outputs, selected_atoms):
        return {}

    forward.__annotations__ = dict(BuiltinAnnotationsModel.forward.__annotations__)
    forward.__annotations__[argument] = annotation
    model.forward = forward.__get__(model)
    with pytest.raises(TypeError, match=re.escape(message)):
        AtomisticModel(
            model,
            ModelMetadata(),
            LegacyModelCapabilities(
                interaction_range=0.0, supported_devices=["cpu"], dtype="float64"
            ),
        )


def test_access_module(tmpdir):
    model = FullModel()
    model.train(False)

    capabilities = LegacyModelCapabilities(
        length_unit="nm",
        interaction_range=0.0,
        supported_devices=["cpu"],
        dtype="float64",
    )
    atomistic = AtomisticModel(model, ModelMetadata(), capabilities)

    # Access wrapped module
    assert atomistic.module is model

    atomistic.save(tmpdir / "export.pt")
    loaded_atomistic = load_atomistic_model(tmpdir / "export.pt")

    # Access wrapped module after loading
    loaded_atomistic.module

    # Verfify that it contains the original submodules
    loaded_atomistic.module.first
    loaded_atomistic.module.second
    loaded_atomistic.module.other


def test_is_atomistic_model(tmpdir):
    model = FullModel()
    model.train(False)

    capabilities = LegacyModelCapabilities(
        length_unit="A",
        interaction_range=0.0,
        supported_devices=["cpu"],
        dtype="float64",
    )
    atomistic = AtomisticModel(model, ModelMetadata(), capabilities)
    atomistic.save(tmpdir / "model.pt")

    scripted_atomistic = torch.jit.script(atomistic)
    loaded_atomistic = load_atomistic_model(tmpdir / "model.pt")

    assert is_atomistic_model(atomistic)
    assert is_atomistic_model(scripted_atomistic)
    assert is_atomistic_model(loaded_atomistic)

    match = "`module` should be a torch.nn.Module, not float"
    with pytest.raises(TypeError, match=match):
        is_atomistic_model(1.0)


def test_read_metadata(tmpdir):
    model = FullModel()
    model.train(False)

    capabilities = LegacyModelCapabilities(
        length_unit="nm",
        interaction_range=0.0,
        supported_devices=["cpu"],
        dtype="float64",
    )
    metadata = ModelMetadata(
        name="NEW_SOTA",
        description="A SOTA model",
        authors=["Alice", "Bob"],
        references={"implementation": ["doi:1234", "arXiv:1234"]},
    )
    atomistic = AtomisticModel(model, metadata, capabilities)
    atomistic.save(tmpdir / "model.pt")

    extracted_metadata = read_model_metadata(str(tmpdir / "model.pt"))

    assert str(extracted_metadata) == str(metadata)


@pytest.mark.parametrize("n_systems", [0, 1, 8])
@pytest.mark.parametrize("torch_scripted_model", [True, False])
def test_predictions(model, tmp_path, system, n_systems, torch_scripted_model):
    os.chdir(tmp_path)
    model.save("export.pt")
    model_loaded = load_atomistic_model("export.pt")

    # check re-wrapping and re-saving an already scripted model
    if torch_scripted_model:
        assert isinstance(model_loaded.module, torch.jit.RecursiveScriptModule)
        wrapper = AtomisticModel(
            model_loaded.module,
            model_loaded.metadata(),
            model_loaded.capabilities(),
        )
        wrapper.save("export_scripted.pt")
        model_loaded = load_atomistic_model("export_scripted.pt")

    requested_neighbor_lists = model_loaded.requested_neighbor_lists()
    for requested_neighbor_list in requested_neighbor_lists:
        system.add_pairs(
            requested_neighbor_list,
            TensorBlock(
                values=torch.empty(0, 3, 1, dtype=torch.float64),
                samples=Labels(
                    [
                        "first_atom",
                        "second_atom",
                        "cell_shift_a",
                        "cell_shift_b",
                        "cell_shift_c",
                    ],
                    torch.empty(0, 5, dtype=torch.int32),
                ),
                components=[Labels.range("xyz", 3)],
                properties=Labels.range("distance", 1),
            ),
        )
    systems = [system] * n_systems

    outputs = {"tests::dummy::long_name": ModelOutput(sample_kind="system")}
    evaluation_options = ModelEvaluationOptions(length_unit="angstrom", outputs=outputs)

    result = model_loaded(systems, evaluation_options, check_consistency=True)
    assert "tests::dummy::long_name" in result
    assert isinstance(result["tests::dummy::long_name"], torch.ScriptObject)
    assert result["tests::dummy::long_name"]._type().name() == "TensorMap"


def test_consistent_requested_outputs(system):
    model = CustomOutputModel([])
    model.eval()

    outputs = {"energy": ModelOutput(unit="eV", sample_kind="system")}

    capabilities = LegacyModelCapabilities(
        length_unit="angstrom",
        atomic_types=[1, 2, 3],
        interaction_range=4.3,
        outputs=outputs,
        supported_devices=["cpu"],
        dtype="float64",
    )

    evaluation_options = ModelEvaluationOptions(length_unit="angstrom", outputs=outputs)
    atomistic = AtomisticModel(model, ModelMetadata(), capabilities)

    match = "the model did not produce the 'energy' output requested by the engine"
    with pytest.raises(ValueError, match=match):
        atomistic([system], evaluation_options, check_consistency=True)


def test_inconsistent_dtype(system):
    model = CustomOutputModel(["energy"], dtype=torch.float32)
    model.eval()

    outputs = {"energy": ModelOutput(unit="eV", sample_kind="system")}

    capabilities = LegacyModelCapabilities(
        length_unit="angstrom",
        atomic_types=[1, 2, 3],
        interaction_range=4.3,
        outputs=outputs,
        supported_devices=["cpu"],
        dtype="float64",
    )

    evaluation_options = ModelEvaluationOptions(length_unit="angstrom", outputs=outputs)
    atomistic = AtomisticModel(model, ModelMetadata(), capabilities)

    match = (
        "wrong dtype for 'energy': the model dtype is torch.float64 but "
        "the data uses torch.float32"
    )
    with pytest.raises(ValueError, match=match):
        atomistic([system], evaluation_options, check_consistency=True)


class WrongSamplesModel(torch.nn.Module):
    """A model producing a per-atom energy with the given samples"""

    def __init__(self, samples: Labels):
        super().__init__()
        self._samples = samples

    def forward(
        self,
        systems: List[System],
        outputs: Dict[str, ModelOutput],
        selected_atoms: Optional[Labels] = None,
    ) -> Dict[str, TensorMap]:
        block = TensorBlock(
            values=torch.zeros((len(self._samples), 1), dtype=torch.float64),
            samples=self._samples,
            components=[],
            properties=Labels("energy", torch.tensor([[0]])),
        )
        return {"energy": TensorMap(Labels("_", torch.tensor([[0]])), [block])}


@pytest.mark.parametrize(
    "samples",
    [
        [[0, 0], [0, 1], [0, 2], [0, 3]],  # extra samples
        [[0, 0], [0, 2]],  # missing samples
        [[0, 3], [0, 4], [0, 5]],  # unrelated samples, with the right number of entries
    ],
)
def test_wrong_per_atom_samples(samples):
    system = System(
        positions=torch.zeros((3, 3), dtype=torch.float64),
        types=torch.tensor([1, 1, 1]),
        cell=torch.eye(3, dtype=torch.float64),
        pbc=torch.tensor([True, True, True]),
        length_unit="angstrom",
    )

    model = WrongSamplesModel(Labels(["system", "atom"], torch.tensor(samples)))
    model.eval()

    outputs = {"energy": ModelOutput(unit="eV", sample_kind="atom")}
    capabilities = LegacyModelCapabilities(
        length_unit="angstrom",
        atomic_types=[1, 2, 3],
        interaction_range=4.3,
        outputs=outputs,
        supported_devices=["cpu"],
        dtype="float64",
    )

    evaluation_options = ModelEvaluationOptions(length_unit="angstrom", outputs=outputs)
    atomistic = AtomisticModel(model, ModelMetadata(), capabilities)

    match = (
        "invalid samples entries for 'energy', they do not match the "
        "`systems` and `selected_atoms`"
    )
    with pytest.raises(ValueError, match=match):
        atomistic([system], evaluation_options, check_consistency=True)


def test_not_requested_output(system):
    model = torch.jit.script(CustomOutputModel([], extra_outputs=["energy"]).eval())

    outputs = {
        "energy/scaled": ModelOutput(
            unit="eV",
            sample_kind="system",
            description="scaled energy",
        ),
        "energy": ModelOutput(
            unit="eV",
            sample_kind="system",
            description="energy without scaling",
        ),
    }

    capabilities = LegacyModelCapabilities(
        length_unit="angstrom",
        atomic_types=[1, 2, 3],
        interaction_range=4.3,
        outputs=outputs,
        supported_devices=["cpu"],
        dtype="float64",
    )

    atomistic = AtomisticModel(model, ModelMetadata(), capabilities)

    evaluation_options = ModelEvaluationOptions(length_unit="angstrom", outputs=outputs)
    # the model will be missing an output that was requested
    match = (
        "the model did not produce the 'energy/scaled' output requested by the engine"
    )
    with pytest.raises(ValueError, match=match):
        atomistic([system], evaluation_options, check_consistency=True)

    # make sure it does not crash with check_consistency=False
    atomistic([system], evaluation_options, check_consistency=False)

    # the model will create outputs that where not requested
    evaluation_options = ModelEvaluationOptions(length_unit="angstrom", outputs={})
    match = "the model produced an output named 'energy', which was not requested"
    with pytest.raises(ValueError, match=match):
        atomistic([system], evaluation_options, check_consistency=True)

    # make sure it does not crash with check_consistency=False
    atomistic([system], evaluation_options, check_consistency=False)


@pytest.mark.parametrize(
    "old_new_names", [("masses", "mass"), ("masses/variant", "mass/variant")]
)
def test_deprecated_outputs(system, old_new_names, capfd):
    torch.set_warn_always(True)
    old_name, new_name = old_new_names

    output = ModelOutput(unit="kg", sample_kind="atom")

    def make_capabilities(name):
        return LegacyModelCapabilities(
            length_unit="angstrom",
            atomic_types=[1, 2, 3],
            interaction_range=4.3,
            outputs={name: output},
            supported_devices=["cpu"],
            dtype="float64",
        )

    ######### case 1: model and engine use the old name #########
    model = CustomOutputModel([old_name], propertie_names={old_name: "mass"})

    if "/" in old_name:
        old_base = old_name.split("/")[0]
        new_base = new_name.split("/")[0]
        stderr_warning = (
            f"Warning: the '{old_base}' quantity in '{old_name}' is deprecated, "
            f"please update this code to use '{new_base}' instead."
        )
    else:
        stderr_warning = (
            f"Warning: the '{old_name}' quantity is deprecated, "
            f"please update this code to use '{new_name}' instead."
        )

    with torchscript_warning(capfd, match=stderr_warning, printed=True):
        capabilities = make_capabilities(old_name)

    message = (
        f"the '{old_name}' output name is deprecated, "
        f"please update the model to use '{new_name}' instead"
    )
    with pytest.warns(UserWarning, match=message):
        atomistic = AtomisticModel(model.eval(), ModelMetadata(), capabilities)

    # the model offers both the old and new name as output
    assert old_name in atomistic.capabilities().outputs
    assert new_name in atomistic.capabilities().outputs

    evaluation_options = ModelEvaluationOptions(
        length_unit="angstrom", outputs={old_name: output}
    )
    message = (
        f"the '{old_name}' output name is deprecated, "
        f"please update the engine to use '{new_name}' instead"
    )
    with pytest.warns(UserWarning, match=message):
        outputs = atomistic([system], evaluation_options, check_consistency=True)

    assert list(outputs.keys()) == [old_name]

    ######### case 2: model uses the old name, engine uses the new name #########
    model = CustomOutputModel([old_name], propertie_names={old_name: "mass"})
    with torchscript_warning(capfd, match=stderr_warning, printed=True):
        capabilities = make_capabilities(old_name)

    message = (
        f"the '{old_name}' output name is deprecated, "
        f"please update the model to use '{new_name}' instead"
    )
    with pytest.warns(UserWarning, match=message):
        atomistic = AtomisticModel(model.eval(), ModelMetadata(), capabilities)

    evaluation_options = ModelEvaluationOptions(
        length_unit="angstrom", outputs={new_name: output}
    )
    # no warning at evaluation time
    outputs = atomistic([system], evaluation_options, check_consistency=True)
    assert list(outputs.keys()) == [new_name]

    ######### case 3: model uses the new name, engine uses the old name #########
    model = CustomOutputModel([new_name])
    capabilities = make_capabilities(new_name)
    atomistic = AtomisticModel(model.eval(), ModelMetadata(), capabilities)

    # the model offers both the old and new name as output
    assert old_name in atomistic.capabilities().outputs
    assert new_name in atomistic.capabilities().outputs

    evaluation_options = ModelEvaluationOptions(
        length_unit="angstrom", outputs={old_name: output}
    )
    message = (
        f"the '{old_name}' output name is deprecated, "
        f"please update the engine to use '{new_name}' instead"
    )
    with pytest.warns(UserWarning, match=message):
        outputs = atomistic([system], evaluation_options, check_consistency=True)
        assert list(outputs.keys()) == [old_name]

    ######### case 4: both model and engine use the new name #########
    model = CustomOutputModel([new_name])
    capabilities = make_capabilities(new_name)
    atomistic = AtomisticModel(model.eval(), ModelMetadata(), capabilities)

    evaluation_options = ModelEvaluationOptions(
        length_unit="angstrom", outputs={new_name: output}
    )
    # should not warn
    outputs = atomistic([system], evaluation_options, check_consistency=True)
    assert list(outputs.keys()) == [new_name]

    torch.set_warn_always(False)


class ModelOutputWrap:
    def __init__(self):
        self._c = ModelOutput()

    def get_unit(self) -> str:
        return self._c.unit

    def set_unit(self, unit: str):
        self._c.unit = unit

    def get_quantity(self) -> str:
        return self._c.quantity

    def set_quantity(self, quantity: str):
        self._c.quantity = quantity

    def get_per_atom(self) -> bool:
        return self._c.per_atom

    def set_per_atom(self, per_atom: bool):
        self._c.per_atom = per_atom

    def get_sample_kind(self) -> str:
        return self._c.sample_kind

    def set_sample_kind(self, sample_kind: str):
        self._c.sample_kind = sample_kind

    def get_explicit_gradients(self) -> List[str]:
        return self._c.explicit_gradients

    def set_explicit_gradients(self, explicit_gradients: List[str]):
        self._c.explicit_gradients = explicit_gradients


def test_output():
    class TestModule(torch.nn.Module):
        def forward(self, x: ModelOutputWrap) -> ModelOutputWrap:
            return x

    module = TestModule()
    module = torch.jit.script(module)


class LegacyModelCapabilitiesWrap:
    def __init__(self):
        self._c = LegacyModelCapabilities()

    def get_outputs(self) -> Dict[str, ModelOutput]:
        return self._c.outputs

    def get_output(self, name: str) -> ModelOutput:
        return self._c.outputs[name]

    def set_output(self, name: str, output: ModelOutput):
        self._c.outputs[name] = output

    def get_atomic_types(self) -> List[int]:
        return self._c.atomic_types

    def set_atomic_types(self, atomic_types: List[int]):
        self._c.atomic_types = atomic_types

    def get_interaction_range(self) -> float:
        return self._c.interaction_range

    def set_interaction_range(self, interaction_range: float):
        self._c.interaction_range = interaction_range

    def get_length_unit(self) -> str:
        return self._c.length_unit

    def set_length_unit(self, unit: str):
        self._c.length_unit = unit

    def get_supported_devices(self) -> List[str]:
        return self._c.supported_devices

    def set_supported_devices(self, devices: List[str]):
        self._c.supported_devices = devices

    def get_dtype(self) -> str:
        return self._c.dtype

    def set_dtype(self, dtype: str):
        self._c.dtype = dtype


def test_legacy_capabilities():
    class TestModule(torch.nn.Module):
        def forward(
            self, x: LegacyModelCapabilitiesWrap
        ) -> LegacyModelCapabilitiesWrap:
            return x

    module = TestModule()
    module = torch.jit.script(module)


class ModelEvaluationOptionsWrap:
    def __init__(self):
        self._c = ModelEvaluationOptions()

    def get_length_unit(self) -> str:
        return self._c.length_unit

    def set_length_unit(self, unit: str):
        self._c.length_unit = unit

    def get_selected_atoms(self) -> Optional[Labels]:
        return self._c.selected_atoms

    def set_selected_atoms(self, selected_atoms: Optional[Labels]):
        self._c.selected_atoms = selected_atoms

    def get_outputs(self) -> Dict[str, ModelOutput]:
        return self._c.outputs

    def get_output(self, name: str) -> ModelOutput:
        return self._c.outputs[name]

    def set_output(self, name: str, output: ModelOutput):
        self._c.outputs[name] = output


def test_run_options():
    class TestModule(torch.nn.Module):
        def forward(self, x: ModelEvaluationOptionsWrap) -> ModelEvaluationOptionsWrap:
            return x

    module = TestModule()
    module = torch.jit.script(module)
