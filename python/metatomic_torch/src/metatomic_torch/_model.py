"""
Define models with the ``metatomic.torch`` types, which can be exported to TorchScript
with :py:meth:`TorchScriptModel.save`, while still running them in Python with
:py:func:`metatomic.execute_model`.
"""

import abc
import datetime
import functools
import inspect
import json
import os
import platform
from typing import Optional, Union, get_args, get_origin, get_type_hints

import metatensor as mts
import torch
from metatensor.torch import Labels, TensorMap

import metatomic
from metatomic import BaseModel

from . import (
    ModelCapabilities,
    ModelMetadata,
    PairListOptions,
    Quantity,
    System,
    _shared_torch_utils,
)
from . import __version__ as metatomic_torch_version
from ._conversions import convert_block, convert_labels, convert_tensor
from ._extensions import _collect_extensions


class TorchScriptModel(BaseModel, torch.nn.Module):
    """
    Base class for PyTorch-based atomistic models that can be exported to TorchScript.

    All the methods implemented by subclasses use the TorchScript-compatible classes
    from :py:mod:`metatomic.torch` (:py:class:`System`, :py:class:`Quantity`, ...) and
    :py:mod:`metatensor.torch`. The model can be exported to TorchScript and saved to a
    ``.pt`` file with :py:meth:`save`.

    The model can also be executed directly from Python with
    :py:func:`metatomic.execute_model`. The model behaves like a
    :py:class:`metatomic.TorchModel`: gradients of the outputs with respect to positions
    and strain are computed with autograd, and the pair lists and inputs requested by
    sub-modules are collected automatically.

    :py:meth:`capabilities` always returns what the model itself declares, without the
    gradients computed with autograd. :py:meth:`requested_pair_lists` and
    :py:meth:`requested_inputs` return the requests of the model and of all its
    sub-modules (any :py:class:`torch.nn.Module` with a ``requested_pair_lists()`` or
    ``requested_inputs()`` method). This is the same in Python and in TorchScript.

    The model can be exported to a standalone TorchScript file with :py:meth:`save`,
    storing metadata about the model and the export environment in the ``.pt`` file.

    By default, the model runs on the device of the systems, and is moved to this device
    if needed. The ``"device"`` option (see :py:meth:`set_options`) makes the model
    always run on a given device instead. Subclasses can accept additional options by
    overriding :py:meth:`set_options`.

    Subclasses should implement the following methods:

    .. code-block:: python

        from typing import Optional

        import metatomic.torch as mta
        from metatensor.torch import Labels, TensorMap


        class MyModel(mta.TorchScriptModel):
            def capabilities(self) -> mta.ModelCapabilities: ...

            def metadata(self) -> mta.ModelMetadata: ...

            # optional, defaults to no pair lists
            def requested_pair_lists(
                self, requested_outputs: list[mta.Quantity]
            ) -> list[mta.PairListOptions]: ...

            # optional, defaults to no additional inputs
            def requested_inputs(
                self, requested_outputs: list[mta.Quantity]
            ) -> list[mta.Quantity]: ...

            # optional, defaults to rejecting any option other than "device"
            def set_options(self, options: dict[str, str]) -> None: ...

            def forward(
                self,
                systems: list[mta.System],
                selected_atoms: Optional[Labels],
                outputs: list[mta.Quantity],
            ) -> list[TensorMap]: ...
    """

    def __init__(self):
        super().__init__()
        _check_annotations(type(self))

        # name of this model in the requestors of pair lists and inputs. This is
        # stored as an attribute, since TorchScript can not access the class name.
        self._class_name = type(self).__name__
        # device requested with `set_options()`, if any. This is only used when
        # running the model from Python, the plugin for exported models handles the
        # same option on its own.
        self._requested_device: Optional[torch.device] = None
        # device on which the model currently is, if known. This is only used when
        # running the model from Python, to move the model to the device of the
        # systems when needed.
        self._device: Optional[torch.device] = None

    def __init_subclass__(cls, **kwargs):
        """Make the methods defined by subclasses available in TorchScript"""
        super().__init_subclass__(**kwargs)

        if "execute_inner" in cls.__dict__:
            raise TypeError(
                f"{cls.__name__} can not override execute_inner(), since it is "
                "defined by TorchScriptModel. Implement forward() instead"
            )

        for name in ("capabilities", "metadata"):
            implementation = cls.__dict__.get(name)
            if implementation is not None:
                torch.jit.export(implementation)

        # The requests defined by subclasses are moved to `_raw_<name>`, so that
        # `TorchScriptModel.<name>` can add the requests of sub-modules to them.
        # Similarly, the options defined by subclasses are moved to
        # `_raw_set_options`, so that `TorchScriptModel.set_options` can handle the
        # "device" option. This one is exported to TorchScript, so that the plugin for
        # exported models can call it.
        for name in ("requested_pair_lists", "requested_inputs", "set_options"):
            implementation = cls.__dict__.get(name)
            if implementation is not None:
                if name == "set_options":
                    torch.jit.export(implementation)
                implementation.__name__ = f"_raw_{name}"
                implementation.__qualname__ = f"{cls.__qualname__}._raw_{name}"
                setattr(cls, f"_raw_{name}", implementation)
                delattr(cls, name)

    @abc.abstractmethod
    def capabilities(self) -> ModelCapabilities:
        """
        Get the capabilities of this model.

        When running the model with :py:func:`metatomic.execute_model`, the gradients
        that can be computed with autograd are added to the outputs.
        """

    @abc.abstractmethod
    def metadata(self) -> ModelMetadata:
        """Get metadata describing this model."""

    @torch.jit.export
    def requested_pair_lists(
        self,
        requested_outputs: list[Quantity],
    ) -> list[PairListOptions]:
        """
        List the pair lists (neighbor lists) this model needs as input when computing
        the requested outputs.

        Subclasses can override this method to request pair lists, by default no pair
        lists are requested. The pair lists requested by all sub-modules (any
        :py:class:`torch.nn.Module` with a ``requested_pair_lists()`` method) are
        added to the ones requested by the subclass, and identical requests are merged
        together.

        :param requested_outputs: outputs the model will compute, without the
            gradients computed with autograd.
        """
        requested: list[PairListOptions] = []
        for name, module in self.named_modules():
            new_requests: list[PairListOptions] = []
            if hasattr(module, "_raw_requested_pair_lists"):
                # `module` is a TorchScriptModel (maybe self), so we only get the
                # requests directly defined by this module, its sub-modules are also
                # part of `named_modules()` and will be processed in their own iteration
                # of the loop
                new_requests = module._raw_requested_pair_lists(requested_outputs)
            elif hasattr(module, "requested_pair_lists"):
                new_requests = module.requested_pair_lists(requested_outputs)

            requestor = self._class_name
            if name != "":
                requestor += "." + name

            if not torch.jit.is_scripting():
                _check_torch_list(
                    new_requests,
                    metatomic.PairListOptions,
                    f"requested_pair_lists() of {requestor}",
                )
            _merge_pair_lists(requested, new_requests, requestor)

        return requested

    @torch.jit.export
    def requested_inputs(
        self,
        requested_outputs: list[Quantity],
    ) -> list[Quantity]:
        """
        List the additional per-system inputs this model needs when computing the
        requested outputs.

        Subclasses can override this method to request inputs, by default no inputs
        are requested. The inputs requested by all sub-modules (any
        :py:class:`torch.nn.Module` with a ``requested_inputs()`` method) are added to
        the ones requested by the subclass.

        :param requested_outputs: outputs the model will compute, without the
            gradients computed with autograd.
        """
        requested: list[Quantity] = []
        requested_by: list[str] = []

        for name, module in self.named_modules():
            new_inputs: list[Quantity] = []
            if hasattr(module, "_raw_requested_inputs"):
                # `module` is a TorchScriptModel (maybe self), so we only get the
                # requests directly defined by this module, its sub-modules are also
                # part of `named_modules()` and will be processed in their own iteration
                # of the loop
                new_inputs = module._raw_requested_inputs(requested_outputs)
            elif hasattr(module, "requested_inputs"):
                new_inputs = module.requested_inputs(requested_outputs)

            requestor = self._class_name
            if name != "":
                requestor += "." + name

            if not torch.jit.is_scripting():
                _check_torch_list(
                    new_inputs,
                    metatomic.Quantity,
                    f"requested_inputs() of {requestor}",
                )
            _merge_inputs(requested, requested_by, new_inputs, requestor)

        return requested

    def _raw_requested_pair_lists(
        self,
        requested_outputs: list[Quantity],
    ) -> list[PairListOptions]:
        # default implementation, subclasses can override this to request pair lists
        return []

    def _raw_requested_inputs(
        self,
        requested_outputs: list[Quantity],
    ) -> list[Quantity]:
        # default implementation, subclasses can override this to request extra inputs
        return []

    @torch.jit.export
    def _raw_set_options(self, options: dict[str, str]) -> None:
        # default implementation, subclasses can override this to accept options
        if len(options) != 0:
            raise ValueError(
                "unknown options for "
                + self._class_name
                + ": "
                + ", ".join(list(options.keys()))
            )

    @abc.abstractmethod
    def forward(
        self,
        systems: list[System],
        selected_atoms: Optional[Labels],
        outputs: list[Quantity],
    ) -> list[TensorMap]:
        """
        Run the model and compute the requested outputs.

        :param systems: systems to run the model on
        :param selected_atoms: optional selection of atoms to compute outputs for, or
            ``None`` to use all atoms
        :param outputs: outputs the model should compute. The gradients computed with
            autograd are removed from these requests.
        :return: the computed outputs, one :py:class:`metatensor.torch.TensorMap` per
            requested output, in the same order
        """

    def set_options(self, options: dict[str, str]) -> None:
        """
        Configure this model with a set of options.

        The ``"device"`` option is handled by :py:class:`TorchScriptModel`: when given,
        the model is moved to this device and always runs there. The systems are moved
        to this device before calling :py:meth:`forward`, and the outputs are moved
        back to the device of the systems, so engines can keep the systems on the CPU
        even if the model does not support it. Otherwise, the model runs on the device
        of the systems.

        Subclasses can override this method to accept additional options. The
        overridden method receives all the options except ``"device"``, and should
        raise an error for options it does not know. It is called before handling the
        ``"device"`` option, so :py:meth:`capabilities` can depend on the options. The
        default implementation rejects any option. The overridden method must be
        compatible with TorchScript, since it is also called when loading an exported
        model with :py:func:`metatomic.load_model`, with the same options (except
        ``"extensions_directory"``, which is used to load the model):

        .. code-block:: python

            def set_options(self, options: dict[str, str]) -> None:
                for name, value in options.items():
                    if name == "cutoff":
                        self.cutoff = float(value)
                    else:
                        raise ValueError(f"unknown option for MyModel: {name}")

        :param options: options for this model, with string keys and values
        """
        options = dict(options)
        device = options.pop("device", None)

        self._raw_set_options(options)

        if device is not None:
            try:
                device = torch.device(device)
            except RuntimeError as e:
                raise ValueError(f"invalid device '{device}'") from e

            # check that both the model and the machine support this device
            if device.type == "cpu":
                name, available = "cpu", True
            elif device.type == "cuda":
                name, available = "cuda", torch.cuda.is_available()
            elif device.type == "mps":
                name, available = "metal", torch.backends.mps.is_available()
            else:
                raise ValueError(
                    f"unsupported device '{device}', expected a 'cpu', 'cuda' or "
                    "'mps' device"
                )

            supported_devices = self.capabilities().supported_devices
            if name not in supported_devices:
                raise ValueError(
                    f"the model does not support the '{name}' device, it supports "
                    f"{', '.join(supported_devices)}"
                )

            if not available:
                raise ValueError(
                    f"the '{name}' device is not available on this machine"
                )

            self._requested_device = device
            self.to(self._requested_device)
            self._device = self._requested_device

    def execute_inner(
        self,
        systems: list[metatomic.System],
        selected_atoms: Optional[mts.Labels],
        requested_outputs: list[metatomic.Quantity],
        stream: Optional[int],
    ) -> list[mts.TensorMap]:
        """
        Run the model by calling :py:meth:`forward`, and compute the gradients that the
        model does not compute explicitly with autograd.

        This method should not be called directly, use
        :py:func:`metatomic.execute_model` instead. It should also not be overridden by
        subclasses.
        """
        return _shared_torch_utils.execute_with_autograd(
            functools.partial(_forward_with_core_types, self),
            lambda: _metadata_from_torch(
                self.capabilities(), metatomic.ModelCapabilities, "capabilities()"
            ),
            systems,
            selected_atoms,
            requested_outputs,
            stream,
        )

    def save(
        self,
        path: str | os.PathLike,
        collect_extensions: Optional[str] = None,
    ):
        """
        Export this model to TorchScript, and save it to ``path``.

        :param path: where to save the model
        :param collect_extensions: if not ``None``, all currently loaded PyTorch
            extensions will be collected in this directory. If this directory already
            exists, it is removed and re-created.
        """
        if os.environ.get("PYTORCH_JIT") == "0":
            raise RuntimeError(
                "found PYTORCH_JIT=0 in the environment, "
                "we can not save models without TorchScript"
            )

        try:
            module = torch.jit.script(self)
        except RuntimeError as e:
            raise RuntimeError("could not convert the model to TorchScript") from e

        module.eval()

        # Metadata about where and when the model was exported
        export_metadata = {
            "date": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "platform": platform.machine() + "-" + platform.system(),
        }

        if collect_extensions is not None:
            export_metadata["extensions_directory"] = str(collect_extensions)

        extensions, deps = _collect_extensions(extensions_path=collect_extensions)

        json_metadata, _ = module.metadata().__getstate__()
        torch.jit.save(
            module.to("cpu"),  # this allows to torch.jit.load without devices
            os.fspath(path),
            _extra_files={
                "torch-version": torch.__version__,
                "metatomic-version": metatomic_torch_version,
                "extensions": json.dumps(extensions),
                "extensions-deps": json.dumps(deps),
                "export-metadata": json.dumps(export_metadata),
                "model-metadata": json_metadata,
            },
        )

    # The methods of this class use `metatomic.torch` types, so we override the hooks
    # used by `execute_model` to convert from/to `metatomic` types, and add the behavior
    # of `metatomic.TorchModel` (gradients computed with autograd, and requests of
    # sub-modules).

    def _mta_capabilities(self) -> metatomic.ModelCapabilities:
        capabilities = _metadata_from_torch(
            self.capabilities(), metatomic.ModelCapabilities, "capabilities()"
        )
        capabilities = _shared_torch_utils.add_autograd_gradients(capabilities)

        if (
            self._requested_device is not None
            and "cpu" not in capabilities.supported_devices
        ):
            # systems are moved to the requested device, so engines can keep them on
            # the CPU even if the model can not run there
            capabilities.supported_devices = [*capabilities.supported_devices, "cpu"]

        return capabilities

    def _mta_metadata(self) -> metatomic.ModelMetadata:
        return _metadata_from_torch(
            self.metadata(), metatomic.ModelMetadata, "metadata()"
        )

    def _mta_requested_pair_lists(
        self,
        requested_outputs: list[metatomic.Quantity],
    ) -> list[metatomic.PairListOptions]:
        inner_outputs, _ = _shared_torch_utils.split_gradients(
            lambda: _metadata_from_torch(
                self.capabilities(), metatomic.ModelCapabilities, "capabilities()"
            ),
            requested_outputs,
        )
        torch_outputs = [_metadata_to_torch(output) for output in inner_outputs]

        return _list_from_torch(
            self.requested_pair_lists(torch_outputs),
            metatomic.PairListOptions,
            "requested_pair_lists()",
        )

    def _mta_requested_inputs(
        self,
        requested_outputs: list[metatomic.Quantity],
    ) -> list[metatomic.Quantity]:
        inner_outputs, _ = _shared_torch_utils.split_gradients(
            lambda: _metadata_from_torch(
                self.capabilities(), metatomic.ModelCapabilities, "capabilities()"
            ),
            requested_outputs,
        )
        torch_outputs = [_metadata_to_torch(output) for output in inner_outputs]

        return _list_from_torch(
            self.requested_inputs(torch_outputs),
            metatomic.Quantity,
            "requested_inputs()",
        )


### ================================================================================ ###


def _check_annotations(cls: type[TorchScriptModel]):
    """
    Check that the methods implemented by ``cls`` have the same arguments and type
    annotations as the corresponding methods of :py:class:`TorchScriptModel`.
    """
    for name in (
        "capabilities",
        "metadata",
        "requested_pair_lists",
        "requested_inputs",
        "set_options",
        "forward",
    ):
        reference = getattr(TorchScriptModel, name)
        # some methods are renamed by `TorchScriptModel.__init_subclass__`
        method = getattr(cls, f"_raw_{name}", getattr(cls, name))
        context = f"{cls.__name__}.{name}()"

        try:
            # ignore `self`
            arguments = list(inspect.signature(method).parameters)[1:]
            # this also resolves postponed and forward-reference annotations
            annotations = get_type_hints(method)
        except Exception as e:
            raise TypeError(
                f"could not resolve the type annotations of {context}: {e}. Optional "
                "arguments must use `Optional[Labels]` and not `Labels | None`"
            ) from e

        expected_arguments = list(inspect.signature(reference).parameters)[1:]
        if arguments != expected_arguments:
            raise TypeError(
                f"{context} takes unexpected arguments: expected "
                f"({', '.join(expected_arguments)}), got ({', '.join(arguments)})"
            )

        for argument, expected in get_type_hints(reference).items():
            if argument == "return":
                message = f"the return type of {context}"
            else:
                message = f"the `{argument}` argument of {context}"
            message += f" must be annotated with `{_format_annotation(expected)}`"

            if argument not in annotations:
                raise TypeError(f"{message}, but it has no annotation")

            actual = annotations[argument]
            if get_origin(expected) is None:
                # get_origin returns None for non-generic types, and we can can compare
                # these directly
                matches = actual is expected
            else:
                # compare origin and arguments, since `List[int] != list[int]`
                same_origin = get_origin(actual) is get_origin(expected)
                matches = same_origin and get_args(actual) == get_args(expected)

            if not matches:
                raise TypeError(f"{message}, not `{_format_annotation(actual)}`")


def _format_annotation(annotation) -> str:
    """
    Format a type annotation for error messages. This is needed because TorchScript
    classes do not have a ``__name__`` or a readable ``repr``.
    """
    for name, cls in (
        ("Labels", Labels),
        ("ModelCapabilities", ModelCapabilities),
        ("ModelMetadata", ModelMetadata),
        ("None", type(None)),
        ("PairListOptions", PairListOptions),
        ("Quantity", Quantity),
        ("System", System),
        ("TensorMap", TensorMap),
    ):
        if annotation is cls:
            return name

    origin = get_origin(annotation)
    if origin is None:
        return getattr(annotation, "__name__", str(annotation))

    args = [_format_annotation(arg) for arg in get_args(annotation)]
    if origin is Union:
        if len(args) == 2 and args[1] == "None":
            return f"Optional[{args[0]}]"
        return f"Union[{', '.join(args)}]"

    return f"{_format_annotation(origin)}[{', '.join(args)}]"


# This is a TorchScript-compatible implementation of `_merge_pair_lists` in
# `metatomic/_model/_torch.py`, and should be kept in sync with it.
def _merge_pair_lists(
    requested: list[PairListOptions],
    new_requests: list[PairListOptions],
    requestor: str,
):
    """
    Add the pair lists in ``new_requests`` (requested by ``requestor``) to
    ``requested``, merging identical requests. This function is TorchScript compatible.
    """
    for new_options in new_requests:
        options = PairListOptions(
            cutoff=new_options.cutoff,
            full_list=new_options.full_list,
            strict=new_options.strict,
        )
        for existing_request in new_options.requested_by:
            options.add_request(existing_request)
        options.add_request(requestor)

        found = False
        for existing in requested:
            if existing == options:
                for new_request in options.requested_by:
                    existing.add_request(new_request)
                found = True
                break

        if not found:
            requested.append(options)


# This is a TorchScript-compatible implementation of `_merge_inputs` in
# `metatomic/_model/_torch.py`, and should be kept in sync with it.
def _merge_inputs(
    requested: list[Quantity],
    requested_by: list[str],
    new_inputs: list[Quantity],
    requestor: str,
):
    """
    Add the inputs in ``new_inputs`` (requested by ``requestor``) to ``requested``,
    checking that inputs with the same name are compatible. ``requested_by`` contains
    the name of the module that first requested each input. This function is
    TorchScript compatible.
    """
    for new_input in new_inputs:
        found = False
        for i, existing in enumerate(requested):
            if existing.name != new_input.name:
                continue

            found = True
            if existing.unit != new_input.unit:
                raise ValueError(
                    f"the input '{new_input.name}' is requested with different unit "
                    f"by '{requestor}' (unit='{new_input.unit}') and "
                    f"'{requested_by[i]}' (unit='{existing.unit}')"
                )

            if existing.sample_kind != new_input.sample_kind:
                raise ValueError(
                    f"the input '{new_input.name}' is requested with different "
                    f"sample_kind by '{requestor}' "
                    f"(sample_kind='{new_input.sample_kind}') and "
                    f"'{requested_by[i]}' (sample_kind='{existing.sample_kind}')"
                )
            break

        if not found:
            requested.append(new_input)
            requested_by.append(requestor)


def _is_torch_tensor_map(value):
    """
    Return ``True`` if ``value`` is a :py:class:`metatensor.torch.TensorMap`, ``False``
    otherwise.
    """
    return (
        isinstance(value, torch.ScriptObject)
        and value._type().qualified_name()
        == "__torch__.torch.classes.metatensor.TensorMap"
    )


def _forward_with_core_types(
    model: TorchScriptModel,
    systems: list[metatomic.System],
    selected_atoms: Optional[mts.Labels],
    outputs: list[metatomic.Quantity],
) -> list[mts.TensorMap]:
    """
    Call ``model.forward()``, converting the arguments to :py:mod:`metatomic.torch`
    types, and the outputs back to :py:mod:`metatensor` types. The data is shared
    between both representations, keeping the autograd graph.
    """
    systems_device = systems[0].positions.device if systems else torch.device("cpu")
    device = model._requested_device
    if device is None:
        device = systems_device

    torch_systems = [_system_to_torch(system) for system in systems]
    if device != systems_device:
        torch_systems = [system.to(device=device) for system in torch_systems]

    if device != model._device:
        model.to(device)
        model._device = device

    if selected_atoms is not None:
        selected_atoms = convert_labels(selected_atoms, mts.torch, device)

    results = model(
        torch_systems,
        selected_atoms,
        [_metadata_to_torch(output) for output in outputs],
    )

    if not isinstance(results, (list, tuple)):
        # let the caller report the error
        return results

    core_results = []
    for result in results:
        assert _is_torch_tensor_map(result), (
            "forward() must return a list of metatensor.torch.TensorMap, "
            f"got an element of type {type(result)}"
        )
        if device != systems_device:
            result = result.to(device=systems_device)
        core_results.append(convert_tensor(result, mts))

    return core_results


# TorchScript name of the `metatomic.torch` classes corresponding to `metatomic` ones,
# without the "__torch__.torch.classes.metatomic." prefix
_TORCH_CLASS_NAMES = {
    metatomic.ModelCapabilities: "ModelCapabilitiesV2",
    metatomic.ModelMetadata: "ModelMetadata",
    metatomic.PairListOptions: "NeighborListOptions",
    metatomic.Quantity: "Quantity",
}


def _check_torch_object(value, cls, context: str):
    """
    Check that ``value``, returned by ``context``, is an instance of the
    :py:mod:`metatomic.torch` class corresponding to the :py:mod:`metatomic` class
    ``cls``.
    """
    expected = "__torch__.torch.classes.metatomic." + _TORCH_CLASS_NAMES[cls]
    if isinstance(value, torch.ScriptObject):
        actual = value._type().qualified_name()
    else:
        actual = str(type(value))

    if actual != expected:
        raise TypeError(
            f"{context} must return metatomic.torch.{cls.__name__}, "
            f"got an object of type {actual}"
        )


def _check_torch_list(values, cls, context: str):
    """
    Check that ``values``, returned by ``context``, is a list of instances of the
    :py:mod:`metatomic.torch` class corresponding to the :py:mod:`metatomic` class
    ``cls``.
    """
    if not isinstance(values, (list, tuple)):
        raise TypeError(f"{context} must return a list, got {type(values)}")

    for value in values:
        _check_torch_object(value, cls, f"{context} elements")


def _metadata_from_torch(value, cls, context: str):
    """
    Convert ``value``, a :py:mod:`metatomic.torch` object returned by ``context``,
    to the corresponding :py:mod:`metatomic` class ``cls``.
    """
    _check_torch_object(value, cls, context)

    # convert through the JSON representation
    json_string, _ = value.__getstate__()
    return cls.from_dict(json.loads(json_string))


def _list_from_torch(values, cls, context: str) -> list:
    """
    Convert ``values``, a list of :py:mod:`metatomic.torch` objects returned by
    ``context``, to a list of the corresponding :py:mod:`metatomic` class ``cls``.
    """
    _check_torch_list(values, cls, context)
    return [_metadata_from_torch(value, cls, context) for value in values]


def _metadata_to_torch(value):
    """
    Convert ``value``, an instance of one of the :py:mod:`metatomic` classes in
    ``_TORCH_CLASS_NAMES``, to the corresponding :py:mod:`metatomic.torch` class.
    """
    qualified_name = (
        "__torch__.torch.classes.metatomic." + _TORCH_CLASS_NAMES[type(value)]
    )

    # convert through the JSON representation.
    result = torch.ScriptObject.__new__(torch.ScriptObject)
    result.__setstate__((json.dumps(value.to_dict()), qualified_name))
    return result


def _system_to_torch(system: metatomic.System) -> System:
    """
    Convert a :py:class:`metatomic.System` with ``arrays_backend="torch"`` to a
    :py:class:`metatomic.torch.System`, sharing the same data and keeping the
    autograd graph.
    """
    assert system.arrays_backend == "torch", (
        "can only convert a System with arrays_backend='torch' to "
        f"metatomic.torch.System, got arrays_backend={system.arrays_backend!r}"
    )

    result = System(
        system.types,
        system.positions,
        system.cell,
        system.pbc,
        system.length_unit,
    )

    for options in system.known_pairs():
        pairs = convert_block(system.pairs(options), mts.torch)
        result.add_pairs(_metadata_to_torch(options), pairs)

    for name in system.known_custom_data():
        data = convert_tensor(system.custom_data(name), mts.torch)
        result.add_custom_data(name, data)

    return result
