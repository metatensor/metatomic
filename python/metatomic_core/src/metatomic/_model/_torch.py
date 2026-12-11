import abc
import functools
from typing import Optional

import torch
from metatensor import Labels, TensorMap

from .._capabilities import ModelCapabilities
from .._quantity import Quantity
from .._system import PairListOptions, System
from . import _shared_torch_utils
from ._base import BaseModel


def _wrap_method(implementation, name: str):
    """
    Wrap the ``implementation`` of method ``name`` to add the behavior defined in the
    corresponding ``TorchModel._<name>_wrapper`` function.
    """

    @functools.wraps(implementation)
    def wrapper(self, *args):
        if getattr(type(self), name) is not wrapper:
            # this wrapper was called through `super().<name>()` in a subclass, only
            # run the implementation and let the subclass wrapper add the behavior
            return implementation(self, *args)

        add_behavior = getattr(TorchModel, f"_{name}_wrapper")
        return add_behavior(self, implementation, *args)

    return wrapper


class TorchModel(BaseModel, torch.nn.Module):
    """
    Base class for PyTorch-based atomistic models.

    This class provides a convenient way to implement models that use PyTorch for their
    computations. It is also a :py:class:`torch.nn.Module`, so parameters, buffers and
    sub-modules can be registered as usual.

    Subclasses should implement the typical :py:class:`torch.nn.Module`'s
    :py:meth:`forward` instead of :py:meth:`BaseModel.execute_inner` from
    :py:class:`BaseModel`. The :py:meth:`execute_inner` method is implemented by
    :py:class:`TorchModel` to handle gradients with autograd.

    Compared to :py:class:`BaseModel`, this class:

    - sets the :py:attr:`System.arrays_backend` to ``"torch"`` before calling
      :py:meth:`forward`, ensuring that the system's data will be accessible as
      :py:class:`torch.Tensor`;
    - uses automatic differentiation to compute the gradients with respect to
      ``"positions"`` and ``"strain"`` of outputs with ``sample_kind="system"``, unless
      the model already declares these gradients in its :py:meth:`capabilities`. This is
      done for :ref:`standard quantities <standard-quantities>` which support gradients,
      and for any custom quantity with ``sample_kind="system"``. The gradients computed
      with autograd are automatically added to the capabilities of the model. For these
      gradients to be correct, the outputs must be computed from
      :py:attr:`System.positions`, :py:attr:`System.cell` and the pair vectors in
      :py:meth:`System.pairs`.
    - collects the pair lists and additional inputs requested by all the sub-modules of
      this model in :py:meth:`requested_pair_lists` and :py:meth:`requested_inputs`. Any
      sub-module defining a ``requested_pair_lists()`` or ``requested_inputs()`` method
      will be included, and duplicated requests will be merged together.

    .. warning::

        This class does not support :py:func:`torch.jit.script` or
        :py:func:`torch.compile` at the top level, only eager PyTorch. It is still
        possible to script or compile sub-modules of the model:

        .. code-block:: python

            class MyScriptedModel(TorchModel):
                def __init__(self):
                    super().__init__()
                    self.submodule = torch.jit.script(MySubModule())

                def forward(self, systems, outputs, selected_atoms):
                    ...
                    self.submodule(...)
                    ...


            @torch.compile(dynamic=True)
            def compiled_function(positions, cell, pair_vectors, pair_samples):
                pass


            class MyCompiledModel(TorchModel):
                def __init__(self):
                    super().__init__()

                def forward(self, systems, outputs, selected_atoms):
                    ...
                    compiled_function(...)
                    ...

        .. seealso::

            :py:class:`metatomic_torch.TorchScriptModel` for a base class that supports
            compilation and scripting of the whole model, and then executing it without
            a Python interpreter.
    """

    def __init__(self):
        super().__init__()

    def __init_subclass__(cls, **kwargs):
        """
        Wrap the methods defined by the subclass to add the behavior of
        :py:class:`TorchModel` on top of them.
        """
        super().__init_subclass__(**kwargs)

        if "execute_inner" in cls.__dict__:
            raise TypeError(
                f"{cls.__name__} can not override execute_inner(), since it is "
                "defined by TorchModel. Implement forward() instead"
            )

        for name in ("capabilities", "requested_pair_lists", "requested_inputs"):
            implementation = cls.__dict__.get(name)

            if implementation is None:
                # this specific subclass does not override this method, it will use the
                # one from the parent. @abc.abstractmethod will make sure everything
                # is available at instantiation time.
                continue

            setattr(cls, f"_raw_{name}", implementation)
            setattr(cls, name, _wrap_method(implementation, name))

    def _raw_requested_pair_lists(
        self,
        requested_outputs: list[Quantity],
    ) -> list[PairListOptions]:
        """
        List the pair lists (neighbor lists) this model needs as input when computing
        the requested outputs.

        This method should be overridden by subclasses to specify the pair lists that
        the model requires. By default, it returns an empty list, indicating that no
        pair lists are needed.

        The pair lists requested by any sub-module of this model (any
        :py:class:`torch.nn.Module` with a ``requested_pair_lists()`` method) are
        automatically added to the ones returned by the implementation in the subclass.

        :param requested_outputs: outputs the model will compute. As for
            :py:meth:`forward`, the gradients computed with autograd are removed from
            these requests.
        """
        return []

    requested_pair_lists = _wrap_method(
        _raw_requested_pair_lists, "requested_pair_lists"
    )

    def _raw_requested_inputs(
        self,
        requested_outputs: list[Quantity],
    ) -> list[Quantity]:
        """
        List the additional per-system inputs this model needs when computing the
        requested outputs.

        This method should be overridden by subclasses to specify any additional
        per-system inputs that the model requires. By default, it returns an empty list,
        indicating that no additional inputs are needed.

        The inputs requested by any sub-module of this model (any
        :py:class:`torch.nn.Module` with a ``requested_inputs()`` method) are
        automatically added to the ones returned by the implementation in the subclass.

        :param requested_outputs: outputs the model will compute. As for
            :py:meth:`forward`, the gradients computed with autograd are removed from
            these requests.
        """
        return []

    requested_inputs = _wrap_method(_raw_requested_inputs, "requested_inputs")

    @abc.abstractmethod
    def forward(
        self,
        systems: list[System],
        selected_atoms: Optional[Labels],
        outputs: list[Quantity],
    ) -> list[TensorMap]:
        """
        Run the model and compute the requested outputs.

        :param systems: systems to run the model on, with their
            :py:attr:`System.arrays_backend` set to ``"torch"``
        :param outputs: outputs the model should compute. The gradients computed with
            autograd are removed from these requests.
        :param selected_atoms: optional selection of atoms to compute outputs for, or
            ``None`` to use all atoms
        :return: the computed outputs, one :py:class:`metatensor.TensorMap` per
            requested output, in the same order

        When running on CUDA, :py:meth:`forward` is called with the stream given to
        :py:func:`execute_model` set as the current torch stream. The model should
        submit all its work to this stream. By default, torch operations use the current
        stream, so most models don't need to do anything specific. If a model wants to
        use other streams (i.e. use ``with torch.cuda.stream(...)``), it should make
        these streams wait for the current one before using the systems' data, and make
        the current stream wait for them before returning.
        """

    def execute_inner(
        self,
        systems: list[System],
        selected_atoms: Optional[Labels],
        requested_outputs: list[Quantity],
        stream: Optional[int],
    ) -> list[TensorMap]:
        """
        Run the model by calling :py:meth:`forward`, and compute the gradients that
        the model does not compute explicitly with autograd.

        This method should not be called directly, use :py:func:`execute_model`
        instead. It should also not be overridden by subclasses.
        """
        return _shared_torch_utils.execute_with_autograd(
            self,
            self._raw_capabilities,
            systems,
            selected_atoms,
            requested_outputs,
            stream,
        )

    ### ============================================================================ ###

    def _capabilities_wrapper(self, implementation) -> ModelCapabilities:
        """
        Wrap a subclass ``implementation`` of capabilities() to add autograd gradients
        to the outputs.
        """
        capabilities = implementation(self)
        if not isinstance(capabilities, ModelCapabilities):
            # let the caller report the error
            return capabilities

        return _shared_torch_utils.add_autograd_gradients(capabilities)

    def _requested_pair_lists_wrapper(
        self,
        implementation,
        requested_outputs: list[Quantity],
    ) -> list[PairListOptions]:
        """
        Wrap a subclass ``implementation`` of ``requested_pair_lists()`` to collect the
        requests from all the sub-modules of this model.
        """
        inner_outputs, _ = _shared_torch_utils.split_gradients(
            self._raw_capabilities, requested_outputs
        )

        requests = []
        for module_name, module in self._modules_with("requested_pair_lists"):
            if module is self:
                new_requests = implementation(self, inner_outputs)
            elif isinstance(module, TorchModel):
                # only get the requests of this module, its sub-modules are already
                # part of `self._modules_with()`
                new_requests = module._raw_requested_pair_lists(inner_outputs)
            else:
                new_requests = module.requested_pair_lists(inner_outputs)
            requests.append((module_name, new_requests))

        return _merge_pair_lists(requests)

    def _requested_inputs_wrapper(
        self,
        implementation,
        requested_outputs: list[Quantity],
    ) -> list[Quantity]:
        """
        Wrap a subclass ``implementation`` of ``requested_inputs()`` to collect the
        requests from all the sub-modules of this model.
        """
        inner_outputs, _ = _shared_torch_utils.split_gradients(
            self._raw_capabilities, requested_outputs
        )

        requests = []
        for module_name, module in self._modules_with("requested_inputs"):
            if module is self:
                new_inputs = implementation(self, inner_outputs)
            elif isinstance(module, TorchModel):
                # only get the requests of this module, its sub-modules are already
                # part of `self._modules_with()`
                new_inputs = module._raw_requested_inputs(inner_outputs)
            else:
                new_inputs = module.requested_inputs(inner_outputs)
            requests.append((module_name, new_inputs))

        return _merge_inputs(requests)

    def _modules_with(self, method: str):
        """
        Iterate over all the modules in this model (including the model itself) with a
        method named ``method``, yielding ``(name, module)`` pairs.
        """
        root_name = self.__class__.__name__
        for name, module in self.named_modules():
            if hasattr(module, method):
                yield (root_name if name == "" else f"{root_name}.{name}", module)


def _merge_pair_lists(requests) -> list[PairListOptions]:
    """
    Merge the pair lists requested by multiple modules. ``requests`` should contain
    ``(module_name, list[PairListOptions])`` pairs.
    """
    # keep in sync with `_merge_pair_lists` in `metatomic_torch/_model.py`
    requested: list[PairListOptions] = []
    for module_name, new_requests in requests:
        for new_options in new_requests:
            if not isinstance(new_options, PairListOptions):
                raise TypeError(
                    f"requested_pair_lists() of {module_name} must return a "
                    f"list of PairListOptions, got an element of type "
                    f"{type(new_options)}"
                )

            new_options = PairListOptions(
                cutoff=new_options.cutoff,
                full_list=new_options.full_list,
                strict=new_options.strict,
                requested_by=new_options.requested_by,
            )
            new_options.add_request(module_name)

            for existing in requested:
                if existing == new_options:
                    for request in new_options.requested_by:
                        existing.add_request(request)
                    break
            else:
                requested.append(new_options)

    return requested


def _merge_inputs(requests) -> list[Quantity]:
    """
    Merge the inputs requested by multiple modules. ``requests`` should contain
    ``(module_name, list[Quantity])`` pairs.
    """
    # keep in sync with `_merge_inputs` in `metatomic_torch/_model.py`
    requested: dict[str, Quantity] = {}
    requestors: dict[str, str] = {}
    for module_name, new_inputs in requests:
        for new_input in new_inputs:
            if not isinstance(new_input, Quantity):
                raise TypeError(
                    f"requested_inputs() of {module_name} must return a list of "
                    f"Quantity, got an element of type {type(new_input)}"
                )

            name = new_input.name
            if name not in requested:
                requested[name] = new_input
                requestors[name] = module_name
                continue

            existing = requested[name]
            for attribute in ["unit", "sample_kind"]:
                new_value = getattr(new_input, attribute)
                existing_value = getattr(existing, attribute)
                if new_value != existing_value:
                    raise ValueError(
                        f"the input '{name}' is requested with different "
                        f"{attribute} by '{module_name}' "
                        f"({attribute}='{new_value}') and "
                        f"'{requestors[name]}' ({attribute}='{existing_value}')"
                    )

    return list(requested.values())
