"""
Implementation of the behavior of :py:class:`metatomic.TorchModel`: computing gradients
with autograd.

This file is used by both the ``metatomic`` and ``metatomic-torch`` packages. The
canonical version lives in ``metatomic-core``, and ``metatomic-torch`` contains a
symlink to it, so each published package has its own copy. This means this file must
only use absolute imports, and should not import anything private from either package.

Any changes to this file likely also need to be applied to
``metatomic-torch/plugin/common.cpp``, which is the C++ implementation for the
TorchScript plugins.
"""

import contextlib
import math
from typing import Optional

import metatensor as mts
import torch
from ctypes_dlpack import DLDeviceType
from metatensor import Labels, TensorBlock, TensorMap

from metatomic import (
    ModelCapabilities,
    Quantity,
    System,
    stream_synchronize,
)


# Standard quantities for which gradients can be computed with autograd. These are the
# only standard quantities that can contain gradients.
_AUTOGRAD_STANDARD_QUANTITIES = (
    "energy",
    "energy_ensemble",
    "energy_uncertainty",
    "feature",
)
_AUTOGRAD_GRADIENTS = ("positions", "strain")


def execute_with_autograd(
    forward,
    raw_capabilities,
    systems: list[System],
    selected_atoms: Optional[Labels],
    requested_outputs: list[Quantity],
    stream: Optional[int],
) -> list[TensorMap]:
    """
    Run a model by calling ``forward(systems, selected_atoms, outputs)``, and compute
    the gradients that the model does not compute explicitly with autograd.

    ``forward`` receives systems with ``arrays_backend="torch"``, set up to compute
    gradients with autograd, and the outputs without the gradients computed with
    autograd. ``raw_capabilities()`` should return the capabilities declared by the
    model, before adding the gradients computed with autograd. ``stream`` is handled
    as documented in :py:meth:`metatomic.BaseModel.execute_inner`.
    """
    inner_outputs, autograd_gradients = split_gradients(
        raw_capabilities, requested_outputs
    )
    all_gradients = set(g for gradients in autograd_gradients for g in gradients)

    if len(systems) != 0:
        systems[0].arrays_backend = "torch"
        device = systems[0].positions.device
    else:
        device = torch.device("cpu")

    with torch.enable_grad(), _run_with_stream(device, stream):
        torch_systems = []
        autograd_inputs = []
        for system in systems:
            torch_system, inputs = _torch_system(system, all_gradients)
            torch_systems.append(torch_system)
            autograd_inputs.append(inputs)

        outputs = forward(torch_systems, selected_atoms, inner_outputs)

        if not isinstance(outputs, (list, tuple)) or len(outputs) != len(
            requested_outputs
        ):
            # let the caller report the error
            return outputs

        backward_calls = _BackwardCalls(outputs, autograd_gradients)
        return [
            _finalize_output(
                output, gradients, torch_systems, autograd_inputs, backward_calls
            )
            for output, gradients in zip(outputs, autograd_gradients, strict=True)
        ]


def split_gradients(
    raw_capabilities, requested_outputs: list[Quantity]
) -> tuple[list[Quantity], list[list[str]]]:
    """
    Split the gradients in ``requested_outputs`` between the ones computed explicitly
    by the model and the ones computed with autograd.

    ``raw_capabilities()`` should return the capabilities declared by the model, before
    adding the gradients computed with autograd. It is only called if some gradients
    are requested.

    :return: the outputs to request from the model, containing only the explicit
        gradients; and for each output the list of gradients to compute with
        autograd.
    """
    if all(len(request.gradients) == 0 for request in requested_outputs):
        return list(requested_outputs), [[] for _ in requested_outputs]

    capabilities = raw_capabilities()

    inner_outputs = []
    autograd_gradients = []
    for request in requested_outputs:
        found = False
        for output in capabilities.outputs:
            if (
                output.name == request.name
                and output.sample_kind == request.sample_kind
            ):
                found = True
                declared = output
                break

        if not found:
            raise ValueError(
                f"the model does not declare the requested output "
                f"'{request.name}' with sample kind '{request.sample_kind}'"
            )

        explicit = declared.gradients

        gradients = [g for g in request.gradients if g not in explicit]
        if len(gradients) != 0 and not _supports_autograd(request):
            raise ValueError(
                f"gradients of '{request.name}' with sample kind "
                f"'{request.sample_kind}' can not be computed with autograd"
            )
        autograd_gradients.append(gradients)

        inner_outputs.append(
            Quantity(
                name=request.name,
                unit=request.unit,
                sample_kind=request.sample_kind,
                description=request.description,
                gradients=[g for g in request.gradients if g in explicit],
            )
        )

    return inner_outputs, autograd_gradients


def add_autograd_gradients(capabilities: ModelCapabilities) -> ModelCapabilities:
    """
    Get a copy of ``capabilities``, where the gradients that can be computed with
    autograd are added to the outputs.
    """
    # work on a copy, the model might return a cached object
    capabilities = ModelCapabilities.from_dict(capabilities.to_dict())

    outputs = []
    for output in capabilities.outputs:
        if _supports_autograd(output):
            gradients = output.gradients
            for gradient in _AUTOGRAD_GRADIENTS:
                if gradient not in gradients:
                    gradients.append(gradient)

            output = Quantity(
                name=output.name,
                unit=output.unit,
                sample_kind=output.sample_kind,
                description=output.description,
                gradients=gradients,
            )
        outputs.append(output)

    capabilities.outputs = outputs
    return capabilities


def _supports_autograd(quantity: Quantity) -> bool:
    """Wether a given quantity can have gradients computed with autograd."""
    if quantity.sample_kind != "system":
        return False

    if "::" in quantity.name:
        # custom quantities can have any gradients
        return True

    base_name = quantity.name.split("/")[0]
    return base_name in _AUTOGRAD_STANDARD_QUANTITIES


@contextlib.contextmanager
def _run_with_stream(device: torch.device, stream: Optional[int]):
    """
    Run the torch code inside this context manager following the contract of
    ``execute_inner`` for ``stream`` (see :c:func:`mta_execute_model`).

    On CUDA, the code runs with ``stream`` as the current torch stream, or waits for all
    the work to finish if ``stream`` is ``None``. Torch can not use a Metal command
    queue it does not own, so on MPS this waits for the work on ``stream`` to finish
    before running the code, and waits for the work submitted by torch to finish
    afterward.
    """
    if device.type == "cuda":
        if stream is None:
            yield
            torch.cuda.synchronize(device)
        else:
            if stream == 1:
                torch_stream = torch.cuda.default_stream(device)
            else:
                torch_stream = torch.cuda.ExternalStream(stream, device=device)

            with torch.cuda.stream(torch_stream):
                yield
    elif device.type == "mps":
        if stream is not None:
            device_id = 0 if device.index is None else device.index
            stream_synchronize((DLDeviceType.kDLMetal, device_id), stream)
        yield
        torch.mps.synchronize()
    else:
        yield


def _torch_system(
    system: System, gradients: set[str]
) -> tuple[System, dict[str, torch.Tensor]]:
    """
    Create a new :py:class:`System` containing the same data as ``system``, using
    :py:class:`torch.Tensor` for all arrays. If ``gradients`` contains ``"positions"``
    and/or ``"strain"``, the new system is set up to compute these gradients with
    autograd.

    The data is shared with ``system`` whenever possible, instead of being copied.

    :return: the new system, and the tensors to use as inputs to compute the
        ``gradients`` with autograd.
    """
    system.arrays_backend = "torch"
    positions = system.positions
    cell = system.cell

    inputs = {}
    if "positions" in gradients:
        positions = positions.detach().requires_grad_(True)
        inputs["positions"] = positions

    if "strain" in gradients:
        strain = torch.eye(
            3, dtype=positions.dtype, device=positions.device, requires_grad=True
        )
        positions = positions @ strain
        cell = cell @ strain
        inputs["strain"] = strain

    new_system = System(
        system.types,
        positions,
        cell,
        system.pbc,
        length_unit=system.length_unit,
        arrays_backend="torch",
    )

    for options in system.known_pairs():
        pairs = system.pairs(options).to(array_backend="torch")
        samples = pairs.samples
        vectors = pairs.values
        # register the pair vectors given by the engine with autograd, to make sure
        # gradients can flow from them to the positions and cell
        vectors = _PairsAutograd.apply(positions, cell, vectors, samples)

        new_pairs = TensorBlock(
            values=vectors,
            samples=samples.to(array_backend="torch"),
            components=[c.to(array_backend="torch") for c in pairs.components],
            properties=pairs.properties.to(array_backend="torch"),
        )
        new_system.add_pairs(options, new_pairs)

    for name in system.known_custom_data():
        data = system.custom_data(name)
        new_system.add_custom_data(name, data.to(array_backend="torch"))

    return new_system, inputs


class _PairsAutograd(torch.autograd.Function):
    """
    Register the pair vectors computed by the engine in the computational graph, as
    ``vectors = positions[second] - positions[first] + cell_shifts @ cell``, without
    actually re-computing them.
    """

    @staticmethod
    def forward(ctx, positions, cell, vectors, samples):
        ctx.samples = samples
        ctx.positions_shape = positions.shape
        # WARNING: we are not using `torch.autograd.Function` in the usual way here.
        # Instead we take the already computed vectors and return them directly. This
        # still causes torch to register the right function for `backward`.
        return vectors

    @staticmethod
    def backward(ctx, vectors_grad):
        vectors_grad = vectors_grad.reshape(-1, 3)

        positions_grad = None
        if ctx.needs_input_grad[0]:
            positions_grad = torch.zeros(
                ctx.positions_shape,
                dtype=vectors_grad.dtype,
                device=vectors_grad.device,
            )
            positions_grad.index_add_(
                0, ctx.samples.column("second_atom"), vectors_grad
            )
            positions_grad.index_add_(
                0, ctx.samples.column("first_atom"), vectors_grad, alpha=-1
            )

        cell_grad = None
        if ctx.needs_input_grad[1]:
            cell_shifts = torch.stack(
                [
                    ctx.samples.column("cell_shift_a"),
                    ctx.samples.column("cell_shift_b"),
                    ctx.samples.column("cell_shift_c"),
                ],
                dim=1,
            ).to(vectors_grad.dtype)
            cell_grad = cell_shifts.T @ vectors_grad

        return positions_grad, cell_grad, None, None


class _BackwardCalls:
    """
    Count the backward calls needed to compute all the gradients with autograd, to
    only keep the computational graph alive until the last of them.

    Keeping the graph with ``retain_graph=True`` in the last call wastes memory, and
    is not supported by default by backward functions created by
    :py:func:`torch.compile`.
    """

    def __init__(self, outputs: list[TensorMap], gradients: list[list[str]]):
        # this must match the calls to `torch.autograd.grad` in `_autograd_gradients`
        self.remaining = 0
        for output, output_gradients in zip(outputs, gradients, strict=True):
            if len(output_gradients) == 0 or not isinstance(output, TensorMap):
                continue

            for block in output.blocks():
                values = block.values
                if isinstance(values, torch.Tensor) and values.requires_grad:
                    # one call for each entry along the components and properties
                    self.remaining += math.prod(values.shape[1:])

    def retain_graph(self) -> bool:
        """
        Register a new backward call, and check if the graph should be kept alive
        after it.
        """
        self.remaining -= 1
        return self.remaining > 0


def _finalize_output(
    output: TensorMap,
    gradients: list[str],
    systems: list[System],
    autograd_inputs: list[dict[str, torch.Tensor]],
    backward_calls: _BackwardCalls,
) -> TensorMap:
    """
    Add the ``gradients`` computed with autograd to ``output``, and detach all the
    arrays from the computational graph to allow exporting them through DLPack.
    """
    if not isinstance(output, TensorMap):
        # let the caller report the error
        return output

    blocks = []
    for block in output.blocks():
        new_block = mts.detach_block(block)

        if len(gradients) != 0:
            for parameter, gradient in _autograd_gradients(
                block, gradients, systems, autograd_inputs, backward_calls
            ).items():
                new_block.add_gradient(parameter, gradient)

        blocks.append(new_block)

    return TensorMap(output.keys, blocks)


def _autograd_gradients(
    block: TensorBlock,
    gradients: list[str],
    systems: list[System],
    autograd_inputs: list[dict[str, torch.Tensor]],
    backward_calls: _BackwardCalls,
) -> dict[str, TensorBlock]:
    """
    Compute the ``gradients`` of the per-system ``block`` with respect to the positions
    and/or strain of ``systems``, using autograd.

    The gradients are computed separately for each entry along the components and
    properties of ``block``, but simultaneously for all samples, since each system has
    a single sample and the different systems are independent.
    """
    values = block.values
    if not isinstance(values, torch.Tensor):
        raise TypeError(
            "outputs of TorchModel must contain torch.Tensor to compute gradients "
            f"with autograd, got {type(values)}"
        )
    device = values.device

    sample_systems = block.samples.column("system")
    # Python integers, to index the lists of systems and gradients
    system_ids = sample_systems.tolist()
    n_samples = values.shape[0]
    # shape of the components and properties, shared with the gradients
    values_shape = values.shape[1:]
    flat_values = values.reshape(n_samples, -1)

    # inputs for autograd, for all the systems
    positions = []
    if "positions" in gradients:
        positions = [system_inputs["positions"] for system_inputs in autograd_inputs]

    strain = []
    if "strain" in gradients:
        strain = [system_inputs["strain"] for system_inputs in autograd_inputs]

    # a single backward call computes the gradients w.r.t. both
    inputs = positions + strain

    # all_grads[i][column] is the gradient of `flat_values[:, column]` w.r.t. inputs[i]
    all_grads = [[] for _ in inputs]
    for column in range(flat_values.shape[1]):
        if values.requires_grad:
            grads = torch.autograd.grad(
                flat_values[:, column].sum(),
                inputs,
                retain_graph=backward_calls.retain_graph(),
                allow_unused=True,
                materialize_grads=True,
            )
        else:
            grads = [torch.zeros_like(input) for input in inputs]

        for i, grad in enumerate(grads):
            all_grads[i].append(grad.detach())

    # stack the different components & properties as the last dimensions
    all_grads = [
        torch.stack(grads, dim=-1).reshape(*grads[0].shape, *values_shape)
        if len(grads) != 0
        else torch.zeros(
            (*input.shape, *values_shape), dtype=values.dtype, device=device
        )
        for grads, input in zip(all_grads, inputs, strict=True)
    ]

    positions_grads = all_grads[: len(positions)]
    strain_grads = all_grads[len(positions) :]

    results = {}
    if "positions" in gradients:
        # one gradient sample for each atom in each sample's system
        n_atoms = torch.tensor(
            [len(systems[system_id]) for system_id in system_ids],
            dtype=torch.int32,
            device=device,
        )
        first_atom = torch.cumsum(n_atoms, dim=0, dtype=torch.int32) - n_atoms
        all_atoms = torch.arange(int(n_atoms.sum()), dtype=torch.int32, device=device)
        sample_ids = torch.arange(n_samples, dtype=torch.int32, device=device)
        grad_samples = torch.stack(
            [
                torch.repeat_interleave(sample_ids, n_atoms),
                torch.repeat_interleave(sample_systems, n_atoms),
                all_atoms - torch.repeat_interleave(first_atom, n_atoms),
            ],
            dim=1,
        )

        grad_values = [positions_grads[system_id] for system_id in system_ids]
        if len(grad_values) == 0:
            grad_values = torch.zeros(
                (0, 3, *values_shape), dtype=values.dtype, device=device
            )
        else:
            grad_values = torch.concatenate(grad_values)

        xyz = _labels_range("xyz", 3, device=device)
        results["positions"] = TensorBlock(
            values=grad_values,
            samples=Labels(
                ["sample", "system", "atom"], grad_samples, assume_unique=True
            ),
            components=[xyz] + block.components,
            properties=block.properties,
        )

    if "strain" in gradients:
        grad_values = [strain_grads[system_id] for system_id in system_ids]
        if len(grad_values) == 0:
            grad_values = torch.zeros(
                (0, 3, 3, *values_shape), dtype=values.dtype, device=values.device
            )
        else:
            grad_values = torch.stack(grad_values)

        xyz_1 = _labels_range("xyz_1", 3, device=device)
        xyz_2 = _labels_range("xyz_2", 3, device=device)
        results["strain"] = TensorBlock(
            values=grad_values,
            samples=_labels_range("sample", n_samples, device=device),
            components=[xyz_1, xyz_2] + block.components,
            properties=block.properties,
        )

    return results


def _labels_range(name: str, size: int, device: torch.device) -> Labels:
    return Labels(
        [name],
        torch.arange(size, dtype=torch.int32, device=device).reshape(-1, 1),
        assume_unique=True,
    )
