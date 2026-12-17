"""
Integration of :py:func:`metatomic.execute_model` with torch's autograd.

The model is executed through the C API, which does not know about autograd. Instead,
we request the gradients of the outputs with respect to positions and strain from the
model, and use them to compute the vector-Jacobian products in the backward pass.

This module is only imported when torch is available.
"""

import torch
from metatensor import TensorBlock, TensorMap
from torch.autograd.function import once_differentiable

from .._quantity import Quantity
from .._system import System
from ._base import BaseModel


class AutogradRequests:
    """
    Integrate the execution of a model with autograd, so that gradients can flow back
    from the outputs to the positions and cell of the systems.

    The model is asked for the gradients with respect to positions (and strain, if any
    cell requires gradients) in addition to the ones requested by the user. These
    additional gradients are only used in the backward pass, and are not part of the
    outputs returned by :py:meth:`register`.
    """

    def __init__(
        self,
        model: BaseModel,
        systems: list[System],
        requested_outputs: list[Quantity],
    ):
        self.systems = systems
        self.requested_outputs = requested_outputs

        # computing the gradients w.r.t. the cell needs both the positions and
        # strain gradients, see `_ExecuteModelAutograd.backward`
        self.needed = ["positions"]
        if any(system.cell.requires_grad for system in systems):
            self.needed.append("strain")

        # The cell gradients are only well defined if the periodic cell vectors are
        # linearly independent (see `_ExecuteModelAutograd.backward`). The cell
        # vectors along non-periodic directions are always zero, this is checked
        # when creating the systems.
        for system_i, system in enumerate(systems):
            if not system.cell.requires_grad:
                continue

            periodic_cell = system.cell.detach()[torch.as_tensor(system.pbc)]
            if torch.linalg.matrix_rank(periodic_cell) < len(periodic_cell):
                raise ValueError(
                    f"the cell of system {system_i} is invalid: the cell vectors "
                    "along periodic directions must be linearly independent to "
                    "compute gradients with respect to the cell"
                )

        capabilities = model.capabilities()

        #: outputs to request from the model, including the gradients needed for
        #: the backward pass
        self.inner_outputs = []
        for request in requested_outputs:
            available = []
            for output in capabilities.outputs:
                if (
                    output.name == request.name
                    and output.sample_kind == request.sample_kind
                ):
                    available = output.gradients
                    break

            missing = [g for g in self.needed if g not in available]
            if len(missing) != 0:
                raise ValueError(
                    f"the model can not compute the gradients of '{request.name}' "
                    f"with respect to {' and '.join(missing)}, which are required "
                    "when positions and/or cell of the systems have "
                    "`requires_grad=True`."
                )

            gradients = list(request.gradients)
            gradients += [g for g in self.needed if g not in gradients]
            self.inner_outputs.append(
                Quantity(
                    name=request.name,
                    unit=request.unit,
                    sample_kind=request.sample_kind,
                    description=request.description,
                    gradients=gradients,
                )
            )

    def register(self, outputs: list[TensorMap]) -> list[TensorMap]:
        """
        Register the ``outputs`` computed by the model for :py:attr:`inner_outputs`
        with autograd, and remove the gradients the user did not request.
        """
        blocks = [block for output in outputs for block in output.blocks()]

        if len(blocks) == 0:
            return outputs

        values = _ExecuteModelAutograd.apply(
            _BackwardData(self.systems, blocks, self.needed),
            *[system.positions for system in self.systems],
            *[system.cell for system in self.systems],
        )
        values = iter(values)

        results = []
        for request, output in zip(self.requested_outputs, outputs, strict=True):
            new_blocks = []
            for block in output.blocks():
                new_block = TensorBlock(
                    values=next(values),
                    samples=block.samples,
                    components=block.components,
                    properties=block.properties,
                )

                # only keep the gradients the user asked for
                for parameter in request.gradients:
                    gradient = block.gradient(parameter)
                    new_block.add_gradient(
                        parameter,
                        TensorBlock(
                            values=gradient.values,
                            samples=gradient.samples,
                            components=gradient.components,
                            properties=gradient.properties,
                        ),
                    )
                new_blocks.append(new_block)

            results.append(TensorMap(output.keys, new_blocks))

        return results


class _BackwardData:
    """Data from the forward pass used by ``_ExecuteModelAutograd.backward``"""

    def __init__(self, systems: list[System], blocks: list[TensorBlock], needed):
        device = systems[0].positions.device

        self.n_atoms = [len(system) for system in systems]
        self.positions = [system.positions.detach() for system in systems]
        self.cells = [system.cell.detach() for system in systems]

        self.values = []
        # for each block, the samples and values of the positions gradients
        self.positions_gradients = []
        # for each block, the samples, systems, and values of the strain gradients
        self.strain_gradients = []
        for block in blocks:
            self.values.append(block.values)

            gradient = block.gradient("positions")
            samples = torch.as_tensor(gradient.samples.values).to(device, torch.int64)
            self.positions_gradients.append((samples, gradient.values))

            if "strain" in needed:
                gradient = block.gradient("strain")
                samples = torch.as_tensor(gradient.samples.column("sample"))
                samples = samples.to(device, torch.int64)
                block_systems = torch.as_tensor(block.samples.column("system"))
                block_systems = block_systems.to(device, torch.int64)
                self.strain_gradients.append(
                    (samples, block_systems[samples], gradient.values)
                )


class _ExecuteModelAutograd(torch.autograd.Function):
    """
    Register the values of the blocks computed by the model with autograd, as
    functions of the positions and cells of all systems.
    """

    @staticmethod
    def forward(ctx, data: _BackwardData, *inputs):
        # WARNING: we are not using `torch.autograd.Function` in the usual way here.
        # The values were already computed by the model, and we return them directly.
        # This still causes torch to register the right function for `backward`.
        values = tuple(data.values)
        # the values are not needed for backward, and keeping them in `ctx` would
        # create a reference cycle between them and their `grad_fn`
        data.values = None

        ctx.data = data
        ctx.set_materialize_grads(False)
        return values

    @staticmethod
    @once_differentiable
    def backward(ctx, *values_grad):
        data: _BackwardData = ctx.data
        n_systems = len(data.n_atoms)
        dtype = data.positions[0].dtype
        device = data.positions[0].device

        first_atom = torch.tensor(
            [0] + data.n_atoms[:-1], dtype=torch.int64, device=device
        ).cumsum(0)

        # gradients w.r.t. the positions of all systems, at fixed cell
        positions_grad = torch.zeros((sum(data.n_atoms), 3), dtype=dtype, device=device)
        # gradients w.r.t. the strain of each system
        strain_grad = torch.zeros((n_systems, 3, 3), dtype=dtype, device=device)

        for i, grad in enumerate(values_grad):
            if grad is None:
                continue

            samples, gradient = data.positions_gradients[i]
            # contract the gradient over the components and properties of the values
            grad_samples = grad[samples[:, 0]].unsqueeze(1)
            contribution = (grad_samples * gradient).reshape(len(samples), 3, -1)
            atoms = first_atom[samples[:, 1]] + samples[:, 2]
            positions_grad.index_add_(0, atoms, contribution.sum(-1).to(dtype))

            if len(data.strain_gradients) != 0:
                samples, systems, gradient = data.strain_gradients[i]
                grad_samples = grad[samples].unsqueeze(1).unsqueeze(1)
                contribution = (grad_samples * gradient).reshape(len(samples), 3, 3, -1)
                strain_grad.index_add_(0, systems, contribution.sum(-1).to(dtype))

        positions_grads = list(torch.split(positions_grad, data.n_atoms))

        cells_grads = []
        for system_i in range(n_systems):
            if not ctx.needs_input_grad[1 + n_systems + system_i]:
                cells_grads.append(None)
                continue

            # With the strain ε applied as r → r (1 + ε) and H → H (1 + ε), the strain
            # gradient is σ = Rᵀ ∂E/∂R + Hᵀ ∂E/∂H, which we solve for ∂E/∂H.
            #
            # We use a pseudo-inverse since H is singular for systems that are not
            # periodic in all directions: the rows of H along non-periodic directions
            # are zero, and so are the corresponding columns of Hᵀ. The periodic rows
            # are linearly independent (this is checked in `AutogradRequests`), so the
            # pseudo-inverse gives the exact solution on the periodic rows, and zero on
            # the non-periodic ones. This is the expected result, since the energy does
            # not depend on the cell vectors along non-periodic directions. For fully
            # periodic systems, this is the same as the inverse.
            cell = data.cells[system_i]
            positions = data.positions[system_i]
            rhs = strain_grad[system_i] - positions.T @ positions_grads[system_i]
            cells_grads.append(torch.linalg.pinv(cell.T) @ rhs)

        for system_i in range(n_systems):
            if not ctx.needs_input_grad[1 + system_i]:
                positions_grads[system_i] = None

        return None, *positions_grads, *cells_grads
