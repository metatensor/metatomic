"""
Conversions between metatensor (core) and metatensor.torch, without copying any data.
``mts_module`` is the module to convert to, either ``metatensor`` or
``metatensor.torch``.
"""

import ctypes

import metatensor as mts
import metatensor.torch  # noqa: F401  (makes `mts.torch` available)
from metatensor._c_api import mts_labels_t


def convert_labels(labels, mts_module, device):
    ptr = labels.release()
    if mts_module is mts.torch:
        ptr = ctypes.cast(ptr, ctypes.c_void_p).value
    else:
        ptr = ctypes.cast(ptr, ctypes.POINTER(mts_labels_t))

    labels = mts_module.Labels.unsafe_from_ptr(ptr, array_backend="torch")
    return labels.to(device=device)


def convert_block(block, mts_module):
    # The two bindings read each other's arrays through DLPack, which does not keep the
    # autograd graph, so blocks are re-created around the same values instead of sharing
    # the C objects.
    device = block.values.device
    result = mts_module.TensorBlock(
        values=block.values,
        samples=convert_labels(block.samples, mts_module, device),
        components=[convert_labels(c, mts_module, device) for c in block.components],
        properties=convert_labels(block.properties, mts_module, device),
    )
    for parameter, gradient in block.gradients():
        result.add_gradient(parameter, convert_block(gradient, mts_module))
    return result


def convert_tensor(tensor, mts_module):
    blocks = [convert_block(block, mts_module) for block in tensor.blocks()]
    device = blocks[0].values.device if blocks else tensor.device
    keys = convert_labels(tensor.keys, mts_module, device)
    return mts_module.TensorMap(keys, blocks)
