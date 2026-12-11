import pytest
import torch

import metatomic_torch as mta

from .._tests_utils import torchscript_warning


def test_pick_device_basic():
    # basic call should return a non-empty string describing a device
    res = mta.pick_device(["cpu", "cuda", "mps"], None)
    assert isinstance(res, str)
    assert len(res) > 0
    # sanity: in typical environments we'll at least see "cpu" somewhere
    assert "cpu" == res or "cuda" == res or "mps" == res


def test_pick_device_requested_if_available():
    # if CUDA is available, requesting it should yield a cuda device string
    if torch.cuda.is_available():
        res = mta.pick_device(["cpu", "cuda"], "cuda")
        assert isinstance(res, str)
        assert "cuda" == res
    # if MPS is available, requesting it should yield an mps device string
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        res = mta.pick_device(["cpu", "mps"], "mps")
        assert isinstance(res, str)
        assert "mps" == res


def test_pick_device_ignores_unrecognized_and_warns(capfd):
    # Ensure unrecognized device names are ignored and a warning is emitted
    message = "ignoring unknown device 'fooo' from `model_devices`"
    with torchscript_warning(capfd, match=message, category=UserWarning):
        res = mta.pick_device(["cpu", "fooo"], None)

    assert isinstance(res, str)
    # should pick cpu (ignore "fooo")
    assert "cpu" == res


def test_pick_device_error_on_unavailable_requested():
    # If a device is explicitly requested but isn't available/declared,
    # the python wrapper is expected to raise a RuntimeError (propagated from C++).
    only_cuda = ["cuda"]
    if not torch.cuda.is_available():
        message = (
            "pick_device failed: failed to find a valid device. None of the "
            "model-supported devices are available."
        )
        with pytest.raises(RuntimeError, match=message):
            mta.pick_device(only_cuda, "cuda")
    else:
        # If CUDA is available, requesting a non-present device should raise
        message = (
            "pick_device failed: failed to find requested device \\(cuda\\): "
            "it is either not supported by this model or not available on this machine"
        )
        with pytest.raises(RuntimeError, match=message):
            mta.pick_device(["cpu"], "cuda")


def test_pick_device_indexed():
    # Test that indexed device strings like "cpu:0" or "cuda:1" are accepted
    # and preserved.
    res = mta.pick_device(["cpu", "cuda"], "cpu:0")
    assert res == "cpu:0"

    if torch.cuda.is_available():
        res = mta.pick_device(["cpu", "cuda"], "cuda:0")
        assert res == "cuda:0"

    message = "pick_device failed: invalid device string: cpu:invalid"
    with pytest.raises(RuntimeError, match=message):
        mta.pick_device(["cpu"], "cpu:invalid")
