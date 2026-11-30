import os
import re

import pytest
import torch


def _can_use_mps_backend():
    return (
        # Github Actions M1 runners don't have a GPU accessible
        os.environ.get("GITHUB_ACTIONS") is None
        and hasattr(torch.backends, "mps")
        and torch.backends.mps.is_built()
        and torch.backends.mps.is_available()
    )


ALL_DEVICE_DTYPE = [("cpu", "float64"), ("cpu", "float32")]
if torch.cuda.is_available():
    ALL_DEVICE_DTYPE.append(("cuda", "float64"))
    ALL_DEVICE_DTYPE.append(("cuda", "float32"))

if _can_use_mps_backend():
    ALL_DEVICE_DTYPE.append(("mps", "float32"))


STR_TO_DTYPE = {
    "float32": torch.float32,
    "float64": torch.float64,
}


# Since torch 2.15 (https://github.com/pytorch/pytorch/pull/193451), warnings emitted
# from C++ by operators called through `torch.ops` are translated to Python warnings
# instead of being printed to stderr. Warnings emitted from TorchBind classes and
# methods are still printed to stderr.
TORCH_OPS_PYTHON_WARNINGS = tuple(map(int, torch.__version__.split(".")[:2])) >= (2, 15)


class torchscript_warning:
    """
    Check that a warning emitted from C++ (with ``TORCH_WARN`` and friends) is raised
    inside this block.

    With ``printed=True``, the warning is expected to be printed to stderr. With
    ``printed=False`` and a ``category``, the warning is expected to be translated to a
    Python warning of this category with torch >= 2.15, and to be printed to stderr
    with older versions of torch.
    """

    def __init__(self, capfd, match, printed=None, category=None):
        if printed is None and category is None:
            raise ValueError("either `printed` or `category` must be given")

        printed = bool(printed)
        if printed == (category is not None):
            raise ValueError("either `printed` or `category` must be given")

        self.capfd = capfd
        self.match = match

        if category is not None and TORCH_OPS_PYTHON_WARNINGS:
            self._warns = pytest.warns(category, match=match)
        else:
            self._warns = None

    def __enter__(self):
        if self._warns is not None:
            return self._warns.__enter__()

        out, err = self.capfd.readouterr()
        if out != "":
            pytest.fail(
                "Expected no output to stdout before torchscript_warning block, "
                f"got:\n'{out}'"
            )

        if err != "":
            pytest.fail(
                "Expected no output to stderr before torchscript_warning block, "
                f"got:\n'{err}'"
            )

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self._warns is not None:
            return self._warns.__exit__(exc_type, exc_val, exc_tb)

        out, err = self.capfd.readouterr()

        if out != "":
            pytest.fail(
                "Expected no output to stdout in torchscript_warning block, "
                f"got:\n'{out}'"
            )

        if re.search(self.match, err) is None:
            pytest.fail(
                "Expected output to stderr matching "
                f"'{self.match}' in torchscript_warning block, got:\n'{err}'"
            )
