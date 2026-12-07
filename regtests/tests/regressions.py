"""Regression tests for models exported by previous versions of metatomic"""

import glob
import os
import sys

import metatensor
import numpy as np
import pytest

import metatomic


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

CASES = sorted(glob.glob(os.path.join(ROOT, "references", "*", "input.json")))
CASE_IDS = [os.path.basename(os.path.dirname(case)) for case in CASES]

sys.path.append(ROOT)

import metatomic_regtest  # noqa E401
from metatomic_regtest import engine  # noqa E401


# Models that LegacyModel refuses to load, in Python as well as in the metatomic-torch
# legacy plugin used by the engine, with the error it gives
LEGACY_MODEL_REFUSALS = {
    "pet-mad-dos-v1.0": "this model does not declare a length unit",
}

# metatomic-torch named the properties of these outputs after their deprecated name,
# LegacyModel names them after the current one
DEPRECATED_PROPERTIES = {"non_conservative_force": "non_conservative_forces"}


def _print_block_mismatches(prefix, block, expected_block, rtol, atol, max_elements):
    """
    Print the metadata and values of the first ``max_elements`` elements that are not
    close between ``block`` and ``expected_block``.
    """
    if block.samples != expected_block.samples:
        print(f"{prefix} samples differ")
        return

    if block.properties != expected_block.properties:
        print(f"{prefix} properties differ")
        return

    if block.components != expected_block.components:
        print(f"{prefix} components differ")
        return

    values = np.asarray(block.values)
    expected_values = np.asarray(expected_block.values).astype(values.dtype)
    if values.shape != expected_values.shape:
        print(f"{prefix} shape {values.shape} != expected {expected_values.shape}")
        return

    diff = np.abs(values - expected_values)
    not_close = diff > atol + rtol * np.abs(expected_values)
    n_failing = int(not_close.sum())
    if n_failing == 0:
        return

    print(
        f"{prefix} {n_failing}/{values.size} elements not close, "
        f"max abs diff={float(diff.max()) if diff.size > 0 else 0.0:.2g}"
    )

    for index in np.argwhere(not_close)[:max_elements]:
        index = index.tolist()
        sample = block.samples.entry(index[0]).print()
        components = [
            block.components[c].entry(i).print() for c, i in enumerate(index[1:-1])
        ]
        property = block.properties.entry(index[-1]).print()
        print(
            f"    sample={sample} components=[{', '.join(components)}] "
            f"property={property}: actual={float(values[tuple(index)]):g} "
            f"expected={float(expected_values[tuple(index)]):g} "
            f"diff={float(diff[tuple(index)]):.2g}"
        )


def _print_mismatches(name, actual, expected, rtol, atol, max_elements=5):
    """
    Debug helper: print the environment, and the first ``max_elements`` elements
    that are not close between ``actual`` and ``expected`` for each block and
    gradient.
    """
    print(f"\n===== mismatches for '{name}' (rtol={rtol:1.0e}, atol={atol:1.0e}) =====")
    if actual.keys != expected.keys:
        print(f"keys differ:\n  actual={actual.keys}\n  expected={expected.keys}")
        return

    for key, block in actual.items():
        expected_block = expected.block(key)
        _print_block_mismatches(
            f"key={key.print()}", block, expected_block, rtol, atol, max_elements
        )

        gradients = block.gradients_list()
        if set(gradients) != set(expected_block.gradients_list()):
            print(
                f"key={key.print()} gradients differ: {gradients} != "
                f"{expected_block.gradients_list()}"
            )
            continue

        for parameter in gradients:
            _print_block_mismatches(
                f"key={key.print()} gradient '{parameter}'",
                block.gradient(parameter),
                expected_block.gradient(parameter),
                rtol,
                atol,
                max_elements,
            )


@pytest.mark.parametrize("case", CASES, ids=CASE_IDS)
def test_regression(case):
    input = metatomic_regtest.load_input(case)

    message = LEGACY_MODEL_REFUSALS.get(os.path.basename(os.path.dirname(case)))
    if message is not None:
        with pytest.raises(metatomic.MetatomicError, match=message):
            engine.load_model(input.model)
        return

    model = engine.load_model(input.model)
    outputs = engine.run_model(model, input)
    expected = metatomic_regtest.load_expected(input)

    for name in input.outputs:
        reference = expected[name]
        deprecated = DEPRECATED_PROPERTIES.get(name)
        if reference.property_names == [deprecated]:
            reference = metatensor.rename_dimension(
                reference, "properties", deprecated, name
            )

        try:
            metatensor.allclose_raise(
                outputs[name],
                reference,
                rtol=input.outputs[name]["rtol"],
                atol=input.outputs[name]["atol"],
            )
        except Exception as e:
            _print_mismatches(
                name,
                outputs[name],
                reference,
                rtol=input.outputs[name]["rtol"],
                atol=input.outputs[name]["atol"],
            )
            raise AssertionError(
                f"Output '{name}' of model '{input.model}' changed in '{case}'"
            ) from e
