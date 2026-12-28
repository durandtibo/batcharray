from __future__ import annotations

import numpy as np
import pytest
from coola.equality import objects_are_equal

import batcharray.array as ba
import batcharray.nested as bn

##########################################################
#     Tests nested functions against array functions     #
##########################################################


@pytest.fixture
def data() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(0)
    return {"a": rng.integers(0, 10, size=(5, 3)), "b": rng.integers(0, 10, size=(5, 3, 2))}


def test_sum_along_batch(data: dict[str, np.ndarray]) -> None:
    assert objects_are_equal(
        bn.sum_along_batch(data), {key: ba.sum_along_batch(arr) for key, arr in data.items()}
    )


def test_cumsum_along_seq(data: dict[str, np.ndarray]) -> None:
    assert objects_are_equal(
        bn.cumsum_along_seq(data), {key: ba.cumsum_along_seq(arr) for key, arr in data.items()}
    )


def test_sort_along_seq(data: dict[str, np.ndarray]) -> None:
    assert objects_are_equal(
        bn.sort_along_seq(data), {key: ba.sort_along_seq(arr) for key, arr in data.items()}
    )


def test_slice_along_batch(data: dict[str, np.ndarray]) -> None:
    assert objects_are_equal(
        bn.slice_along_batch(data, start=1, stop=4),
        {key: ba.slice_along_batch(arr, start=1, stop=4) for key, arr in data.items()},
    )
