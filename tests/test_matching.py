import numpy as np
import pytest

pytest.importorskip("cv2")

from superpoint_open.matching import mutual_nearest_matches


@pytest.mark.parametrize(
    ("first", "second"),
    [
        (np.zeros(2), np.zeros((1, 2))),
        (np.zeros((1, 2)), np.zeros((1, 1, 2))),
        (np.zeros((1, 2)), np.zeros((1, 3))),
        (np.array([[np.nan, 0.0]]), np.zeros((1, 2))),
        (np.zeros((1, 2)), np.array([[0.0, np.inf]])),
        (np.empty((1, 0)), np.empty((1, 0))),
    ],
    ids=["first-1d", "second-3d", "width-mismatch", "nan", "infinity", "zero-width"],
)
def test_invalid_descriptor_shapes_and_values(first, second):
    with pytest.raises(ValueError, match="finite.*same positive D"):
        mutual_nearest_matches(first, second)


@pytest.mark.parametrize("invalid", [np.array([["invalid"]]), np.array([[object()]])])
def test_nonnumeric_descriptors(invalid):
    with pytest.raises(ValueError, match="convertible to float32"):
        mutual_nearest_matches(np.zeros((1, 1)), invalid)


def test_matches_keep_query_order_and_aligned_distances():
    first = np.array([[0, 0], [10, 0], [20, 0], [22, 0]], dtype=np.float32)
    second = np.array([[20, 2], [0, 1], [10, 3]], dtype=np.float32)

    indices, distances = mutual_nearest_matches(first, second)

    np.testing.assert_array_equal(indices, [[0, 1], [1, 2], [2, 0]])
    np.testing.assert_array_equal(distances, [1, 3, 2])
    assert indices.dtype == np.int64
    assert distances.dtype == np.float32


@pytest.mark.parametrize(("first_count", "second_count"), [(0, 1), (1, 0), (0, 0)])
def test_empty_descriptor_sets(first_count, second_count):
    indices, distances = mutual_nearest_matches(
        np.zeros((first_count, 2)), np.zeros((second_count, 2))
    )

    assert indices.shape == (0, 2)
    assert distances.shape == (0,)
    assert indices.dtype == np.int64
    assert distances.dtype == np.float32
