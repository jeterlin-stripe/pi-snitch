import numpy as np

from dashcam.plate import consensus, normalize
from tools.car_review import bursts, lamps


def test_numeric_suffix():
    assert normalize("abcoi23") == normalize("ABC-O123") == "ABC-0123"
    assert normalize("ABC-0123") == "ABC-0123"
    for raw in (
        "AB-1234",
        "A8C1234",
        "ABC-0000",
        "ABC123",
        "ABC-12O3X",
        "1234-AB",
        "AB-C1234",
    ):
        assert normalize(raw) is None


def test_vote_once_and_abstain():
    reading = "ABC1234"
    assert consensus([(1, reading)] * 5) == (None, {"ABC-1234": 1})
    rows = [(i, reading) for i in range(3)]
    assert consensus(rows)[0] == "ABC-1234"
    assert consensus(rows + [(1, "ABC1235")])[0] is None
    assert consensus(rows + [(i, "ABC1235") for i in range(3, 6)])[0] is None


def test_amber():
    car = np.zeros((100, 200, 3), np.uint8)
    car[30:50, 20:40] = (0, 150, 255)
    car[30:50, 150:170] = (0, 0, 255)
    left, right = lamps(car)
    assert left[1] > 0.02 and right[1] == 0
    assert bursts([(0, 0.03), (0.1, 0), (0.2, 0.03), (0.5, 0.03)]) == []
    assert bursts(
        [(0, 0.03), (0.1, 0.03), (0.2, 0.05), (0.3, 0), (0.4, 0.03), (0.5, 0.03)]
    ) == [0, 0.4]
