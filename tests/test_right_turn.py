import numpy as np

from dashcam.right_turn import assess, left_divider, relative_motion, right_mark


def samples():
    return [
        {
            "t": i / 10,
            "mark": [0, 0, 0, 0, 0.9, 0.3] if i < 6 else None,
            "edge": [0, 0, 0, 0, 1.4, 0.8],
            "flow": [0.07, 0.01] if i >= 8 else None,
        }
        for i in range(14)
    ]


def test_markings_are_not_proof_of_lane_use():
    result = assess(samples())
    assert result["paired"] == [0, 0.5]
    assert result["motion"] == [0.8, 1.3]
    assert "Unresolved" in result["status"]


def test_camera_pan_and_left_motion():
    for flow in ([0.07, 0.07], [-0.07, 0]):
        rows = samples()
        for row in rows:
            row["flow"] = flow
        assert "motion" not in assess(rows)


def test_do_not_link_across_tracking_gap():
    rows = samples()
    assert "marking" not in assess(rows[:6] + rows[8:])
    assert "motion" not in assess(rows[:11] + rows[12:])


def test_broad_paint_and_colored_surface():
    box = (80, 20, 180, 120)
    for color, width in (((200, 200, 200), 26), ((70, 220, 240), 10)):
        im = np.full((300, 600, 3), 50, np.uint8)
        im[120:, 205 : 205 + width] = color
        assert right_mark(im, box) is None


def test_ignore_pavement_object_right_of_cyan():
    box = (80, 20, 180, 120)
    im = np.full((300, 600, 3), 50, np.uint8)
    im[120:, 205:215] = 200
    mark = right_mark(im, box)
    assert mark is not None
    assert left_divider(im, box, mark) is None
    for j in range(90):
        im[120 + j, 330 + j : 340 + j] = 200
    assert left_divider(im, box, mark) is None
    for j in range(110):
        x = 115 - j // 2
        im[120 + j, x - 5 : x + 5] = 200
    line = left_divider(im, box, mark)
    assert line is not None
    assert line[2] < line[0] < mark[0]
    assert abs(line[4] - 0.95) < 0.03
    assert abs(line[5] + 0.5) < 0.03


def test_blank_background():
    frame = np.zeros((300, 600), np.uint8)
    assert relative_motion(frame, frame, (0, 0, 60, 60), (40, 0, 100, 60)) is None


def continuous_entry():
    rows = []
    for i, (shift, width) in enumerate(
        [(2.0, 1.4)] * 5 + [(x, 1.4) for x in (1.8, 1.6, 1.4, 1.2, 1.0, 0.8, 0.7)]
    ):
        rows.append(
            {
                "t": i / 10,
                "box": [100, 30, 200, 100],
                "flow": [0.06, 0] if i >= 4 else None,
                "mark": [0, 110, 0, 200, shift, 0.4],
                "edge": [0, 120, 0, 200, width, -0.5],
            }
        )
    return rows


def test_continuous_box_entry():
    assert assess(continuous_entry())["candidate"]


def test_intermittent_paint_is_not_a_crossing():
    rows = continuous_entry()
    rows[7]["edge"] = None
    assert not assess(rows)["candidate"]


def test_already_in_outer_lane_and_overlap():
    from dashcam.right_turn import position

    rows = continuous_entry()
    for row in rows[:5]:
        row["mark"][4] = 0.6
        row["edge"][4] = 1.25
    assert position(rows[0])["state"] == "between"
    assert not assess(rows)["candidate"]
    rows = continuous_entry()
    rows[4]["mark"][4] = 1.2
    point = position(rows[4])
    assert point["state"] == "overlap" and point["offset"] > 0
    assert not assess(rows)["candidate"]


def test_first_sustained_movement_precedes_longer_run():
    rows = continuous_entry()
    rows[8]["flow"] = None
    for i in range(12, 21):
        rows.append({**rows[-1], "t": i / 10})
    result = assess(rows)
    assert result["motion_runs"] == [[0.4, 0.7], [0.9, 2.0]]
    assert not result["candidate"]


def test_wide_search_reaches_adjacent_boundary():
    im = np.full((320, 680, 3), 50, np.uint8)
    box = (100, 20, 200, 120)
    for j in range(120):
        x = 350 + j // 2
        im[120 + j, x - 5 : x + 5] = 200
        x = 210 - j // 2
        im[120 + j, x - 5 : x + 5] = 200
    mark = right_mark(im, box)
    assert mark is not None
    assert abs(mark[4] - 2) < 0.05
    divider = left_divider(im, box, mark)
    assert divider is not None
    assert abs(divider[4] - 1.4) < 0.05
