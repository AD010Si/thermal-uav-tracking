import itertools

import numpy as np
import pytest

from thermaltrack.tracking import ByteTrack, KalmanBoxFilter, Sort, linear_assignment
from thermaltrack.tracking.cmc import CameraMotion, warp_track
from thermaltrack.tracking.metrics import evaluate
from thermaltrack.tracking.synthetic import make_scene, run_tracker
from thermaltrack.tracking.track import Track, iou_matrix


def brute_force(cost):
    n, m = cost.shape
    if n <= m:
        return min(sum(cost[i, p[i]] for i in range(n)) for p in itertools.permutations(range(m), n))
    return brute_force(cost.T)


@pytest.mark.parametrize("shape", [(1, 1), (3, 3), (4, 6), (6, 4), (5, 5)])
def test_hungarian_matches_brute_force(shape):
    rng = np.random.default_rng(sum(shape))
    for _ in range(20):
        cost = rng.integers(0, 10, shape).astype(float)  # integers force many ties
        r, c = linear_assignment(cost)
        assert len(r) == min(shape) and len(set(r)) == len(r) and len(set(c)) == len(c)
        assert cost[r, c].sum() == pytest.approx(brute_force(cost))


def test_hungarian_matches_scipy_on_large_matrices():
    scipy_opt = pytest.importorskip("scipy.optimize")
    rng = np.random.default_rng(0)
    for shape in [(50, 50), (30, 70), (70, 30)]:
        cost = rng.random(shape)
        r, c = linear_assignment(cost)
        sr, sc = scipy_opt.linear_sum_assignment(cost)
        assert cost[r, c].sum() == pytest.approx(cost[sr, sc].sum())


def test_hungarian_empty():
    r, c = linear_assignment(np.zeros((0, 3)))
    assert len(r) == len(c) == 0


def test_iou():
    a = np.array([[0, 0, 10, 10]])
    b = np.array([[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]])
    assert iou_matrix(a, b) == pytest.approx(np.array([[1.0, 1 / 3, 0.0]]), abs=1e-6)


def test_kalman_learns_constant_velocity():
    kf = KalmanBoxFilter()
    mean, cov = kf.initiate([100, 100, 20, 20])
    for t in range(1, 30):
        mean, cov = kf.predict(mean, cov)
        mean, cov = kf.update(mean, cov, [100 + 3 * t, 100 - 2 * t, 20, 20])
    assert mean[4:6] == pytest.approx([3, -2], abs=0.1)
    pred, _ = kf.predict(mean, cov)
    assert pred[:2] == pytest.approx([100 + 3 * 30, 100 - 2 * 30], abs=0.5)


def moving_boxes(n_frames, score=0.9):
    """Two well-separated objects moving in straight lines."""
    for f in range(n_frames):
        yield np.array([[50 + 4 * f, 100, 70 + 4 * f, 120, score, 0],
                        [400 - 3 * f, 300, 430 - 3 * f, 320, score, 1]])


@pytest.mark.parametrize("make", [Sort, ByteTrack])
def test_tracker_keeps_identities(make):
    tracker = make()
    ids = [set(tracker.update(d)[:, 0].astype(int)) for d in moving_boxes(30)]
    assert ids[-1] and all(i <= ids[-1] for i in ids if i)  # no new IDs after start-up
    assert len(set().union(*ids)) == 2


def test_bytetrack_follows_low_score_boxes():
    tracker = ByteTrack()
    frames = list(moving_boxes(20))
    for f in frames[:10]:
        tracker.update(f)
    for f in frames[10:15]:  # object 1 fades to a low score (occlusion, thermal crossover)
        f = f.copy()
        f[0, 4] = 0.3
        out = tracker.update(f)
        assert len(out) == 2, "a low-score box should still extend its track"
    out = tracker.update(frames[15])
    assert sorted(out[:, 0].astype(int)) == [1, 2]


def test_bytetrack_does_not_start_tracks_from_low_scores():
    tracker = ByteTrack()
    for f in range(10):
        out = tracker.update(np.array([[10, 10, 20, 20, 0.3, 0]]))
    assert len(out) == 0


def test_warp_track_moves_the_box():
    kf = KalmanBoxFilter()
    t = Track(1, np.array([100, 100, 120, 110, 0.9, 0]), 1, kf)
    warp_track(t, np.array([[1.0, 0, 7], [0, 1.0, -3]]))
    assert t.xyxy == pytest.approx([107, 97, 127, 107])


def test_camera_motion_recovers_a_shift():
    cv2 = pytest.importorskip("cv2")
    rng = np.random.default_rng(0)
    img = cv2.GaussianBlur((rng.random((256, 320)) * 255).astype(np.uint8), (5, 5), 0)
    shifted = cv2.warpAffine(img, np.float32([[1, 0, 6], [0, 1, -4]]), (320, 256), borderMode=cv2.BORDER_REFLECT)
    est = CameraMotion()
    est(img)
    A = est(shifted)
    assert A[:, 2] == pytest.approx([6, -4], abs=0.3)


def test_metrics_perfect_and_swapped():
    gt = np.array([[f, i, 10 * i * 5, 0, 10 * i * 5 + 20, 20] for f in range(1, 11) for i in (1, 2)], float)
    perfect = evaluate(gt, gt)
    assert perfect["MOTA"] == 1 and perfect["IDF1"] == pytest.approx(1) and perfect["IDSW"] == 0
    swapped = gt.copy()
    swapped[swapped[:, 0] > 5, 1] = 3 - swapped[swapped[:, 0] > 5, 1]  # IDs exchange halfway
    r = evaluate(gt, swapped)
    assert r["IDSW"] == 2 and r["FP"] == 0 and r["FN"] == 0
    assert r["IDF1"] == pytest.approx(0.5)


def test_cmc_helps_on_jumpy_synthetic_scene():
    gt, dets, warps = make_scene(n_frames=150, seed=3, jerk_prob=0.1)
    plain = evaluate(gt, run_tracker(ByteTrack(), dets, 150)[:, :6])
    cmc = evaluate(gt, run_tracker(ByteTrack(), dets, 150, warps)[:, :6])
    assert cmc["IDF1"] > plain["IDF1"] and cmc["IDSW"] < plain["IDSW"]
