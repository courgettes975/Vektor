import math

import cv2
import numpy as np

from vektor.geometry.bezier import fit_polyline
from vektor.geometry.recognize import fit_circle, fit_line, recognize_chain
from vektor.geometry.simplify import eps_from_percent, rdp, visvalingam
from vektor.geometry.skeleton import thin, trace_skeleton


def circle_pts(cx, cy, r, n=400, noise=0.0, seed=0):
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    p = np.c_[cx + r * np.cos(t), cy + r * np.sin(t)]
    if noise:
        p = p + np.random.default_rng(seed).normal(0, noise, p.shape)
    return p


def test_rdp_keeps_corners_and_removes_collinear():
    pts = np.array([[0, 0], [1, 0.01], [2, 0], [3, 0], [3, 3]], float)
    out = rdp(pts, 0.1)
    assert len(out) == 3 and (out[0] == pts[0]).all() and (out[-1] == pts[-1]).all()


def test_rdp_closed_square():
    sq = np.array([[0, 0], [10, 0], [10, 10], [0, 10]], float)
    dense = np.vstack([np.linspace(sq[i], sq[(i + 1) % 4], 50, endpoint=False) for i in range(4)])
    assert len(rdp(dense, 0.2, closed=True)) == 4


def test_visvalingam_reduces_but_keeps_shape():
    c = circle_pts(0, 0, 50, 500)
    out = visvalingam(c, 0.5, closed=True)
    assert 8 < len(out) < len(c)
    assert max(abs(math.hypot(*p) - 50) for p in out) < 0.5


def test_simplification_scale_monotonic():
    vals = [eps_from_percent(p, 1000) for p in (0, 25, 50, 75, 100)]
    assert vals == sorted(vals) and vals[0] < 0.3


def test_bezier_fit_error_bound_and_node_reduction():
    c = circle_pts(100, 100, 60, 2000)
    sp = fit_polyline(c, True, 0.5)
    assert len(sp.nodes) < 20
    flat = np.array(sp.flatten(0.05))
    dist = np.abs(np.hypot(flat[:, 0] - 100, flat[:, 1] - 100) - 60)
    assert dist.max() < 0.8


def test_bezier_keeps_square_corners():
    sq = np.array([[0, 0], [100, 0], [100, 100], [0, 100]], float)
    dense = np.vstack([np.linspace(sq[i], sq[(i + 1) % 4], 100, endpoint=False) for i in range(4)])
    sp = fit_polyline(dense, True, 0.5)
    assert len(sp.nodes) == 4 and all(n.node_type == "corner" for n in sp.nodes)


def test_fit_circle_and_line_accuracy():
    cx, cy, r, dev = fit_circle(circle_pts(30, 40, 25, 300, noise=0.1))
    assert abs(cx - 30) < 0.1 and abs(cy - 40) < 0.1 and abs(r - 25) < 0.1
    pts = np.c_[np.linspace(0, 100, 100), np.linspace(0, 50, 100)]
    c, d, dev = fit_line(pts)
    assert dev < 1e-6 and abs(abs(d[0]) - 100 / math.hypot(100, 50)) < 1e-6


def test_recognize_circle():
    rec = recognize_chain(circle_pts(50, 60, 30, 400, noise=0.2), True, 1.0)
    assert rec.kind == "circle" and abs(rec.circle[2] - 30) < 0.3


def test_recognize_ellipse():
    t = np.linspace(0, 2 * np.pi, 400, endpoint=False)
    p = np.c_[100 + 60 * np.cos(t), 80 + 30 * np.sin(t)]
    rec = recognize_chain(p, True, 1.0)
    assert rec.kind == "ellipse"
    (cx, cy), rx, ry, rot = rec.ellipse
    assert abs(rx - 60) < 0.5 and abs(ry - 30) < 0.5


def test_recognize_rectangle_is_four_lines():
    sq = np.array([[0, 0], [100, 0], [100, 60], [0, 60]], float)
    dense = np.vstack([np.linspace(sq[i], sq[(i + 1) % 4], 100, endpoint=False) for i in range(4)])
    rec = recognize_chain(dense, True, 1.0)
    assert [p.kind for p in rec.prims] == ["line"] * 4


def test_recognize_open_arc():
    t = np.radians(np.linspace(10, 130, 200))
    p = np.c_[50 + 40 * np.cos(t), 50 + 40 * np.sin(t)]
    rec = recognize_chain(p, False, 0.5)
    assert len(rec.prims) == 1 and rec.prims[0].kind == "arc"
    assert abs(rec.prims[0].r - 40) < 0.2 and abs(abs(rec.prims[0].sweep) - 120) < 1.5


def test_rounded_rectangle_gives_lines_and_arcs():
    R, W, H = 15, 100, 60

    def arc(cx, cy, a0):
        return [(cx + R * math.cos(math.radians(a0 + k * 3)), cy + R * math.sin(math.radians(a0 + k * 3))) for k in range(30)]

    pts = [(x, 0) for x in np.arange(R, W - R, 1.0)] + arc(W - R, R, -90)
    pts += [(W, y) for y in np.arange(R, H - R, 1.0)] + arc(W - R, H - R, 0)
    pts += [(x, H) for x in np.arange(W - R, R, -1.0)] + arc(R, H - R, 90)
    pts += [(0, y) for y in np.arange(H - R, R, -1.0)] + arc(R, R, 180)
    rec = recognize_chain(np.array(pts), True, 1.0)
    kinds = [p.kind for p in rec.prims]
    assert kinds.count("arc") == 4 and kinds.count("line") == 4


def test_skeleton_loop_and_line():
    img = np.zeros((200, 300), np.uint8)
    cv2.circle(img, (100, 100), 60, 255, 4)
    cv2.line(img, (20, 20), (280, 30), 255, 3)
    chains = trace_skeleton(thin(img > 0), 6)
    assert sum(c.closed for c in chains) == 1 and sum(not c.closed for c in chains) == 1
    loop = next(c for c in chains if c.closed)
    r = np.hypot(loop.pts[:, 0] - 100, loop.pts[:, 1] - 100)
    assert abs(r.mean() - 60) < 1.0
