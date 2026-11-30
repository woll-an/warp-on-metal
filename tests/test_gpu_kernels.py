"""The launches that the backend replaces on Metal (`replace_launches`): MuJoCo Warp's solver kernels, rewritten for a
GPU, against MuJoCo Warp's own; Newton's narrow-phase pairs sorted by shape types; and a replacement in general."""

import sys

import mujoco
import numpy as np
import pytest

from warp_on_metal import backend

# Installed before the kernels below allocate (see test_backend).
METAL = sys.platform == "darwin" and backend.install()
pytestmark = pytest.mark.skipif(not METAL, reason="no Metal: not a Mac, or the backend declined (see the warning)")

import mujoco_warp as mjw  # noqa: E402
import warp as wp  # noqa: E402

from warp_on_metal import mujoco_warp_sizing, newton_kernels  # noqa: E402


@wp.kernel
def _add(values: wp.array[float], amount: float):
    i = wp.tid()
    values[i] = values[i] + amount  # ty: ignore[invalid-assignment]  # Warp's kernel language.


@wp.kernel
def _coordinates(out: wp.array3d[int]):
    i, j, k = wp.tid()  # ty: ignore[not-iterable, invalid-assignment]  # Warp's kernel language.
    out[i, j, k] = i * 10000 + j * 100 + k  # ty: ignore[invalid-assignment]  # Warp's kernel language.


def test_a_replaced_launch_runs_its_replacements_which_may_include_it():
    values = wp.zeros(64, dtype=float)
    # One launch of _add replaced by two of it (which aren't replaced again): 1 + 1.
    backend.replace_launches(_add.key, lambda kernel, params: [(kernel, params), (kernel, params)])
    try:
        wp.launch(_add, dim=64, inputs=[values, 1.0])
        backend.flush()
        np.testing.assert_array_equal(values.numpy(), 2.0)
    finally:
        backend._replacers.pop(_add.key)


def test_launch_coordinates_of_several_dimensions():
    # Unraveled by 32-bit divisions (the port's rule): every element once, at its coordinates.
    out = wp.full((37, 61, 29), -1, dtype=int)
    wp.launch(_coordinates, dim=out.shape, inputs=[out])
    i, j, k = np.meshgrid(np.arange(37), np.arange(61), np.arange(29), indexing="ij")
    np.testing.assert_array_equal(out.numpy(), i * 10000 + j * 100 + k)


def test_pairs_are_sorted_by_their_shapes_types():
    rng = np.random.default_rng(0)
    types = rng.integers(1, 11, size=500).astype(np.int32)
    pairs = rng.integers(0, 500, size=(20_000, 2)).astype(np.int32)
    pairs[::97] = -1  # invalid pairs, which the narrow phase skips
    n, threads = 19_000, 256  # the count, below the array's capacity
    candidate, count = wp.array(pairs, dtype=wp.vec2i), wp.array([n], dtype=int)
    shape_types = wp.array(types, dtype=int)
    counts = wp.zeros(newton_kernels.BUCKETS, dtype=int)
    cursors = wp.zeros(newton_kernels.BUCKETS, dtype=int)
    sorted_pairs = wp.full(len(pairs), -7, dtype=wp.vec2i)
    k = newton_kernels
    wp.launch(k.zero_buckets, dim=k.BUCKETS, inputs=[counts])
    wp.launch(k.count_buckets, dim=threads, inputs=[candidate, count, shape_types, threads, counts])
    wp.launch(k.bucket_offsets, dim=1, inputs=[counts, cursors])
    wp.launch(k.scatter_pairs, dim=threads, inputs=[candidate, count, shape_types, threads, cursors, sorted_pairs])
    backend.flush()
    got = sorted_pairs.numpy()[:n]
    # The same pairs, the valid ones by bucket (a pair of types) in order, the invalid ones last.
    np.testing.assert_array_equal(np.sort(got, axis=0), np.sort(pairs[:n], axis=0))
    valid = (got >= 0).all(axis=1)
    assert valid[: valid.sum()].all()
    a, b = types[got[valid, 0]], types[got[valid, 1]]
    buckets = np.minimum(a, b) * 16 + np.maximum(a, b)
    assert (np.diff(buckets) >= 0).all()


# Four boxes falling onto a plane, on elliptic cones with 3 and 6 contact dimensions: the solver's dense paths, which
# the backend replaces (24 degrees of freedom: a row of a matrix per lane of a SIMD group).
_BOXES = """
<mujoco>
  <option cone="elliptic" timestep="0.004"/>
  <worldbody>
    <geom type="plane" size="5 5 0.1"/>
    <body pos="0 0 0.3"><freejoint/><geom type="box" size="0.1 0.1 0.1" condim="3"/></body>
    <body pos="0.5 0 0.3"><freejoint/><geom type="box" size="0.1 0.15 0.05" condim="6"/></body>
    <body pos="0 0.5 0.3"><freejoint/><geom type="box" size="0.08 0.1 0.1" condim="3"/></body>
    <body pos="0.5 0.5 0.3"><freejoint/><geom type="box" size="0.1 0.1 0.12" condim="6"/></body>
  </worldbody>
</mujoco>
"""

# Six boxes: 36 degrees of freedom, past a SIMD group's 32 lanes, the solver's blocked Cholesky (two rows per lane).
_SIX_BOXES = _BOXES.replace(
    "</worldbody>",
    '<body pos="1 0 0.3"><freejoint/><geom type="box" size="0.1 0.1 0.1" condim="3"/></body>'
    '<body pos="1 0.5 0.3"><freejoint/><geom type="box" size="0.12 0.1 0.08" condim="6"/></body></worldbody>',
)


def _chain(links: int) -> str:
    """A free body and a chain of `links` hinged capsules on a plane: one tree, M one dense block of 6 + links dofs."""
    body = ""
    for i in range(links):
        axis = ("0 1 0", "1 0 0", "0 0 1")[i % 3]
        body += f'<body pos="0 0 -0.06"><joint type="hinge" axis="{axis}" damping="0.01"/>'
        body += '<geom type="capsule" fromto="0 0 0 0 0 -0.05" size="0.01"/>'
    body += "</body>" * links
    return f"""
<mujoco>
  <option cone="elliptic" timestep="0.004"/>
  <worldbody>
    <geom type="plane" size="5 5 0.1"/>
    <body pos="0 0 2.2"><freejoint/><geom type="box" size="0.05 0.05 0.05"/>{body}</body>
  </worldbody>
</mujoco>
"""


# 36 degrees of freedom in one tree: M's dense block of 36, factored and solved by a SIMD group (two rows per lane).
# It hangs clear of the plane: piled on it, its contacts' atomics varied MuJoCo Warp's own runs by 5e-4 in 5 steps.
_CHAIN = _chain(30)
# 18 in one tree: M's dense block of 18, a row per lane.
_SHORT_CHAIN = _chain(12)

_REPLACED = (
    "_update_gradient_JTCJ_dense",
    "_update_gradient_cholesky__locals__kernel",
    "_update_gradient_cholesky_blocked__locals__kernel",
    "_update_gradient_cholesky_blocked_skip_unchanged__locals__kernel",
    "_update_gradient_JTDAJ_dense_tiled__locals__kernel",
    "_tile_cholesky_factorize_solve_block__locals__kernel",
    "_padding_h",  # dropped with the blocked Cholesky's replacement: MuJoCo Warp's own needs it
)


def _simulate(steps: int, xml: str = _BOXES) -> tuple[np.ndarray, np.ndarray]:
    mjm = mujoco.MjModel.from_xml_string(xml)
    mjd = mujoco.MjData(mjm)
    m = mjw.put_model(mjm)
    d = mjw.put_data(mjm, mjd, nworld=8, nconmax=64, njmax=192)
    # Each world thrown differently, so that the boxes slide, tip and land on edges.
    qvel = np.random.default_rng(1).normal(scale=1.5, size=(8, mjm.nv)).astype(np.float32)
    d.qvel.assign(qvel)
    for _ in range(steps):
        mjw.step(m, d)
    backend.flush()
    return d.qpos.numpy(), d.qvel.numpy()


@pytest.mark.parametrize(
    "xml", [_BOXES, _SIX_BOXES, _CHAIN, _SHORT_CHAIN], ids=["24 dofs", "36 dofs", "a chain of 36 dofs", "a chain of 18"]
)
def test_the_solvers_rewritten_kernels_compute_what_mujoco_warps_do(xml):
    saved = {key: backend._replacers.pop(key) for key in _REPLACED if key in backend._replacers}
    try:
        qpos, qvel = _simulate(60, xml)  # MuJoCo Warp's kernels
        mujoco_warp_sizing.size_for_gpu()
        assert all(key in backend._replacers for key in _REPLACED)
        qpos_metal, qvel_metal = _simulate(60, xml)  # the backend's
    finally:
        backend._replacers.update(saved)
    # Equal but for the order of their sums (and of the GPU's atomics, which MuJoCo Warp's own already vary).
    np.testing.assert_allclose(qpos_metal, qpos, atol=1e-4)
    np.testing.assert_allclose(qvel_metal, qvel, atol=2e-3)
    assert np.abs(qvel).max() > 0.1  # the boxes moved
