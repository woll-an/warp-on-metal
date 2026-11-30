"""Warp kernels on Warp's CPU device, run by Metal (`warp_on_metal.backend`), against numpy."""

import sys

import numpy as np
import pytest

from warp_on_metal import backend

# Installed before the kernels below allocate: Metal is Apple's, and it declines (see `backend.install`) when the GPU
# is busy, another process uses it or memory is short.
METAL = sys.platform == "darwin" and backend.install()
pytestmark = pytest.mark.skipif(not METAL, reason="no Metal: not a Mac, or the backend declined (see the warning)")

import warp as wp  # noqa: E402

N = 8


@wp.kernel
def _integrate(pos: wp.array[wp.vec3], vel: wp.array[wp.vec3], dt: float, out: wp.array[wp.vec3]):
    i = wp.tid()
    out[i] = pos[i] + vel[i] * dt  # ty: ignore[invalid-assignment]  # Warp's kernel language.


@wp.kernel
def _transform(xf: wp.array[wp.transform], p: wp.array[wp.vec3], out: wp.array[wp.vec3], total: wp.array[float]):
    i = wp.tid()
    q = wp.transform_point(xf[i], p[i])
    out[i] = q  # ty: ignore[invalid-assignment]  # Warp's kernel language.
    wp.atomic_add(total, 0, wp.length_sq(q))  # ty: ignore[invalid-argument-type]  # Warp's kernel language.


@wp.func
def _scale(x: float):
    return 2.0 * x


@wp.kernel
def _tiles(a: wp.array3d[float], eye: wp.array2d[float], out: wp.array3d[float]):
    w = wp.tid()
    t = wp.tile_map(_scale, wp.tile_load(a[w], shape=(N, N)))  # ty: ignore[no-matching-overload, not-subscriptable]  # Warp's kernel language.
    spd = wp.tile_map(wp.add, wp.tile_matmul(t, wp.tile_transpose(t)), wp.tile_load(eye, shape=(N, N)))  # ty: ignore[invalid-argument-type, no-matching-overload]  # Warp's kernel language.
    wp.tile_store(out[w], wp.tile_cholesky(spd))  # ty: ignore[invalid-argument-type, missing-argument, no-matching-overload, not-subscriptable]  # Warp's kernel language.


@wp.kernel
def _first_above(values: wp.array2d[float], count: wp.array[int], threshold: float, found: wp.array[int]):
    # A loop over a dynamic range, with a break: Warp writes it with gotos, the port as a for loop.
    w = wp.tid()
    found[w] = -1  # ty: ignore[invalid-assignment]  # Warp's kernel language.
    for j in range(count[w]):
        if values[w, j] > threshold:  # ty: ignore[not-subscriptable]  # Warp's kernel language.
            found[w] = j  # ty: ignore[invalid-assignment]  # Warp's kernel language.
            break


@wp.kernel
def _contended(
    values: wp.array[float],
    lowest: wp.array[float],
    highest: wp.array[int],
    claims: wp.array[int],
    owner: wp.array[int],
):
    # Every thread on the same few addresses: Metal's atomics, not read-modify-writes that race.
    i = wp.tid()
    wp.atomic_min(lowest, 0, values[i])  # ty: ignore[invalid-argument-type]  # Warp's kernel language.
    wp.atomic_max(highest, 0, i)  # ty: ignore[invalid-argument-type]  # Warp's kernel language.
    wp.atomic_add(claims, i % 4, 1)  # ty: ignore[invalid-argument-type, unsupported-operator]  # Warp's kernel language.
    # A lock taken by compare-and-swap: exactly one thread gets each slot.
    if wp.atomic_cas(owner, i % 8, -1, i) == -1:  # ty: ignore[invalid-argument-type, unsupported-operator]  # Warp's kernel language.
        wp.atomic_add(claims, 4 + i % 8, 1)  # ty: ignore[invalid-argument-type, unsupported-operator]  # Warp's kernel language.


@wp.kernel(grid_stride=True)
def _return_in_loop(values: wp.array2d[float], out: wp.array[int]):
    # An early return inside a loop, of a grid-stride kernel: Warp writes it `continue;` (to its grid-stride loop).
    w = wp.tid()
    out[w] = -1  # ty: ignore[invalid-assignment]  # Warp's kernel language.
    for j in range(values.shape[1]):  # ty: ignore[unresolved-attribute]  # Warp's kernel language.
        if values[w, j] > 0.5:  # ty: ignore[not-subscriptable]  # Warp's kernel language.
            out[w] = j  # ty: ignore[invalid-assignment]  # Warp's kernel language.
            return
    out[w] = -2  # ty: ignore[invalid-assignment]  # Warp's kernel language.


@wp.kernel
def _prefix_sums(values: wp.array2d[float], out: wp.array2d[float]):
    # A fixed array, local to the thread (Newton's GJK keeps its simplex in one).
    w = wp.tid()
    sums = wp.zeros(shape=(6,), dtype=float)
    # A variable (Warp keeps literals constant).
    total = values[w, 0] * 0.0  # ty: ignore[not-subscriptable]  # Warp's kernel language.
    for j in range(6):
        total += values[w, j]  # ty: ignore[not-subscriptable]  # Warp's kernel language.
        sums[j] = total  # ty: ignore[invalid-assignment]  # Warp's kernel language.
    for j in range(6):
        out[w, j] = sums[5 - j]  # ty: ignore[invalid-assignment]  # Warp's kernel language.


def test_vectors_and_atomics():
    rng = np.random.default_rng(0)
    n = 10_000
    pos, vel = rng.uniform(-1, 1, (n, 3)), rng.uniform(-1, 1, (n, 3))
    out = wp.zeros(n, dtype=wp.vec3)
    wp.launch(_integrate, n, inputs=[wp.array(pos, dtype=wp.vec3), wp.array(vel, dtype=wp.vec3), 0.01, out])
    np.testing.assert_allclose(out.numpy(), pos + 0.01 * vel, rtol=1e-6, atol=1e-6)

    quat = rng.normal(size=(n, 4))
    quat /= np.linalg.norm(quat, axis=1, keepdims=True)
    xf = np.concatenate([rng.uniform(-1, 1, (n, 3)), quat], axis=1)
    total = wp.zeros(1, dtype=float)
    wp.launch(_transform, n, inputs=[wp.array(xf, dtype=wp.transform), wp.array(pos, dtype=wp.vec3), out, total])
    x, y, z, w = quat.T
    # The rotation matrices of the quaternions (x, y, z, w).
    rot = np.stack(
        [
            np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
            np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
            np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1),
        ],
        1,
    )
    expected = np.einsum("nij,nj->ni", rot, pos) + xf[:, :3]
    np.testing.assert_allclose(out.numpy(), expected, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(total.numpy()[0], (expected**2).sum(), rtol=1e-4)
    assert backend.stats["metal"] >= 2


def test_tiles():
    rng = np.random.default_rng(1)
    worlds = 32
    a = rng.uniform(-1, 1, (worlds, N, N))
    out = wp.zeros((worlds, N, N), dtype=float)
    wp.launch_tiled(
        _tiles, dim=[worlds], inputs=[wp.array(a, dtype=float), wp.array(np.eye(N), dtype=float), out], block_dim=1
    )
    spd = 4 * a @ a.transpose(0, 2, 1) + np.eye(N)
    np.testing.assert_allclose(out.numpy(), np.linalg.cholesky(spd), rtol=1e-4, atol=1e-4)
    assert "module " + _tiles.module.name not in backend.fallbacks()
    # wp.launch_tiled: a cooperative block of 32 threads per world.
    assert backend.stats["coop"] >= 1
    assert "cooperative build of module " + _tiles.module.name not in backend.fallbacks()


M = 40  # Not a multiple of a block's 32 threads: lanes leave the tiles' loops apart.


@wp.kernel
def _reductions(
    a: wp.array3d[float],
    b: wp.array3d[float],
    sums: wp.array[float],
    highs: wp.array[float],
    products: wp.array3d[float],
):
    # Over more elements than a block's threads: shuffles, and partial results in the block's shared buffers.
    w = wp.tid()
    t = wp.tile_load(a[w], shape=(M, M))  # ty: ignore[no-matching-overload, not-subscriptable]  # Warp's kernel language.
    sums[w] = wp.tile_sum(t)[0]  # ty: ignore[invalid-assignment]  # Warp's kernel language.
    highs[w] = wp.tile_max(t)[0]  # ty: ignore[invalid-assignment]  # Warp's kernel language.
    wp.tile_store(products[w], wp.tile_matmul(t, wp.tile_load(b[w], shape=(M, M))))  # ty: ignore[no-matching-overload, not-subscriptable]  # Warp's kernel language.


@wp.kernel
def _lane_strided(a: wp.array2d[float], out: wp.array2d[float]):
    # The block's lane in wp.tid(), striding by wp.block_dim(), as MuJoCo Warp's line search.
    w, lane = wp.tid()  # ty: ignore[invalid-assignment, not-iterable]  # Warp's kernel language.
    for j in range(lane, a.shape[1], wp.block_dim()):  # ty: ignore[unresolved-attribute]  # Warp's kernel language.
        out[w, j] = 2.0 * a[w, j]  # ty: ignore[invalid-assignment]  # Warp's kernel language.


@wp.kernel
def _scatter_by_lanes(n: int, out: wp.array2d[float]):
    # Each lane adds at its entries of each round of wp.block_dim(), into a shared tile (as MuJoCo Warp's JTDAJ): wrong
    # unless wp.block_dim() is the build's.
    w, rank = wp.tid()  # ty: ignore[invalid-assignment, not-iterable]  # Warp's kernel language.
    t = wp.tile_zeros(shape=(36,), dtype=float, storage="shared")
    lanes = wp.block_dim()
    for it in range((n + lanes - 1) // lanes):
        e = it * lanes + rank
        wp.tile_scatter_add(t, e % 36, 1.0, e < n)  # ty: ignore[no-matching-overload]  # Warp's kernel language.
    wp.tile_store(out[w], t)  # ty: ignore[no-matching-overload, not-subscriptable]  # Warp's kernel language.


def test_shared_tiles_by_lanes():
    out = wp.zeros((4, 36), dtype=float)
    wp.launch_tiled(_scatter_by_lanes, dim=4, inputs=[50, out], block_dim=64)
    expected = np.zeros(36)
    np.add.at(expected, np.arange(50) % 36, 1.0)
    np.testing.assert_array_equal(out.numpy(), np.tile(expected, (4, 1)))


def test_lanes_in_tid():
    a = np.random.default_rng(7).uniform(-1, 1, (16, 100))
    out = wp.zeros((16, 100), dtype=float)
    coop = backend.stats["coop"]
    wp.launch_tiled(_lane_strided, dim=[16], inputs=[wp.array(a, dtype=float), out], block_dim=64)
    assert backend.stats["coop"] == coop + 1
    np.testing.assert_allclose(out.numpy(), 2 * a, rtol=1e-6)


def test_cooperative_reductions_and_products():
    rng = np.random.default_rng(6)
    worlds = 48
    a, b = rng.uniform(-1, 1, (worlds, M, M)), rng.uniform(-1, 1, (worlds, M, M))
    sums, highs = wp.zeros(worlds, dtype=float), wp.zeros(worlds, dtype=float)
    products = wp.zeros((worlds, M, M), dtype=float)
    coop = backend.stats["coop"]
    wp.launch_tiled(
        _reductions,
        dim=[worlds],
        inputs=[wp.array(a, dtype=float), wp.array(b, dtype=float), sums, highs, products],
        block_dim=64,
    )
    assert backend.stats["coop"] == coop + 1
    np.testing.assert_allclose(sums.numpy(), a.sum(axis=(1, 2)), rtol=1e-4, atol=1e-3)
    np.testing.assert_allclose(highs.numpy(), a.max(axis=(1, 2)), rtol=1e-6)
    np.testing.assert_allclose(products.numpy(), a @ b, rtol=1e-4, atol=1e-4)


def test_loops_and_batches():
    rng = np.random.default_rng(2)
    worlds, cols = 64, 40
    values = rng.uniform(0, 1, (worlds, cols))
    count = rng.integers(0, cols, worlds)
    found = wp.zeros(worlds, dtype=int)
    with backend.batch():
        for threshold in (0.5, 0.9):
            wp.launch(
                _first_above,
                worlds,
                inputs=[wp.array(values, dtype=float), wp.array(count, dtype=int), threshold, found],
            )
    expected = [next((j for j in range(c) if v[j] > 0.9), -1) for v, c in zip(values, count, strict=True)]  # ty: ignore[invalid-argument-type]  # Warp's kernel language.
    np.testing.assert_array_equal(found.numpy(), expected)


def test_fixed_arrays():
    values = np.random.default_rng(3).uniform(0, 1, (128, 6))
    out = wp.zeros((128, 6), dtype=float)
    wp.launch(_prefix_sums, 128, inputs=[wp.array(values, dtype=float), out])
    np.testing.assert_allclose(out.numpy(), np.cumsum(values, axis=1)[:, ::-1], rtol=1e-5)
    assert "module " + _prefix_sums.module.name not in backend.fallbacks()


def test_atomics_under_contention():
    n = 1 << 16
    values = np.random.default_rng(4).uniform(-1, 1, n).astype(np.float32)
    lowest, highest = wp.full(1, 10.0, dtype=float), wp.zeros(1, dtype=int)
    claims, owner = wp.zeros(12, dtype=int), wp.full(8, -1, dtype=int)
    wp.launch(_contended, n, inputs=[wp.array(values, dtype=float), lowest, highest, claims, owner])
    assert lowest.numpy()[0] == values.min()
    assert highest.numpy()[0] == n - 1
    np.testing.assert_array_equal(claims.numpy(), [n // 4] * 4 + [1] * 8)
    assert "module " + _contended.module.name not in backend.fallbacks()


def test_returns_in_loops():
    values = np.random.default_rng(5).uniform(0, 1, (64, 20))
    values[0] = 0.0
    out = wp.zeros(64, dtype=int)
    wp.launch(_return_in_loop, 64, inputs=[wp.array(values, dtype=float), out])
    expected = [next((j for j in range(20) if v[j] > 0.5), -2) for v in values]
    np.testing.assert_array_equal(out.numpy(), expected)


@wp.kernel
def _endless(out: wp.array[int]):
    # A loop that never ends by itself: the port's guard stops it (else it would hang the GPU).
    i = wp.tid()
    n = out[i] * 0  # a variable (Warp keeps literals constant)
    while out[i] >= 0:
        n += 1
    out[i] = n  # ty: ignore[invalid-assignment]  # Warp's kernel language.


def test_endless_loops_are_stopped():
    # The trap names the loop: the kernel's while loop, in the module.
    with pytest.raises(RuntimeError, match=rf"loop \d+ 'for \(;;\)' \(in module .*\) ran past {backend.LOOP_LIMIT}"):
        wp.launch(_endless, 4, inputs=[wp.zeros(4, dtype=int)])


@wp.kernel
def _per_item(a: wp.array2d[float], out: wp.array2d[float]):
    i = wp.tid()
    wp.tile_store(out[i], wp.tile_map(wp.mul, wp.tile_load(a[i], shape=4), wp.tile_ones(shape=4, dtype=float)))  # ty: ignore[no-matching-overload, not-subscriptable]  # Warp's kernel language.


def test_launches_of_many_blocks_stay_one_thread_per_block():
    # A block per item over more items than COOP_MAX_BLOCKS (e.g. MuJoCo Warp's rays): not cooperative.
    n = backend.COOP_MAX_BLOCKS + 1
    a = np.random.default_rng(8).uniform(-1, 1, (n, 4)).astype(np.float32)
    out = wp.zeros((n, 4), dtype=float)
    coop = backend.stats["coop"]
    wp.launch_tiled(_per_item, dim=n, inputs=[wp.array(a, dtype=float), out], block_dim=32)
    assert backend.stats["coop"] == coop
    np.testing.assert_allclose(out.numpy(), a, rtol=1e-6)


@wp.kernel
def _sort_64(keys: wp.array2d[float], values: wp.array2d[int]):
    w = wp.tid()
    k = wp.tile_load(keys[w], shape=64, storage="shared")  # ty: ignore[no-matching-overload, not-subscriptable]  # Warp's kernel language.
    v = wp.tile_load(values[w], shape=64, storage="shared")  # ty: ignore[no-matching-overload, not-subscriptable]  # Warp's kernel language.
    wp.tile_sort(k, v)
    wp.tile_store(keys[w], k)  # ty: ignore[no-matching-overload, not-subscriptable]  # Warp's kernel language.
    wp.tile_store(values[w], v)  # ty: ignore[no-matching-overload, not-subscriptable]  # Warp's kernel language.


@wp.kernel
def _sort_1024(keys: wp.array2d[float], values: wp.array2d[int]):
    # Past the bitonic sort's threshold: the radix sort, with its temporaries.
    w = wp.tid()
    k = wp.tile_load(keys[w], shape=1024, storage="shared")  # ty: ignore[no-matching-overload, not-subscriptable]  # Warp's kernel language.
    v = wp.tile_load(values[w], shape=1024, storage="shared")  # ty: ignore[no-matching-overload, not-subscriptable]  # Warp's kernel language.
    wp.tile_sort(k, v)
    wp.tile_store(keys[w], k)  # ty: ignore[no-matching-overload, not-subscriptable]  # Warp's kernel language.
    wp.tile_store(values[w], v)  # ty: ignore[no-matching-overload, not-subscriptable]  # Warp's kernel language.


@wp.kernel
def _sort_25(keys: wp.array2d[float], values: wp.array2d[int]):
    # Not a power of two (Newton's 25 shapes of a world of the Go2 and its box): the bitonic sort's general size.
    w = wp.tid()
    k = wp.tile_load(keys[w], shape=25, storage="shared")  # ty: ignore[no-matching-overload, not-subscriptable]  # Warp's kernel language.
    v = wp.tile_load(values[w], shape=25, storage="shared")  # ty: ignore[no-matching-overload, not-subscriptable]  # Warp's kernel language.
    wp.tile_sort(k, v)
    wp.tile_store(keys[w], k)  # ty: ignore[no-matching-overload, not-subscriptable]  # Warp's kernel language.
    wp.tile_store(values[w], v)  # ty: ignore[no-matching-overload, not-subscriptable]  # Warp's kernel language.


@pytest.mark.parametrize(("kernel", "n"), [(_sort_25, 25), (_sort_64, 64), (_sort_1024, 1024)])
def test_tile_sorts(kernel, n):
    # As Newton's sweep and prune sorts its bounds on Metal.
    rng = np.random.default_rng(9)
    keys = rng.uniform(-1, 1, (8, n)).astype(np.float32)
    values = np.tile(np.arange(n, dtype=np.int32), (8, 1))
    k, v = wp.array(keys, dtype=float), wp.array(values, dtype=int)
    coop = backend.stats["coop"]
    wp.launch_tiled(kernel, dim=8, inputs=[k, v], block_dim=64)
    assert backend.stats["coop"] == coop + 1
    order = np.argsort(keys, axis=1, kind="stable")
    np.testing.assert_array_equal(k.numpy(), np.take_along_axis(keys, order, axis=1))
    np.testing.assert_array_equal(np.take_along_axis(keys, v.numpy(), axis=1), k.numpy())


@wp.kernel
def _claim_slots(keys: wp.array[wp.uint64], claimed: wp.array[int]):
    # A uint64 compare-and-swap (as Newton's contact hash table): Metal has none, so this kernel runs on the CPU.
    i = wp.tid()
    if wp.atomic_cas(keys, i % 8, wp.uint64(0), wp.uint64(i + 1)) == wp.uint64(0):  # ty: ignore[invalid-argument-type, unsupported-operator]  # Warp's kernel language.
        wp.atomic_add(claimed, i % 8, 1)  # ty: ignore[invalid-argument-type, unsupported-operator]  # Warp's kernel language.


def test_atomics_metal_cannot_do_run_on_the_cpu():
    keys, claimed = wp.zeros(8, dtype=wp.uint64), wp.zeros(8, dtype=int)
    wp.launch(_claim_slots, 256, inputs=[keys, claimed])
    np.testing.assert_array_equal(claimed.numpy(), np.ones(8))
    assert any("_claim_slots" in k for k in backend.fallbacks())


@wp.func
def _write(value: int, count: wp.array[int], out: wp.array[int], output_index: int):
    # As Newton's contact writes: a slot of its own if given none, else the one given.
    index = output_index
    if index < 0:
        index = wp.atomic_add(count, 0, 1)  # ty: ignore[invalid-argument-type]  # Warp's kernel language.
    out[index] = value  # ty: ignore[invalid-assignment]  # Warp's kernel language.


@wp.kernel
def _write_reserved(count: wp.array[int], out: wp.array[int]):
    i = wp.tid()
    k = i % 4  # ty: ignore[unsupported-operator]  # Warp's kernel language.
    base = wp.atomic_add(count, 0, k)  # ty: ignore[invalid-argument-type]  # Warp's kernel language.
    for j in range(k):
        _write(i, count, out, base + j)  # ty: ignore[invalid-argument-type]  # Warp's kernel language.


def test_atomics_in_a_branch_run_only_when_it_is_taken():
    # The atomic of `_write` is in a branch, its result read on both paths: unless the port initializes the
    # variables, Metal's compiler runs it whatever the branch (Newton's contacts counted twice).
    n = 1000
    count, out = wp.zeros(1, dtype=int), wp.full(4 * n, -1, dtype=int)
    wp.launch(_write_reserved, n, inputs=[count, out])
    written = out.numpy()
    assert count.numpy()[0] == sum(i % 4 for i in range(n))
    np.testing.assert_array_equal(np.sort(written[written >= 0]), np.repeat(np.arange(n), np.arange(n) % 4))


@wp.kernel
def _mesh_points_or_zero(meshes: wp.array[wp.uint64], out: wp.array[int]):
    # Reads a mesh (a host object) only for a shape that has one, as Newton's narrow phases.
    i = wp.tid()
    n = 0
    if meshes[i] != wp.uint64(0):
        n = wp.mesh_get(meshes[i]).points.shape[0]
    out[i] = n  # ty: ignore[invalid-assignment]  # Warp's kernel language.


@wp.kernel
def _mesh_points_or_zero_allowed(meshes: wp.array[wp.uint64], out: wp.array[int]):
    i = wp.tid()
    n = 0
    if meshes[i] != wp.uint64(0):
        n = wp.mesh_get(meshes[i]).points.shape[0]
    out[i] = n  # ty: ignore[invalid-assignment]  # Warp's kernel language.


def test_kernels_with_unused_host_objects_run_on_metal_once_allowed():
    backend.allow_unused_host_objects("_mesh_points_or_zero_allowed", "no shape has a mesh")
    for kernel in (_mesh_points_or_zero, _mesh_points_or_zero_allowed):
        out = wp.full(8, -1, dtype=int)
        wp.launch(kernel, 8, inputs=[wp.zeros(8, dtype=wp.uint64), out])
        np.testing.assert_array_equal(out.numpy(), np.zeros(8))
    fallbacks = backend.fallbacks()
    assert any(k.endswith("_mesh_points_or_zero") for k in fallbacks)
    assert not any("_mesh_points_or_zero_allowed" in k for k in fallbacks)


@wp.kernel
def _add_one(a: wp.array[float], out: wp.array[float]):
    i = wp.tid()
    out[i] = a[i] + 1.0  # ty: ignore[invalid-assignment]  # Warp's kernel language.


@pytest.mark.parametrize("n", [64, 61])  # 16 bytes at a time, and bytes
def test_copies_in_a_batch_run_in_order_without_waiting(n):
    a = wp.array(np.arange(n, dtype=np.float32), dtype=float)
    b = wp.zeros(n, dtype=float)
    c = wp.zeros(n, dtype=float)
    with backend.batch():
        wp.launch(_add_one, dim=n, inputs=[a, b])
        wp.copy(c, b)
        wp.launch(_add_one, dim=n, inputs=[c, a])
        # The copy is in the batch: nothing ran yet.
        assert backend._lib is not None and backend._lib.wm_pending() == 3
    np.testing.assert_array_equal(c.numpy(), np.arange(n) + 1.0)
    np.testing.assert_array_equal(a.numpy(), np.arange(n) + 2.0)


@wp.kernel
def _count_down(remaining: wp.array[int], iterations: wp.array[int]):
    if remaining[0] > 0:
        remaining[0] = remaining[0] - 1  # ty: ignore[invalid-assignment]  # Warp's kernel language.
        iterations[0] = iterations[0] + 1  # ty: ignore[invalid-assignment]  # Warp's kernel language.


def _solver_iteration(remaining, iterations):
    wp.launch(_count_down, dim=1, inputs=[remaining, iterations])


def test_loops_whose_body_does_nothing_once_done_run_ahead_of_their_condition():
    # Named as MuJoCo Warp's solver iteration, whose body does nothing once its condition is false.
    for n in (5, 5, 2, 7):
        remaining = wp.array([n], dtype=int)
        iterations = wp.zeros(1, dtype=int)
        wp.capture_while(remaining, while_body=_solver_iteration, remaining=remaining, iterations=iterations)
        assert remaining.numpy()[0] == 0 and iterations.numpy()[0] == n
    assert backend._last_iterations["_solver_iteration"] >= 7


def test_fills_in_a_batch_run_in_order_without_waiting():
    n = 100
    a = wp.zeros(n, dtype=float)
    out = wp.zeros(n, dtype=float)
    v = wp.zeros(n, dtype=wp.vec3)
    with backend.batch():
        a.fill_(3.0)
        wp.launch(_add_one, dim=n, inputs=[a, out])
        a.zero_()
        v.fill_(wp.vec3(1.0, 2.0, 3.0))
        assert backend._lib is not None and backend._lib.wm_pending() == 4
    np.testing.assert_array_equal(out.numpy(), 4.0)
    np.testing.assert_array_equal(a.numpy(), 0.0)
    np.testing.assert_array_equal(v.numpy(), np.tile([1.0, 2.0, 3.0], (n, 1)))


@pytest.mark.parametrize(("n", "inclusive"), [(1, True), (1000, False), (100_003, True)])
def test_scans_in_a_batch_run_on_the_gpu(n, inclusive):
    values = np.random.default_rng(n).integers(-5, 6, n).astype(np.int32)
    a = wp.array(values, dtype=int)
    out = wp.zeros(n, dtype=int)
    with backend.batch():
        wp.utils.array_scan(a, out, inclusive)
        assert backend._lib is not None and backend._lib.wm_pending() == 1
    expected = np.cumsum(values) if inclusive else np.cumsum(values) - values
    np.testing.assert_array_equal(out.numpy(), expected)


class _Step:
    """A step as a simulator's: launches, a temporary array, a copy, a fill, a scan, and a solver-like loop."""

    def __init__(self, n: int):
        self.n = n
        self.x = wp.zeros(n, dtype=float)
        self.sums = wp.zeros(n, dtype=int)
        self.remaining = wp.zeros(1, dtype=int)
        self.iterations = wp.zeros(1, dtype=int)

    def __call__(self):
        tmp = wp.empty(self.n, dtype=float)
        wp.launch(_add_one, dim=self.n, inputs=[self.x, tmp])
        wp.copy(self.x, tmp)
        ones = wp.empty(self.n, dtype=int)
        ones.fill_(1)
        wp.utils.array_scan(ones, self.sums, True)
        self.remaining.fill_(3)
        wp.capture_while(
            self.remaining, while_body=_solver_iteration, remaining=self.remaining, iterations=self.iterations
        )


def test_steps_are_recorded_and_replayed():
    step = _Step(1000)
    recording = backend.record(step)
    assert isinstance(recording, backend.Recording), recording
    for _ in range(4):
        with backend.batch():
            recording.replay()
    # The recorded step ran, then each replay: a temporary array, freed by Python, is kept for the replays.
    np.testing.assert_array_equal(step.x.numpy(), 5.0)
    np.testing.assert_array_equal(step.sums.numpy(), np.arange(1, 1001))
    assert step.remaining.numpy()[0] == 0 and step.iterations.numpy()[0] == 15
    used = backend._lib.wm_bytes_used() if backend._lib is not None else 0
    recording.close()
    assert backend._lib is not None and backend._lib.wm_bytes_used() < used


def test_steps_that_wait_for_the_gpu_are_not_recorded():
    x = wp.zeros(10, dtype=float)

    def step():
        wp.launch(_add_one, dim=10, inputs=[x, x])
        x.numpy()

    reason = backend.record(step)
    assert isinstance(reason, str) and "waited for the GPU" in reason and "test_backend.py" in reason
    np.testing.assert_array_equal(x.numpy(), 1.0)


@wp.kernel
def _eig3(a: wp.array[wp.mat33], vecs: wp.array[wp.mat33], vals: wp.array[wp.vec3]):
    i = wp.tid()
    v, d = wp.eig3(a[i])
    vecs[i] = v  # ty: ignore[invalid-assignment]  # Warp's kernel language.
    vals[i] = d  # ty: ignore[invalid-assignment]  # Warp's kernel language.


def test_eig3():
    # Newton turns each body's inertia into MuJoCo's principal moments and axes with it: wrong, the bodies' inertias
    # and the mass matrix were (a mutable reference after const parameters, passed by value).
    rng = np.random.default_rng(0)
    b = rng.standard_normal((64, 3, 3))
    a = (b @ b.transpose(0, 2, 1)).astype(np.float32)
    vecs, vals = wp.zeros(64, dtype=wp.mat33), wp.zeros(64, dtype=wp.vec3)
    wp.launch(_eig3, 64, inputs=[wp.array(a, dtype=wp.mat33)], outputs=[vecs, vals])
    v, d = vecs.numpy().astype(np.float64), vals.numpy().astype(np.float64)
    np.testing.assert_allclose(v @ (d[:, :, None] * v.transpose(0, 2, 1)), a, atol=2e-5)
    np.testing.assert_allclose(np.sort(d, axis=1), np.linalg.eigvalsh(a.astype(np.float64)), atol=1e-5)


@wp.kernel
def _scale64(values: wp.array[wp.float64], factor: wp.float64, out: wp.array[float]):
    i = wp.tid()
    out[i] = float(values[i] * factor)  # ty: ignore[invalid-assignment]  # Warp's kernel language.


def test_float64_kernels_compute_on_the_cpu():
    # The port's doubles are floats: a kernel that takes float64 values or arrays runs on the CPU, right.
    values = wp.array(np.arange(8, dtype=np.float64) + 0.5, dtype=wp.float64)
    out = wp.zeros(8, dtype=float)
    wp.launch(_scale64, dim=8, inputs=[values, wp.float64(3.0), out])
    backend.flush()
    np.testing.assert_allclose(out.numpy(), (np.arange(8) + 0.5) * 3.0)
