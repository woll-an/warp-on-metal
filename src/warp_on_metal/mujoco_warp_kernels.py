# type: ignore  # Warp's kernel language, which ty reads as Python: Warp's stubs lack its tids and arrays' subscripts.
"""MuJoCo Warp's kernels, rewritten for a GPU, on Warp's CPU device run by Metal (see `mujoco_warp_sizing`)."""

import functools

import warp as wp
from mujoco_warp._src import math as mjw_math
from mujoco_warp._src import solver, types

# The contacts in their friction cone that `cone_contacts` lists per world, for `jtcj_simd` (more go to its list of all
# worlds', for `jtcj_dense_cone`).
WORLD_CONES = wp.constant(16)

# The threads of `jtcj_dense_cone` that share a contact's elements of the Hessian (its lower triangle: 171 of them for
# 18 degrees of freedom).
LANES = wp.constant(32)


@wp.kernel(module="unique", enable_backward=False)
def zero_counts(counts: wp.array[int]):
    """Zero counters, e.g. `cone_contacts`'."""
    counts[wp.tid()] = 0


@wp.kernel(module="unique", enable_backward=False)
def cone_contacts(
    opt_impratio_invsqrt: wp.array[float],
    contact_dist_in: wp.array[float],
    contact_includemargin_in: wp.array[float],
    contact_friction_in: wp.array[types.vec5],
    contact_dim_in: wp.array[int],
    contact_efc_address_in: wp.array2d[int],
    contact_worldid_in: wp.array[int],
    efc_D_in: wp.array2d[float],
    efc_state_in: wp.array2d[int],
    naconmax_in: int,
    nacon_in: wp.array[int],
    ctx_done_in: wp.array[bool],
    # Out:
    world_cone_count: wp.array[int],
    world_cone_out: wp.array2d[int],
    cone_count: wp.array[int],
    cone_out: wp.array[int],
):
    """The contacts whose friction cone `_update_gradient_JTCJ_dense` adds to the Hessian: by world, up to
    `WORLD_CONES` of each in `world_cone_out`, the others in `cone_out`."""
    conid = wp.tid()
    if conid >= min(nacon_in[0], naconmax_in):
        return
    worldid = contact_worldid_in[conid]
    if ctx_done_in[worldid]:
        return
    if contact_dim_in[conid] == 1:
        return
    if contact_dist_in[conid] - contact_includemargin_in[conid] >= 0.0:
        return
    efcid0 = contact_efc_address_in[conid, 0]
    if efcid0 < 0:
        return
    if efc_state_in[worldid, efcid0] != types.ConstraintState.CONE:
        return
    mu = contact_friction_in[conid][0] * opt_impratio_invsqrt[worldid % opt_impratio_invsqrt.shape[0]]
    mu2 = mu * mu
    if mjw_math.safe_div(efc_D_in[worldid, efcid0], mu2 * (1.0 + mu2)) == 0.0:
        return
    slot = wp.atomic_add(world_cone_count, worldid, 1)
    if slot < WORLD_CONES:
        world_cone_out[worldid, slot] = conid
    else:
        cone_out[wp.atomic_add(cone_count, 0, 1)] = conid


@wp.kernel(module="unique", enable_backward=False)
def jtcj_dense_cone(
    opt_impratio_invsqrt: wp.array[float],
    dof_tri_row: wp.array[int],
    dof_tri_col: wp.array[int],
    contact_friction_in: wp.array[types.vec5],
    contact_dim_in: wp.array[int],
    contact_efc_address_in: wp.array2d[int],
    contact_worldid_in: wp.array[int],
    efc_J_in: wp.array3d[float],
    efc_D_in: wp.array2d[float],
    ctx_Jaref_in: wp.array2d[float],
    cone_count: wp.array[int],
    cone_in: wp.array[int],
    slots: int,
    # Out:
    ctx_h_out: wp.array3d[float],
):
    """MuJoCo Warp's `_update_gradient_JTCJ_dense` over the contacts of `cone_contacts` beyond its lists by world:
    `slots` of them at a time, each by `LANES` threads that share its elements of the Hessian."""
    start, lane = wp.tid()
    ntri = dof_tri_row.shape[0]
    for k in range(start, cone_count[0], slots):
        conid = cone_in[k]
        worldid = contact_worldid_in[conid]
        condim = contact_dim_in[conid]
        efcid0 = contact_efc_address_in[conid, 0]
        fri = contact_friction_in[conid]
        mu = fri[0] * opt_impratio_invsqrt[worldid % opt_impratio_invsqrt.shape[0]]
        mu2 = mu * mu
        dm = mjw_math.safe_div(efc_D_in[worldid, efcid0], mu2 * (1.0 + mu2))
        n = ctx_Jaref_in[worldid, efcid0] * mu
        tt = float(0.0)  # noqa: UP018  # Warp declares a variable a loop changes so.
        for dim in range(1, condim):
            efcid = contact_efc_address_in[conid, dim]
            if efcid >= 0:
                u = ctx_Jaref_in[worldid, efcid] * fri[dim - 1]
                tt += u * u
        t = wp.max(wp.sqrt(tt), types.MJ_MINVAL)
        ttt = wp.max(t * t * t, types.MJ_MINVAL)
        mu_tinv = mjw_math.safe_div(mu, t)
        mu_n_over_ttt = mu * mjw_math.safe_div(n, ttt)
        tangent_diag = mu2 - n * mu_tinv
        for elementid in range(lane, ntri, LANES):
            dof1id = dof_tri_row[elementid]
            dof2id = dof_tri_col[elementid]
            z01 = mu * efc_J_in[worldid, efcid0, dof1id]
            z02 = mu * efc_J_in[worldid, efcid0, dof2id]
            projection1 = float(0.0)  # noqa: UP018  # Warp declares a variable a loop changes so.
            projection2 = float(0.0)  # noqa: UP018  # Warp declares a variable a loop changes so.
            tangent_dot = float(0.0)  # noqa: UP018  # Warp declares a variable a loop changes so.
            for dim in range(1, condim):
                efcid = contact_efc_address_in[conid, dim]
                if efcid >= 0:
                    scale = fri[dim - 1]
                    u = ctx_Jaref_in[worldid, efcid] * scale
                    z1 = scale * efc_J_in[worldid, efcid, dof1id]
                    z2 = scale * efc_J_in[worldid, efcid, dof2id]
                    projection1 += u * z1
                    projection2 += u * z2
                    tangent_dot += z1 * z2
            h = solver._elliptic_hessian_entry_from_projections(
                dm, mu_tinv, mu_n_over_ttt, tangent_diag, z01, z02, projection1, projection2, tangent_dot
            )
            ctx_h_out[worldid, dof1id, dof2id] += h


# The snippets of `cholesky_solve`'s native functions: Metal's (the backend's runtime), else (Warp's CPU build of the
# module, which never runs it) a stand-in.
_SOLVE = """
#if defined(WP_METAL)
    return wp_simd_cholesky_solve_world<{nv}>(h.data, h.strides[0], h.strides[1], world, g, uint(lane));
#else
    return 0.0f;
#endif
"""
_SIMD_SUM = """
#if defined(WP_METAL)
    return wp_simd_sum(value);
#else
    return value;
#endif
"""


@wp.func_native(snippet=_SIMD_SUM)
def simd_sum(value: float) -> float: ...


@functools.cache
def cholesky_solve(nv: int, skip_noflip: bool):
    """MuJoCo Warp's `_update_gradient_cholesky` (its `tile_size` nv, its `skip_noflip`), by a SIMD group per world:
    launched with (worlds, 32) threads, lane i holds row i of the Cholesky factor (`wp_simd_cholesky_solve` of the
    backend's runtime, `metal_crt.h`), rather than the port's tiles in device memory, a column at a time."""
    SKIP_NOFLIP = skip_noflip

    @wp.func_native(snippet=_SOLVE.replace("{nv}", str(nv)))
    def solve(h: wp.array3d[float], world: int, g: float, lane: int) -> float: ...

    @wp.kernel(module="unique", enable_backward=False)
    def kernel(
        ctx_grad_in: wp.array2d[float],
        h_in: wp.array3d[float],
        state_changed_count_in: wp.array[int],
        ctx_done_in: wp.array[bool],
        ctx_search_out: wp.array2d[float],
        ctx_search_dot_out: wp.array[float],
        ctx_newton_decrement_out: wp.array[float],
    ):
        worldid, lane = wp.tid()
        if ctx_done_in[worldid]:
            return
        if wp.static(SKIP_NOFLIP):  # noqa: SIM102  # A compile-time branch of Warp, apart from the runtime one.
            if state_changed_count_in[worldid] == 0:
                return
        g = float(0.0)  # noqa: UP018  # Warp declares a variable a branch changes so.
        if lane < nv:
            g = ctx_grad_in[worldid, lane]
        x = solve(h_in, worldid, g, lane)
        search_dot = simd_sum(x * x)
        newton_decrement = simd_sum(g * x)
        if lane < nv:
            ctx_search_out[worldid, lane] = -x
        if lane == 0:
            ctx_search_dot_out[worldid] = search_dot
            ctx_newton_decrement_out[worldid] = newton_decrement

    return kernel


# The snippet of `cholesky2_solve`'s native function (see `_SOLVE`): the solution's two rows of the lane.
_SOLVE2 = """
#if defined(WP_METAL)
    float2 x = wp_simd_cholesky2_world<{nv}>(h.data, h.strides[0], h.strides[1], l.data, l.strides[0], l.strides[1],
        world, factor, g0, g1, uint(lane));
    return wp::vec_t<2, wp::float32>(x.x, x.y);
#else
    return wp::vec_t<2, wp::float32>(0.0f, 0.0f);
#endif
"""


# The snippet of `mfactor2_solve`'s native function (see `_SOLVE`).
_MFACTOR2 = """
#if defined(WP_METAL)
    float2 x = wp_simd_mfactor2_world<{n}>(m.data, m.strides[0], m_len, index.data + index_offset, l.data,
        l.strides[0], l_adr, y0, y1, world, uint(lane));
    return wp::vec_t<2, wp::float32>(x.x, x.y);
#else
    return wp::vec_t<2, wp::float32>(0.0f, 0.0f);
#endif
"""


# The snippet of `mfactor_solve`'s native function (see `_SOLVE`).
_MFACTOR = """
#if defined(WP_METAL)
    return wp_simd_mfactor_world<{n}>(m.data, m.strides[0], m_len, index.data + index_offset, l.data, l.strides[0],
        l_adr, y, world, uint(lane));
#else
    return 0.0f;
#endif
"""


@functools.cache
def mfactor_solve(n: int):
    """MuJoCo Warp's `_tile_cholesky_factorize_solve_block` for M's dense blocks of `n` <= 32 dofs (x = M^-1 y and the
    factor, into qLD's block as its tiles store it), by a SIMD group per world and block: launched with
    (worlds, blocks * 32) threads, lane i holds row i (`wp_simd_mfactor_world` of `metal_crt.h`)."""
    AREA = n * n

    @wp.func_native(snippet=_MFACTOR.replace("{n}", str(n)))
    def solve(
        m: wp.array2d[float], m_len: int, index: wp.array[int], index_offset: int, l: wp.array2d[float], l_adr: int,
        y: float, world: int, lane: int
    ) -> float: ...

    @wp.kernel(module="unique", enable_backward=False)
    def kernel(
        qLD_block_adr: wp.array[int],
        M_in: wp.array2d[float],
        block_elemid: wp.array[int],
        block_dof: wp.array[int],
        y: wp.array2d[float],
        x: wp.array2d[float],
        L_out: wp.array2d[float],
    ):
        worldid, t = wp.tid()
        blk, lane = t // 32, t % 32
        start = block_dof[blk]
        y0 = float(0.0)  # noqa: UP018  # Warp declares a variable a branch changes so.
        if lane < n:
            y0 = y[worldid, start + lane]
        out = solve(M_in, M_in.shape[1], block_elemid, blk * AREA, L_out, qLD_block_adr[start], y0, worldid, lane)
        if lane < n:
            x[worldid, start + lane] = out

    return kernel


@functools.cache
def mfactor2_solve(n: int):
    """MuJoCo Warp's `_tile_cholesky_factorize_solve_block` (M's dense blocks of `n` dofs, 32 < n <= 64: x = M^-1 y
    and the factor, into qLD's block as its tiles store it), by a SIMD group per world and block: launched with
    (worlds, blocks * 32) threads, lane i holds rows i and i + 32 (`wp_simd_mfactor2_world` of `metal_crt.h`)."""
    AREA = n * n

    @wp.func_native(snippet=_MFACTOR2.replace("{n}", str(n)))
    def solve(
        m: wp.array2d[float], m_len: int, index: wp.array[int], index_offset: int, l: wp.array2d[float], l_adr: int,
        y0: float, y1: float, world: int, lane: int
    ) -> wp.vec2: ...

    @wp.kernel(module="unique", enable_backward=False)
    def kernel(
        qLD_block_adr: wp.array[int],
        M_in: wp.array2d[float],
        block_elemid: wp.array[int],
        block_dof: wp.array[int],
        y: wp.array2d[float],
        x: wp.array2d[float],
        L_out: wp.array2d[float],
    ):
        worldid, t = wp.tid()
        blk, lane = t // 32, t % 32
        start = block_dof[blk]
        y0 = y[worldid, start + lane]
        y1 = float(0.0)  # noqa: UP018  # Warp declares a variable a branch changes so.
        if lane + 32 < n:
            y1 = y[worldid, start + lane + 32]
        out = solve(M_in, M_in.shape[1], block_elemid, blk * AREA, L_out, qLD_block_adr[start], y0, y1, worldid, lane)
        x[worldid, start + lane] = out[0]
        if lane + 32 < n:
            x[worldid, start + lane + 32] = out[1]

    return kernel


@functools.cache
def cholesky2_solve(nv: int, skip_unchanged: bool, skip_noflip: bool):
    """MuJoCo Warp's blocked Cholesky solves above 32 degrees of freedom (`_update_gradient_cholesky_blocked`, and its
    `skip_unchanged` variant: `skip_unchanged`, with its `skip_noflip`), by a SIMD group per world: launched with
    (worlds, 32) threads, lane i holds rows i and i + 32 of the Cholesky factor (`wp_simd_cholesky2` of the backend's
    runtime, `metal_crt.h`). The factor goes to `ctx_hfactor` in its own layout (L's rows), which only these kernels
    read: a step that keeps its constraints' states reuses it."""
    SKIP_UNCHANGED, SKIP_NOFLIP = skip_unchanged, skip_noflip

    @wp.func_native(snippet=_SOLVE2.replace("{nv}", str(nv)))
    def solve(
        h: wp.array3d[float], l: wp.array3d[float], world: int, factor: bool, g0: float, g1: float, lane: int
    ) -> wp.vec2: ...

    @wp.kernel(module="unique", enable_backward=False)
    def kernel(
        ctx_done_in: wp.array[bool],
        ctx_grad_in: wp.array3d[float],
        ctx_h_in: wp.array3d[float],
        quad_changed_count_in: wp.array[int],
        state_changed_count_in: wp.array[int],
        ctx_hfactor: wp.array3d[float],
        ctx_search_out: wp.array3d[float],
        ctx_search_dot_out: wp.array[float],
        ctx_newton_decrement_out: wp.array[float],
    ):
        worldid, lane = wp.tid()
        if ctx_done_in[worldid]:
            return
        if wp.static(SKIP_NOFLIP):  # noqa: SIM102  # A compile-time branch of Warp, apart from the runtime one.
            if state_changed_count_in[worldid] == 0:
                return
        factor = True
        if wp.static(SKIP_UNCHANGED):
            factor = quad_changed_count_in[worldid] > 0
        g0 = ctx_grad_in[worldid, lane, 0]
        g1 = float(0.0)  # noqa: UP018  # Warp declares a variable a branch changes so.
        if lane + 32 < nv:
            g1 = ctx_grad_in[worldid, lane + 32, 0]
        x = solve(ctx_h_in, ctx_hfactor, worldid, factor, g0, g1, lane)
        search_dot = simd_sum(x[0] * x[0] + x[1] * x[1])
        newton_decrement = simd_sum(g0 * x[0] + g1 * x[1])
        ctx_search_out[worldid, lane, 0] = -x[0]
        if lane + 32 < nv:
            ctx_search_out[worldid, lane + 32, 0] = -x[1]
        if lane == 0:
            ctx_search_dot_out[worldid] = search_dot
            ctx_newton_decrement_out[worldid] = newton_decrement

    return kernel


# The snippet of `jtdaj_simd`'s native function (see `_SOLVE`).
_JTDAJ = """
#if defined(WP_METAL)
    wp_simd_jtdaj_world<{nv_pad}>(m_index.data, M.data, M.strides[0], J.data, J.strides[0], J.strides[1], D.data,
        D.strides[0], state.data, state.strides[0], nefc, quadratic, h.data, h.strides[0], h.strides[1], world,
        uint(lane));
#endif
"""


@functools.cache
def jtdaj_simd(nv_pad: int):
    """MuJoCo Warp's `_update_gradient_JTDAJ_dense_tiled` (its `nv_pad`), h = M's upper triangle + J^T D J over the
    quadratic rows, by a SIMD group per world: launched with (worlds, 32) threads, lane i holds row i of h
    (`wp_simd_jtdaj_world` of the backend's runtime), rather than the port's tiles in device memory."""

    @wp.func_native(snippet=_JTDAJ.replace("{nv_pad}", str(nv_pad)))
    def jtdaj(
        m_index: wp.array[int],
        M: wp.array2d[float],
        J: wp.array3d[float],
        D: wp.array2d[float],
        state: wp.array2d[int],
        nefc: int,
        quadratic: int,
        h: wp.array3d[float],
        world: int,
        lane: int,
    ): ...

    @wp.kernel(module="unique", enable_backward=False)
    def kernel(
        m_index: wp.array[int],
        nefc_in: wp.array[int],
        M_in: wp.array2d[float],
        efc_J_in: wp.array3d[float],
        efc_D_in: wp.array2d[float],
        efc_state_in: wp.array2d[int],
        ctx_done_in: wp.array[bool],
        ctx_h_out: wp.array3d[float],
    ):
        worldid, lane = wp.tid()
        if ctx_done_in[worldid]:
            return
        quadratic = int(types.ConstraintState.QUADRATIC.value)
        jtdaj(m_index, M_in, efc_J_in, efc_D_in, efc_state_in, nefc_in[worldid], quadratic, ctx_h_out, worldid, lane)

    return kernel


# The snippet of `jtcj_simd`'s native function (see `_SOLVE`).
_JTCJ = """
#if defined(WP_METAL)
    wp_simd_jtcj_world<{nv}, {upper}>(world, uint(lane), ncones,
        cones.data, cones.strides[0], impratio.data, impratio.shape[0],
        friction.data, friction.strides[0], dim.data, efc_address.data, efc_address.strides[0], J.data, J.strides[0],
        J.strides[1], D.data, D.strides[0], Jaref.data, Jaref.strides[0], h.data, h.strides[0], h.strides[1]);
#endif
"""


@functools.cache
def jtcj_simd(nv: int, upper: bool):
    """MuJoCo Warp's `_update_gradient_JTCJ_dense` over a world's contacts that `cone_contacts` listed, by a SIMD group
    per world: launched with (worlds, 32) threads, lane i sums row i of their Hessians (`wp_simd_jtcj_world` of the
    backend's runtime) and adds it to h's triangle (`upper`, else the lower one) once, rather than contending atomics."""

    @wp.func_native(snippet=_JTCJ.replace("{nv}", str(nv)).replace("{upper}", "true" if upper else "false"))
    def jtcj(
        world: int,
        lane: int,
        ncones: int,
        cones: wp.array2d[int],
        impratio: wp.array[float],
        friction: wp.array[types.vec5],
        dim: wp.array[int],
        efc_address: wp.array2d[int],
        J: wp.array3d[float],
        D: wp.array2d[float],
        Jaref: wp.array2d[float],
        h: wp.array3d[float],
    ): ...

    @wp.kernel(module="unique", enable_backward=False)
    def kernel(
        opt_impratio_invsqrt: wp.array[float],
        contact_friction_in: wp.array[types.vec5],
        contact_dim_in: wp.array[int],
        contact_efc_address_in: wp.array2d[int],
        efc_J_in: wp.array3d[float],
        efc_D_in: wp.array2d[float],
        ctx_Jaref_in: wp.array2d[float],
        world_cone_count: wp.array[int],
        world_cone_in: wp.array2d[int],
        ctx_h_out: wp.array3d[float],
    ):
        worldid, lane = wp.tid()
        ncones = wp.min(world_cone_count[worldid], WORLD_CONES)
        if ncones == 0:
            return
        jtcj(
            worldid,
            lane,
            ncones,
            world_cone_in,
            opt_impratio_invsqrt,
            contact_friction_in,
            contact_dim_in,
            contact_efc_address_in,
            efc_J_in,
            efc_D_in,
            ctx_Jaref_in,
            ctx_h_out,
        )

    return kernel


# MuJoCo Warp's accumulations up its bodies' tree, a launch per level (deepest first: each body's value added to its
# parent's), as one launch: a thread per world over the levels' bodies in their launches' order (`order`), each
# kernel's rule for the bodies it skips kept.


@wp.kernel(module="unique", enable_backward=False)
def crb_accumulate_tree(
    body_parentid: wp.array[int], crb_in: wp.array2d[types.vec10], order: wp.array[int], crb_out: wp.array2d[types.vec10]
):
    worldid = wp.tid()
    for i in range(order.shape[0]):
        bodyid = order[i]
        pid = body_parentid[bodyid]
        if pid != 0:
            crb_out[worldid, pid] = crb_out[worldid, pid] + crb_in[worldid, bodyid]


@wp.kernel(module="unique", enable_backward=False)
def cfrc_backward_tree(
    body_parentid: wp.array[int],
    cfrc_int_in: wp.array2d[wp.spatial_vector],
    order: wp.array[int],
    cfrc_int_out: wp.array2d[wp.spatial_vector],
):
    worldid = wp.tid()
    for i in range(order.shape[0]):
        bodyid = order[i]
        if bodyid != 0:
            pid = body_parentid[bodyid]
            cfrc_int_out[worldid, pid] = cfrc_int_out[worldid, pid] + cfrc_int_in[worldid, bodyid]


@wp.kernel(module="unique", enable_backward=False)
def subtree_com_acc_tree(
    body_parentid: wp.array[int],
    subtree_com_in: wp.array2d[wp.vec3],
    order: wp.array[int],
    subtree_com_out: wp.array2d[wp.vec3],
):
    worldid = wp.tid()
    for i in range(order.shape[0]):
        bodyid = order[i]
        if bodyid != 0:
            pid = body_parentid[bodyid]
            subtree_com_out[worldid, pid] = subtree_com_out[worldid, pid] + subtree_com_in[worldid, bodyid]
