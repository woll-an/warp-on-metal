# type: ignore  # Warp's kernel language, which ty reads as Python: Warp's stubs lack its tids and arrays' subscripts.
"""Kernels for Newton's narrow phases on a GPU, on Warp's CPU device run by Metal (see `newton_sizing`)."""

import warp as wp

# The buckets of the pairs' sort: a pair of shape types (the lower one times 16, plus the higher one; Newton's types are
# below 16).
BUCKETS = wp.constant(256)


@wp.func
def _bucket(pair: wp.vec2i, shape_types: wp.array[int]) -> int:
    a = shape_types[pair[0]]
    b = shape_types[pair[1]]
    return wp.clamp(wp.min(a, b), 0, 15) * 16 + wp.clamp(wp.max(a, b), 0, 15)


@wp.kernel(module="unique", enable_backward=False)
def zero_buckets(bucket_count: wp.array[int]):
    """Zero the buckets' counts."""
    bucket_count[wp.tid()] = 0


@wp.kernel(module="unique", enable_backward=False)
def count_buckets(
    candidate_pair: wp.array[wp.vec2i],
    candidate_pair_count: wp.array[int],
    shape_types: wp.array[int],
    total_num_threads: int,
    bucket_count: wp.array[int],
):
    """Count the candidate pairs of each bucket (pair of shape types)."""
    n = wp.min(candidate_pair.shape[0], candidate_pair_count[0])
    for t in range(wp.tid(), n, total_num_threads):
        pair = candidate_pair[t]
        if pair[0] >= 0 and pair[1] >= 0:
            wp.atomic_add(bucket_count, _bucket(pair, shape_types), 1)


@wp.kernel(module="unique", enable_backward=False)
def bucket_offsets(bucket_count: wp.array[int], bucket_cursor: wp.array[int]):
    """The buckets' first slots in the sorted pairs (one thread)."""
    offset = int(0)  # noqa: UP018, RUF046  # Warp declares a variable a loop changes so.
    for b in range(BUCKETS):
        bucket_cursor[b] = offset
        offset += bucket_count[b]


@wp.kernel(module="unique", enable_backward=False)
def scatter_pairs(
    candidate_pair: wp.array[wp.vec2i],
    candidate_pair_count: wp.array[int],
    shape_types: wp.array[int],
    total_num_threads: int,
    bucket_cursor: wp.array[int],
    sorted_pair: wp.array[wp.vec2i],
):
    """The candidate pairs by bucket, in `sorted_pair` (invalid pairs, which the narrow phase skips, at the end)."""
    n = wp.min(candidate_pair.shape[0], candidate_pair_count[0])
    for t in range(wp.tid(), n, total_num_threads):
        pair = candidate_pair[t]
        if pair[0] >= 0 and pair[1] >= 0:
            sorted_pair[wp.atomic_add(bucket_cursor, _bucket(pair, shape_types), 1)] = pair
        else:
            sorted_pair[wp.atomic_add(bucket_cursor, BUCKETS - 1, 1)] = pair


# Newton's sweep and prune (`broad_phase_sap._sap_broadphase_kernel`), each pair's checks reordered: its bounding
# boxes' overlap before the excluded pairs' search (with 1024 G1s, 681,984 excluded pairs, a robot's own, of 702,857
# candidates: most were searched for, about 20 dependent loads each, before they were found apart), and that search
# within the first shape's range of the sorted list (`filter_start`: its first entry per shape, and the end), not the
# whole of it. The same pairs result (both checks must pass to write one).

from newton._src.geometry.broad_phase_common import (  # noqa: E402
    binary_search,
    check_aabb_overlap,
    is_shape_pair_immovable_filtered,
    test_world_and_group_pair,
    write_pair,
)


@wp.func
def _excluded_in(pair: wp.vec2i, filter_pairs: wp.array[wp.vec2i], lower: int, upper: int) -> bool:
    """Whether `pair` is among filter_pairs[lower:upper] (all of whose first shape is pair's), by binary search."""
    low = int(lower)
    high = int(upper - 1)
    found = bool(False)  # noqa: UP018  # Warp declares a variable a branch or loop changes so.
    while low <= high and not found:
        mid = (low + high) >> 1
        other = filter_pairs[mid][1]
        if other == pair[1]:
            found = True
        elif other < pair[1]:
            low = mid + 1
        else:
            high = mid - 1
    return found


@wp.kernel(module="unique", enable_backward=False)
def sap_broadphase(
    shape_bounding_box_lower: wp.array[wp.vec3],
    shape_bounding_box_upper: wp.array[wp.vec3],
    shape_gap: wp.array[float],
    collision_group: wp.array[int],
    shape_world: wp.array[int],
    world_index_map: wp.array[int],
    world_slice_ends: wp.array[int],
    sap_sort_index_in: wp.array[int],
    sap_cumulative_sum_in: wp.array[int],
    world_count: int,
    max_shapes_per_world: int,
    nsweep_in: int,
    num_regular_worlds: int,
    filter_pairs: wp.array[wp.vec2i],
    filter_start: wp.array[int],
    shape_body: wp.array[int],
    body_flags: wp.array[int],
    include_static_kinematic_pairs: bool,
    candidate_pair: wp.array[wp.vec2i],
    candidate_pair_count: wp.array[int],
    max_candidate_pair: int,
):
    tid = wp.tid()
    total_work_packages = sap_cumulative_sum_in[world_count * max_shapes_per_world - 1]
    workid = tid
    while workid < total_work_packages:
        flat_id = binary_search(sap_cumulative_sum_in, workid, 0, world_count * max_shapes_per_world)
        j = flat_id + workid + 1
        if flat_id > 0:
            j -= sap_cumulative_sum_in[flat_id - 1]
        world_id = flat_id // max_shapes_per_world
        i = flat_id % max_shapes_per_world
        j = j % max_shapes_per_world
        world_slice_start = 0
        if world_id > 0:
            world_slice_start = world_slice_ends[world_id - 1]
        world_slice_end = world_slice_ends[world_id]
        num_shapes_in_world = world_slice_end - world_slice_start
        if i < num_shapes_in_world and j < num_shapes_in_world and i < j:
            local_shape1 = sap_sort_index_in[world_id * max_shapes_per_world + i]
            local_shape2 = sap_sort_index_in[world_id * max_shapes_per_world + j]
            if local_shape1 >= 0 and local_shape2 >= 0:
                shape1_tmp = world_index_map[world_slice_start + local_shape1]
                shape2_tmp = world_index_map[world_slice_start + local_shape2]
                if shape1_tmp != shape2_tmp:
                    shape1 = wp.min(shape1_tmp, shape2_tmp)
                    shape2 = wp.max(shape1_tmp, shape2_tmp)
                    world1 = shape_world[shape1]
                    world2 = shape_world[shape2]
                    is_dedicated_minus_one_segment = world_id >= num_regular_worlds
                    if not (world1 == -1 and world2 == -1 and not is_dedicated_minus_one_segment):
                        if test_world_and_group_pair(world1, world2, collision_group[shape1], collision_group[shape2]):
                            pair = wp.vec2i(shape1, shape2)
                            if not is_shape_pair_immovable_filtered(
                                shape1, shape2, shape_body, body_flags, include_static_kinematic_pairs
                            ):
                                gap1 = float(0.0)  # noqa: UP018  # Warp declares a variable a branch or loop changes so.
                                gap2 = float(0.0)  # noqa: UP018  # Warp declares a variable a branch or loop changes so.
                                if shape_gap.shape[0] > 0:
                                    gap1 = shape_gap[shape1]
                                    gap2 = shape_gap[shape2]
                                if check_aabb_overlap(
                                    shape_bounding_box_lower[shape1],
                                    shape_bounding_box_upper[shape1],
                                    gap1,
                                    shape_bounding_box_lower[shape2],
                                    shape_bounding_box_upper[shape2],
                                    gap2,
                                ):
                                    excluded = False
                                    if filter_start.shape[0] > 0:
                                        excluded = _excluded_in(
                                            pair, filter_pairs, filter_start[shape1], filter_start[shape1 + 1]
                                        )
                                    if not excluded:
                                        write_pair(pair, candidate_pair, candidate_pair_count, max_candidate_pair)
        workid += nsweep_in


# Newton's forward kinematics (`sim.articulation.eval_articulation_fk`: a thread per articulation, its joints one after
# the other, with 1024 G1s 1,024 threads: 125 us a launch) by a SIMD group per articulation, a lane per joint (up to
# 32): each lane computes its joint's motion (as Newton), then the lanes compose the bodies' transforms and twists a
# tree depth at a time (`joint_depth`), each depth after the writes of the one before (a SIMD-group barrier): what
# Newton's loop computes, as it reads a parent's body_q and body_qd from memory after writing them.

from newton._src.sim.articulation import (  # noqa: E402
    com_twist_to_origin_twist,
    com_twist_to_point_velocity,
    compute_2d_rotational_dofs,
    compute_3d_rotational_dofs,
    origin_twist_to_com_twist,
)
from newton._src.sim.enums import JointType  # noqa: E402


@wp.func_native(snippet="""
#if defined(WP_METAL)
    wp_simd_barrier_device();
#endif
""")
def simd_barrier_device(): ...


@wp.kernel(module="unique", enable_backward=False)
def articulation_fk_by_lanes(
    articulation_start: wp.array[int],
    articulation_end: wp.array[int],
    articulation_count: int,
    articulation_mask: wp.array[bool],
    articulation_indices: wp.array[int],
    joint_articulation: wp.array[int],
    joint_q: wp.array[float],
    joint_qd: wp.array[float],
    joint_q_start: wp.array[int],
    joint_qd_start: wp.array[int],
    joint_type: wp.array[int],
    joint_parent: wp.array[int],
    joint_child: wp.array[int],
    joint_X_p: wp.array[wp.transform],
    joint_X_c: wp.array[wp.transform],
    joint_axis: wp.array[wp.vec3],
    joint_dof_dim: wp.array2d[int],
    body_com: wp.array[wp.vec3],
    body_flags: wp.array[wp.int32],
    body_flag_filter: int,
    joint_depth: wp.array[int],
    max_depth: int,
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
):
    t = wp.tid()
    group, lane = t // 32, t % 32
    articulation_id = group
    if articulation_indices:
        articulation_id = articulation_indices[group]
    if articulation_id < 0 or articulation_id >= articulation_count:
        return  # the whole SIMD group
    if articulation_mask:
        if not articulation_mask[articulation_id]:
            return  # the whole SIMD group
    i = articulation_start[articulation_id] + lane
    active = i < articulation_end[articulation_id]
    if active:
        active = joint_articulation[i] != -1 and joint_type[i] != JointType.CABLE
    depth = int(-1)  # noqa: UP018, RUF046  # Warp declares a variable a branch or loop changes so.
    X_j = wp.transform_identity()
    v_j = wp.spatial_vector(wp.vec3(), wp.vec3())
    if active:
        depth = joint_depth[i]
        type = joint_type[i]
        q_start = joint_q_start[i]
        qd_start = joint_qd_start[i]
        lin_axis_count = joint_dof_dim[i, 0]
        ang_axis_count = joint_dof_dim[i, 1]
        if type == JointType.PRISMATIC:
            axis = joint_axis[qd_start]
            X_j = wp.transform(axis * joint_q[q_start], wp.quat_identity())
            v_j = wp.spatial_vector(axis * joint_qd[qd_start], wp.vec3())
        if type == JointType.REVOLUTE:
            axis = joint_axis[qd_start]
            X_j = wp.transform(wp.vec3(), wp.quat_from_axis_angle(axis, joint_q[q_start]))
            v_j = wp.spatial_vector(wp.vec3(), axis * joint_qd[qd_start])
        if type == JointType.BALL:
            r = wp.quat(joint_q[q_start + 0], joint_q[q_start + 1], joint_q[q_start + 2], joint_q[q_start + 3])
            w = wp.vec3(joint_qd[qd_start + 0], joint_qd[qd_start + 1], joint_qd[qd_start + 2])
            X_j = wp.transform(wp.vec3(), r)
            v_j = wp.spatial_vector(wp.vec3(), w)
        if type == JointType.FREE or type == JointType.DISTANCE:
            X_j = wp.transform(
                wp.vec3(joint_q[q_start + 0], joint_q[q_start + 1], joint_q[q_start + 2]),
                wp.quat(joint_q[q_start + 3], joint_q[q_start + 4], joint_q[q_start + 5], joint_q[q_start + 6]),
            )
            v_j = wp.spatial_vector(
                wp.vec3(joint_qd[qd_start + 0], joint_qd[qd_start + 1], joint_qd[qd_start + 2]),
                wp.vec3(joint_qd[qd_start + 3], joint_qd[qd_start + 4], joint_qd[qd_start + 5]),
            )
        if type == JointType.D6:
            pos = wp.vec3(0.0)
            rot = wp.quat_identity()
            vel_v = wp.vec3(0.0)
            vel_w = wp.vec3(0.0)
            if lin_axis_count > 0:
                axis = joint_axis[qd_start + 0]
                pos += axis * joint_q[q_start + 0]
                vel_v += axis * joint_qd[qd_start + 0]
            if lin_axis_count > 1:
                axis = joint_axis[qd_start + 1]
                pos += axis * joint_q[q_start + 1]
                vel_v += axis * joint_qd[qd_start + 1]
            if lin_axis_count > 2:
                axis = joint_axis[qd_start + 2]
                pos += axis * joint_q[q_start + 2]
                vel_v += axis * joint_qd[qd_start + 2]
            iq = q_start + lin_axis_count
            iqd = qd_start + lin_axis_count
            if ang_axis_count == 1:
                axis = joint_axis[iqd]
                rot = wp.quat_from_axis_angle(axis, joint_q[iq])
                vel_w = joint_qd[iqd] * axis
            if ang_axis_count == 2:
                rot, vel_w = compute_2d_rotational_dofs(
                    joint_axis[iqd + 0], joint_axis[iqd + 1], joint_q[iq + 0], joint_q[iq + 1],
                    joint_qd[iqd + 0], joint_qd[iqd + 1],
                )
            if ang_axis_count == 3:
                rot, vel_w = compute_3d_rotational_dofs(
                    joint_axis[iqd + 0], joint_axis[iqd + 1], joint_axis[iqd + 2],
                    joint_q[iq + 0], joint_q[iq + 1], joint_q[iq + 2],
                    joint_qd[iqd + 0], joint_qd[iqd + 1], joint_qd[iqd + 2],
                )
            X_j = wp.transform(pos, rot)
            v_j = wp.spatial_vector(vel_v, vel_w)
    for d in range(max_depth + 1):
        if depth == d:
            type = joint_type[i]
            parent = joint_parent[i]
            child = joint_child[i]
            X_pj = joint_X_p[i]
            X_cj = joint_X_c[i]
            X_wpj = X_pj
            X_wp = wp.transform_identity()
            if parent >= 0:
                X_wp = body_q[parent]
                X_wpj = X_wp * X_wpj
            X_wcj = X_wpj * X_j
            X_wc = X_wcj * wp.transform_inverse(X_cj)
            x_child_origin = wp.transform_get_translation(X_wc)
            v_parent_origin = wp.vec3()
            w_parent = wp.vec3()
            if parent >= 0:
                v_wp = body_qd[parent]
                w_parent = wp.spatial_bottom(v_wp)
                v_parent_origin = com_twist_to_point_velocity(v_wp, X_wp, body_com[parent], x_child_origin)
            linear_joint_world = wp.transform_vector(X_wpj, wp.spatial_top(v_j))
            angular_joint_world = wp.transform_vector(X_wpj, wp.spatial_bottom(v_j))
            linear_joint_origin = wp.vec3()
            if type == JointType.FREE or type == JointType.DISTANCE:
                v_joint_origin = com_twist_to_origin_twist(
                    wp.spatial_vector(linear_joint_world, angular_joint_world), X_wc, body_com[child]
                )
                linear_joint_origin = wp.spatial_top(v_joint_origin)
            else:
                child_origin_offset_world = x_child_origin - wp.transform_get_translation(X_wcj)
                linear_joint_origin = linear_joint_world + wp.cross(angular_joint_world, child_origin_offset_world)
            v_wc_origin = wp.spatial_vector(v_parent_origin + linear_joint_origin, w_parent + angular_joint_world)
            if (body_flags[child] & body_flag_filter) != 0:
                body_q[child] = X_wc
                body_qd[child] = origin_twist_to_com_twist(v_wc_origin, X_wc, body_com[child])
        simd_barrier_device()
