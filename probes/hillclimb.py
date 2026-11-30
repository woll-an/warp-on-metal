"""MuJoCo Warp's mesh support function (`collision_gjk.support`, whose hill climb over a convex mesh's graph looped
endlessly on Metal in the G1's `ccd_kernel`), alone in a small kernel: every G1 mesh with a graph, start vertices
(the cached index the climb starts from) and random directions, on this package's Metal or on the CPU; the vertex each
call finds is saved, to compare the two.

    uv run probes/hillclimb.py --device cpu --save /tmp/climb_cpu.npz
    uv run probes/hillclimb.py --device metal --save /tmp/climb_metal.npz
    uv run probes/hillclimb.py --compare /tmp/climb_cpu.npz /tmp/climb_metal.npz
"""

import argparse

import numpy as np


def run(device: str, calls_per_mesh: int, path: str) -> None:
    if device == "metal":
        from warp_on_metal import backend

        assert backend.install(), "Metal declined"
    import mujoco
    import mujoco_warp as mjw
    import newton.utils
    import warp as wp
    from mujoco_warp._src import collision_core, collision_gjk
    from mujoco_warp._src.types import GeomType

    wp.config.log_level = wp.LOG_WARNING
    mjm = mujoco.MjModel.from_xml_path(str(newton.utils.download_asset("unitree_g1") / "mjcf" / "g1_29dof.xml"))
    m = mjw.put_model(mjm)
    graphadr = m.mesh_graphadr.numpy()
    vertnum = m.mesh_vertnum.numpy()
    meshes = [i for i in range(len(graphadr)) if graphadr[i] >= 0 and vertnum[i] >= 10]
    graph = m.mesh_graph.numpy()
    rng = np.random.default_rng(0)
    mesh_ids, starts, dirs = [], [], []
    for mesh in meshes:
        numvert = int(graph[graphadr[mesh]])
        n = calls_per_mesh
        mesh_ids.append(np.full(n, mesh, np.int32))
        # The climb starts from a cached vertex (a local index of the graph) or, with none (-1), from vertex 0.
        starts.append(np.where(rng.random(n) < 0.1, -1, rng.integers(0, numvert, n)).astype(np.int32))
        d = rng.standard_normal((n, 3)).astype(np.float32)
        d[: n // 20] = np.eye(3, dtype=np.float32)[rng.integers(0, 3, n // 20)] * rng.choice([-1, 1], (n // 20, 1))
        dirs.append(d / np.linalg.norm(d, axis=1, keepdims=True))
    mesh_ids, starts, dirs = np.concatenate(mesh_ids), np.concatenate(starts), np.concatenate(dirs)

    @wp.kernel(module="unique", enable_backward=False)
    def climb(
        vert: wp.array[wp.vec3],
        graph: wp.array[int],
        mesh_vertadr: wp.array[int],
        mesh_vertnum: wp.array[int],
        mesh_graphadr: wp.array[int],
        mesh_id: wp.array[int],
        start: wp.array[int],
        direction: wp.array[wp.vec3],
        out: wp.array[int],
    ):
        i = wp.tid()
        g = collision_core.Geom()
        g.pos = wp.vec3(0.0)
        g.rot = wp.identity(3, dtype=float)
        g.margin = 0.0
        mesh = mesh_id[i]
        g.vertadr = mesh_vertadr[mesh]
        g.vertnum = mesh_vertnum[mesh]
        g.graphadr = mesh_graphadr[mesh]
        g.vert = vert
        g.graph = graph
        g.index = start[i]
        sp = collision_gjk.support(g, int(GeomType.MESH.value), direction[i])
        out[i] = sp.vertex_index

    out = wp.full(len(mesh_ids), -7, dtype=int)
    wp.launch(
        climb,
        dim=len(mesh_ids),
        inputs=[m.mesh_vert, m.mesh_graph, m.mesh_vertadr, m.mesh_vertnum, m.mesh_graphadr, wp.array(mesh_ids),
                wp.array(starts), wp.array(dirs, dtype=wp.vec3)],
        outputs=[out],
    )
    if device == "metal":
        backend.flush()
    wp.synchronize()
    np.savez(path, out=out.numpy(), mesh_ids=mesh_ids, starts=starts, dirs=dirs)
    print(f"{device}: {len(mesh_ids)} support calls on {len(meshes)} meshes saved to {path}")


def compare(a_path: str, b_path: str) -> None:
    a, b = np.load(a_path), np.load(b_path)
    differ = a["out"] != b["out"]
    print(f"{int(differ.sum())} of {len(differ)} calls found another vertex")
    for i in np.nonzero(differ)[0][:8]:
        print(f"  call {i}: mesh {a['mesh_ids'][i]}, start {a['starts'][i]}, dir {a['dirs'][i]}: "
              f"{a['out'][i]} vs {b['out'][i]}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", choices=["cpu", "metal"], default="metal")
    parser.add_argument("--calls", type=int, default=40000, help="support calls per mesh")
    parser.add_argument("--save")
    parser.add_argument("--compare", nargs=2)
    args = parser.parse_args()
    if args.compare:
        compare(*args.compare)
    else:
        run(args.device, args.calls, args.save)


if __name__ == "__main__":
    main()
