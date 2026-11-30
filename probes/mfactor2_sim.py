"""`mfactor2_solve` in MuJoCo Warp's forward pass, on the test's chain of 36 dofs: qM, qLD and qacc_smooth with
MuJoCo Warp's `_tile_cholesky_factorize_solve_block` and with the replacement, on Metal.

    uv run probes/mfactor2_sim.py
"""

import pathlib
import sys

import numpy as np


def main() -> None:
    from warp_on_metal import backend, mujoco_warp_sizing

    assert backend.install(), "Metal declined"
    import mujoco
    import mujoco_warp as mjw
    import warp as wp

    wp.config.log_level = wp.LOG_WARNING
    src = (pathlib.Path(__file__).parents[1] / "tests" / "test_gpu_kernels.py").read_text()
    ns: dict = {}
    exec(src[src.index("def _chain") : src.index("_CHAIN = _chain(30)")], ns)
    mjm = mujoco.MjModel.from_xml_string(ns["_chain"](30))
    key = "_tile_cholesky_factorize_solve_block__locals__kernel"

    def forward(replaced: bool) -> dict:
        backend._replacers.pop(key, None)
        if replaced:
            mujoco_warp_sizing.size_for_gpu()
        mjd = mujoco.MjData(mjm)
        m = mjw.put_model(mjm)
        d = mjw.put_data(mjm, mjd, nworld=2, nconmax=64, njmax=192)
        mjw.forward(m, d)
        backend.flush()
        return {k: getattr(d, k).numpy().copy() for k in ("M", "qLD", "qacc_smooth", "qfrc_smooth")}

    a, b = forward(False), forward(True)
    for k in a:
        print(f"{k}: shape {a[k].shape}, NaN {int(np.isnan(b[k]).sum())}, max |difference| "
              f"{np.nanmax(np.abs(a[k] - b[k])):.2e}, largest |value| {np.abs(a[k]).max():.2e}")
    print("qacc_smooth[0, :8] MuJoCo Warp", a["qacc_smooth"][0, :8].round(3), "\n  replacement", b["qacc_smooth"][0, :8].round(3))
    print("qLD[0, :8] MuJoCo Warp", a["qLD"][0, :8].round(3), "\n  replacement", b["qLD"][0, :8].round(3))
    ua, ub = a["qLD"][0].reshape(36, 36), b["qLD"][0].reshape(36, 36)
    np.set_printoptions(linewidth=200)
    print("MuJoCo Warp U[:5, :8]\n", ua[:5, :8].round(3), "\nreplacement U[:5, :8]\n", ub[:5, :8].round(3))
    print("replacement: finite per row", np.isfinite(ub).sum(1)[:12], "; MuJoCo Warp's lower triangle all zero:",
          bool((np.tril(ua, -1) == 0).all()))


if __name__ == "__main__":
    main()

