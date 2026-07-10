"""voxel routes — the manipulation-scale depth organ's live viewer + recalibration button.
The host is process/voxel_field.VoxelRun (camera → SGBM depth → held voxels → reach); these
routes are the sim-drive shape: one-shot JPEGs the <img> chain polls + a state JSON. The panel
lives inside the main UI's «Действия» tab (static/voxel.js)."""
from __future__ import annotations

from flask import Blueprint, Response, jsonify, request

from .._core import get_runtime

bp = Blueprint("voxel", __name__)


def _run(create: bool = False):
    rt = get_runtime()
    run = getattr(rt, "_voxel_run", None)
    if run is None and create:
        from process.voxel_field import VoxelRun
        run = rt._voxel_run = VoxelRun()
    return run


@bp.route("/api/voxel/start", methods=["POST"])
def api_voxel_start():
    """Open the stereo eye and run the voxel loop. The working volume measures itself from the
    first frame (the eye's cone × the scene's depth tail). NOTE: the physical camera is
    exclusive — stop other consumers of the same device first."""
    run = _run(create=True)
    run.start()
    return jsonify({"ok": True, **run.state()})


@bp.route("/api/voxel/stop", methods=["POST"])
def api_voxel_stop():
    run = _run()
    if run is not None:
        run.stop()
    return jsonify({"ok": True})


@bp.route("/api/voxel/state")
def api_voxel_state():
    run = _run()
    return jsonify({"ok": True, **(run.state() if run else {"running": False})})


@bp.route("/api/voxel/goal", methods=["POST"])
def api_voxel_goal():
    """A click on the live left frame: {fx, fy} ∈ [0..1] — the loop resolves it against the
    frame's own depth and answers the reach in state()."""
    data = request.get_json(silent=True) or {}
    run = _run()
    if run is None or not run.running:
        return jsonify({"ok": False, "reason": "not_running"}), 400
    run.set_goal(float(data.get("fx", 0.5)), float(data.get("fy", 0.5)))
    return jsonify({"ok": True})


@bp.route("/api/voxel/calibrate", methods=["POST"])
def api_voxel_calibrate():
    """The board dance: pauses the eye, grabs ~20 chessboard poses (move the board!), refits,
    writes process/stereo_calib.npz on a GOOD fit only, reopens the eye. Watch state().calib."""
    run = _run(create=True)
    started = run.calibrate()
    return jsonify({"ok": bool(started),
                    **({} if started else {"reason": "already_running"})})


@bp.route("/api/voxel/<kind>.jpg")
def api_voxel_jpg(kind):
    """kind ∈ frame|depth|field — ready bytes from the loop, never encoded in the request path."""
    run = _run()
    jpg = run.jpeg(kind) if run is not None else None
    if jpg is None:
        return Response(b"", status=404)
    return Response(jpg, mimetype="image/jpeg", headers={"Cache-Control": "no-store"})
