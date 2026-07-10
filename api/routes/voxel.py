"""voxel routes — the manipulation-scale depth organ's live viewer + recalibration button.
The host is process/voxel_field.VoxelRun (camera → SGBM depth → held voxels → reach); these
routes are the sim-drive shape: one-shot JPEGs the <img> chain polls + a state JSON."""
from __future__ import annotations

from flask import Blueprint, Response, jsonify, render_template, request

from .._core import get_runtime

bp = Blueprint("voxel", __name__)


def _run(create: bool = False):
    rt = get_runtime()
    run = getattr(rt, "_voxel_run", None)
    if run is None and create:
        from process.voxel_field import VoxelRun
        run = rt._voxel_run = VoxelRun()
    return run


@bp.route("/voxel")
def voxel_page():
    return render_template("voxel.html")


@bp.route("/api/voxel/start", methods=["POST"])
def api_voxel_start():
    """Open the stereo eye and run the voxel loop. Body: {volume: "room"|"desk"}. NOTE: the
    physical camera is exclusive — stop other consumers of the same device first."""
    data = request.get_json(silent=True) or {}
    run = _run(create=True)
    vol = data.get("volume")
    if vol in ("room", "desk") and vol != run.volume:
        run.set_volume(vol)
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


@bp.route("/api/voxel/volume", methods=["POST"])
def api_voxel_volume():
    """Swap the working volume (desk ↔ room) — a fresh held picture at the right voxel scale."""
    data = request.get_json(silent=True) or {}
    run = _run(create=True)
    vol = str(data.get("volume", "room"))
    if vol not in ("room", "desk"):
        return jsonify({"ok": False, "reason": "volume?"}), 400
    run.set_volume(vol)
    return jsonify({"ok": True, **run.state()})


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
