"""Transfer routes — W16.2 analogy injection endpoints.

  POST /analogy/answer {key, text} → blend chem к target_state, return result

См. docs/resonance-prompt-preset.md для frontend Variant A (preset shortcut)
и planning/roadmap.md § W16.2 (analogy spec).
"""
import logging

from flask import request, jsonify

from . import assistant_bp

log = logging.getLogger(__name__)


@assistant_bp.route("/analogy/answer", methods=["POST"])
def analogy_answer():
    """User ответил на probe question → blend chem.

    Request:
        {"key": "axis_da_low", "text": "вспомнил случай ..."}

    Response:
        {
            "ok": true,
            "accepted": bool,
            "resonance": 0.5,
            "target_state": "flow",
            "alpha": 0.75,
            "axes_updated": ["da", "ach"],
            "axes_before": {...}, "axes_after": {...}
        }
    """
    d = request.get_json(force=True, silent=True) or {}
    key = (d.get("key") or "").strip()
    text = (d.get("text") or "").strip()
    if not key:
        return jsonify({"ok": False, "error": "missing key"}), 400
    if not text:
        return jsonify({"ok": False, "error": "missing text"}), 400

    try:
        from ...transfer.analogies import get_question, apply_response
        from ...substrate.rgk import get_global_rgk

        question = get_question(key)
        if question is None:
            return jsonify({"ok": False, "error": f"unknown question key: {key}"}), 404

        rgk = get_global_rgk()
        result = apply_response(question, text, rgk)

        # Mark the workspace probe-card как отвеченный — чтобы UI убрал её.
        # Workspace dedup_key = "analogy_probe:<deficit_kind>" (см. detector).
        # Архивируем все pending nodes с этим dedup_key.
        try:
            from ...memory import workspace
            workspace.archive_by_dedup(f"analogy_probe:{question.deficit_kind}")
        except Exception as e:
            log.debug(f"[/analogy/answer] archive_by_dedup failed: {e}")

        return jsonify({"ok": True, **result})
    except Exception as e:
        log.warning(f"[/analogy/answer] failed: {e}")
        return jsonify({"ok": False, "error": str(e)}), 500
