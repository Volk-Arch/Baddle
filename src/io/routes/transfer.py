"""Transfer routes — W16.2 analogy injection + W16.5 outbound refine.

  POST /analogy/answer {key, text}        — W16.2: blend chem к target_state
  POST /feedback/refine {original, lang?}  — W16.5: LLM reformulation в стиле юзера

См. docs/resonance-prompt-preset.md для frontend Variant A (preset shortcut)
и planning/roadmap.md § W16 (sub-waves).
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
        from ...transfer.analogies import get_question, apply_response_async
        from ...substrate.rgk import get_global_rgk

        question = get_question(key)
        if question is None:
            return jsonify({"ok": False, "error": f"unknown question key: {key}"}), 404

        rgk = get_global_rgk()
        # TD #3: optimistic return + embedding scoring/blend в background.
        # UI получает estimated resonance (length-based) immediately, не
        # ждёт ~2-3s api_get_embedding. Final chem blend + log entry
        # пишутся daemon thread'ом.
        result = apply_response_async(question, text, rgk)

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


@assistant_bp.route("/feedback/refine", methods=["POST"])
def feedback_refine():
    """W16.5 — LLM reformulation для rejected response с rephrase_requested.

    Flow:
      1. Юзер кликает 👎 на assistant card → modal «плохой / переформулировать»
      2. «переформулировать» → POST /feedback/refine {original, lang}
      3. Бэкенд: pull accepted analogy answers (юзер's style examples из
         analogies_log) → LLM rewrite original в этом стиле
      4. Лог в data/feedback_refinements.jsonl для replay/audit
      5. UI рендерит refined как новую card под оригиналом

    Request: {original: str, lang?: "ru"|"en"}
    Response: {ok, refined?, examples_used: int, error?}
    """
    d = request.get_json(force=True, silent=True) or {}
    original = (d.get("original") or "").strip()
    lang = (d.get("lang") or "ru").strip()
    if not original:
        return jsonify({"ok": False, "error": "missing original"}), 400

    try:
        from ...transfer.refine import (
            pull_resonance_examples, refine_via_llm, log_refinement,
        )
        examples = pull_resonance_examples(limit=5)
        refined = refine_via_llm(original, examples=examples, lang=lang)
        log_refinement(original, refined, examples, lang)

        if not refined:
            return jsonify({
                "ok": False,
                "error": "refine failed (LLM offline or empty output)",
                "examples_used": len(examples),
            }), 503

        return jsonify({
            "ok": True,
            "refined": refined,
            "examples_used": len(examples),
        })
    except Exception as e:
        log.warning(f"[/feedback/refine] failed: {e}")
        return jsonify({"ok": False, "error": str(e)}), 500
