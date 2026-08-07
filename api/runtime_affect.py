"""Felt/affect organ — the substrate's felt MOMENT and its re-evocation
(AffectMixin, extracted verbatim from the Runtime god-object).

- `_state_phase_signature` / `_felt_context` — the felt moment as a phase
  address / snapshot stamp («как/когда я это пережил»).
- `_evoked_affect` — emotion RE-EVOKED by resonance with felt-bound memories
  (divisive normalization; «прожитое» arc, f2e45f6).
- `_daydream_drift` — wave-only default-mode wander (reinstatement).

Composed back via `class Runtime(AffectMixin, ...)`. Only self.* + in-method
imports — no module-level deps beyond the gain constant below.
"""
from __future__ import annotations
from utils.swallow import swallowed

# Daydream re-evocation gain — a RECALLED feeling is fainter than a LIVED one.
# The wave-only daydream (_daydream_drift) re-evokes a surfaced memory's mood at
# this fraction of its stored valence, so wandering colours the mood without
# re-living each memory at full force (rumination would otherwise run the mood
# away). «The echo, not the event.»
_DAYDREAM_AFFECT_GAIN = 0.35

# Self-learning-at-rest — when the drift wanders onto a causally INCOMPLETE node it
# notes its OWN gap (docs how-baddle-works § «Сны наяву»). Energy is the biological brake:
# an exhausted substrate doesn't open new loops, and since each gap later spends a
# scout (energy cost), gaps deplete energy → fewer gaps = an anti-storm feedback loop.
# Energy is a RESOURCE (0..1), not a distribution, so this is an honest resource floor,
# not a magic distance cutoff — «ниже половины сил не берёшь новых обязательств».
_SELF_GAP_ENERGY_FLOOR = 0.5   # below half-rested → too spent to open a new open loop
_SELF_GAP_ENERGY_COST = 0.01   # opening a self-loop costs like forming an intention (self_goal)
_SELF_GAP_DEDUP_COS = 0.7      # a question (open OR dormant) this close already covers the topic →
#                              # don't scatter a near-duplicate (converge, not loop on one node)
_SELF_GAP_SOURCE_COS = 0.5     # trust the nearest node as the drift's «source» only above this
# The substrate's OWN thoughts — a self-gap born on one of these would make each scout answer (a
# leaf scout_seed) a fresh gap → the frontier runs away outward → scout never converges. A gap is
# about EXPERIENCE (cheap links to reality = the material for gaps), not the substrate interrogating
# its own guesses; the lived net is finite, so the frontier converges (Igor 2026-06-19).
_SELF_GENERATED_TYPES = frozenset({
    "scout_seed", "pump_thought", "hypothesis", "raw_idea", "meta_reflection",
    "wave_response", "baddle_response", "open_question"})
# Wave-algebra synthesis in the drift («волновой алхимик»): the held portrait carries several concepts;
# binding two DISTANT ones is the creative act (a new concept that is neither parent). A metaphor born
# this way is planted and survives only if it keeps resonating (REM/prune cull the unused, like scout
# leaves) — vertical synthesis emerging from the drift, not an external composer (litmus).
_BIND_PORTRAIT_MIN = 3        # only synthesise when the portrait actually HOLDS several concepts at once


class AffectMixin:
    def _state_phase_signature(self) -> "np.ndarray":
        """The substrate's felt MOMENT as PHASES — body rhythm ⊕ affect, so
        state-resonance recall uses native `phase_proximity` («what surfaced when
        I felt like NOW»). body[0..2] are oscillator phases; the felt-sense
        (aux = valence/agency/burnout) plus arousal (chem[2]) are the slow affect,
        each mapped to [0,2π]. 7-d — the WHOLE felt-sense is now part of the recall
        address, so «when I felt like this» includes how depleted / in-control I
        felt, not just valence. Same space store↔query (both call this)."""
        import numpy as _np
        from core.self_signature import affect_phase
        st = self.loop.state
        body = _np.asarray(st.body, dtype=float)[:3]
        # affect = valence/arousal/agency/burnout as phases (shared with the
        # self-signature — one mapping, one phase space).
        return _np.concatenate([body, affect_phase(st.chem, st.aux)]) % (2 * _np.pi)

    def _felt_context(self) -> dict:
        """The substrate's felt MOMENT as snapshot context — chem + valence +
        state_phases («как/когда я это пережил»). Bound to a phase_memory snap so
        recall can tell a LIVED/felt trace from decontextualised info. ONE stamp,
        shared by chat ingest (process.chat.ingest_text_to_wave) and book ingest —
        both mark the moment identically. Empty dict on failure (snap still stores)."""
        try:
            st = self.loop.state
            return {
                "chem": [float(x) for x in st.chem],
                "valence": float(st.aux[0]),
                "state_phases": [float(p) for p in self._state_phase_signature()],
            }
        except Exception:
            return {}

    def _evoked_affect(self, text_phases: "np.ndarray") -> "tuple[float, float]":
        """Emotion RE-EVOKED by resonance (limbic association) — NOT computed. The
        content resonates (circular_similarity) with the substrate's felt-bound
        memories and re-awakens THEIR stored affect: «огонь, крик» resonant with a
        lived fear re-fires the fear; «стол, ваза» resonant with nothing charged →
        flat. Resonance-weighted, kept to substrate-relative outliers
        (adaptive_resonance_threshold). Returns (valence, intensity) — (0, 0) when
        nothing charged resonates (cold / neutral → honestly flat). Pure wave, no LLM.

        Bootstrap-honest: the substrate feels content only through what it has LIVED;
        a substrate with no charged memories stays flat (can't feel what it never felt)."""
        import numpy as _np
        from core.phase_memory import circular_similarity
        mem = getattr(self.substrate, "phase_memory", None)
        if mem is None or len(mem) < 1:
            return 0.0, 0.0
        tp = _np.asarray(text_phases, dtype=float)
        sims: list[float] = []
        vals: list[float] = []
        for snap in mem._snapshots:
            v = (snap.context or {}).get("valence")
            if v is None:                      # only felt-bound memories carry affect
                continue
            sp = _np.asarray(snap.phases, dtype=float)
            if sp.shape != tp.shape:
                continue
            sims.append(circular_similarity(tp, sp))
            vals.append(float(v))
        if not sims:
            return 0.0, 0.0
        s = _np.asarray(sims)
        v = _np.asarray(vals)
        # CONTRAST against the background resonance: a memory contributes in
        # proportion to how much it stands out above the mean hum (center-surround /
        # lateral inhibition). Soft, not a hard mean+kσ cutoff — that catches a strong
        # match but drops a milder one; graded excess catches both, while a neutral
        # fragment (closest to the mundane bulk → valence ~0) stays flat. Substrate-
        # relative, works from few memories up.
        # Divisive normalization (canonical neural computation): each memory's pull =
        # its excess over the background hum, normalized by the total. A charged
        # fragment re-fires the resonant charge; a neutral one (closest to the mundane
        # bulk → valence ~0) stays ~flat (a faint spurious match leaks weakly, but at
        # low intensity = «barely felt»). Substrate-relative, works from few memories up.
        excess = _np.maximum(0.0, s - float(s.mean()))
        tot = float(excess.sum())
        if tot <= 0:
            return 0.0, 0.0
        evoked_valence = float((excess * v).sum() / tot)
        evoked_intensity = float((excess * _np.abs(v)).sum() / tot)   # charged ∈ [0,1]
        return evoked_valence, max(0.0, min(1.0, evoked_intensity))

    def _daydream_drift(self, emission: dict) -> None:
        """Wave-only daydream — a surfaced memory REINSTATES itself so the next
        spontaneous recall (~2s) surfaces a NEIGHBOUR. The associative walk is
        not an engine: it emerges from the per-tick recall that already runs,
        once a memory is allowed to pull the state toward its own signature
        (hippocampal replay reinstatement, no LLM).

        Both channels, like a real default-mode wander:
          - felt — slerp body toward the memory's rhythm + re-evoke its mood, so
            the walk drifts by FEELING (mood-congruent association).
          - semantic — re-hear the recalled text into the cortical phonemic slot
            (same path as chat text); the cortex resonates with the topic and
            the cortex→body tone loop carries it into the next felt signature, so
            the walk drifts by MEANING too (физика→физика).

        Pull strength ∝ how sharply the memory resonated (z) × ACh plasticity —
        a vivid memory in a learning-open state reinstates harder, a faint one
        barely moves the state. Caller gates this to rest (no mid-dialogue hijack)
        and the walk self-terminates when nothing resonates sharply enough
        (spontaneous_recall returns None → no drift → the state stops moving)."""
        import numpy as _np
        # ── felt channel ──
        sp = emission.get("state_phases")
        if sp:
            target = _np.asarray(sp, dtype=float)
            body = _np.asarray(self.loop.state.body, dtype=float)
            n = min(3, target.shape[0], body.shape[0])
            if n > 0:
                z = float(emission.get("z", 0.0))
                ach = float(self.loop.state.chem[3])     # plasticity gate (Hasselmo)
                blend = max(0.0, min(0.3, 0.06 * z * ach))
                tx = (1 - blend) * _np.cos(body[:n]) + blend * _np.cos(target[:n])
                ty = (1 - blend) * _np.sin(body[:n]) + blend * _np.sin(target[:n])
                body[:n] = _np.arctan2(ty, tx) % (2 * _np.pi)
                self.loop.state.body = body
        val = emission.get("valence")
        if val is not None:
            # A RECALLED feeling is FAINTER than a LIVED one — re-evoke at reduced
            # gain so wandering only COLOURS the mood; at full force a walk through
            # charged memories re-lives each one and the mood runs away (rumination
            # → «выгорание» from mere wandering). ~⅓ of lived = «the echo, not the
            # event»; the felt-update decay then settles it to a gentle equilibrium.
            self.loop._pending_felt_valence = _DAYDREAM_AFFECT_GAIN * float(val)
        # ── visual channel ── a surfaced SEEN frame re-lights the visual cortical slot,
        # so the cortex «sees a flash» of the remembered form and the next recall can walk
        # to a visual neighbour — a daydream in images, not only words. Same slot feed_image
        # writes; the Gabor phases come back on the emission payload.
        if emission.get("source") == "visual":
            vp = emission.get("phases")
            if vp:
                try:
                    _vp = _np.asarray(vp, dtype=float)
                    self._set_cortical_input_slot(
                        *self.CORTICAL_VISUAL_SLOTS,
                        _vp % (2 * _np.pi),
                        gain=_np.ones(_vp.size))   # recalled phases carry no envelope → drive uniform,
                    #                                not shaped by a stale live frame's r

                except Exception:
                    swallowed()
        # ── semantic / causal channel ──
        text = emission.get("text") or ""
        if text:
            drift_text = text
            # CAUSAL wander (belief_core world-model): the surfaced thought PREDICTS its effect, and the
            # walk drifts toward what FOLLOWS from it («раз эта мысль — то к этой») — reasoning ALONG the
            # causal chain, not only associating by feeling/meaning. Falls back to the thought itself when
            # the wave has no learned effect (plain semantic re-hear). A DMN that reasons, not just drifts.
            try:
                bc = getattr(self.substrate, "belief_core", None)
                if bc is not None:
                    import numpy as _np
                    emb = _np.asarray(self.text_encoder.encode(text), dtype=float)
                    from process.open_question import _load_belief_window
                    _load_belief_window(self, emb)   # at rest (not present) a CLEAN causal window emerges
                    if bc.n_nodes >= 2:
                        nxt, ov = bc.predict(bc._project(emb))
                        if nxt is not None and float(ov) > 0.5:
                            eff = self.graph.get_node(int(nxt))
                            if eff and eff.text:
                                drift_text = eff.text     # follow the causal chain to the effect
                        # SELF-LEARNING-AT-REST: the drift reached a node whose causal
                        # neighbourhood is INCOMPLETE (one side missing) → the substrate
                        # found its OWN gap, no user needed. The window is already loaded;
                        # the existing surface→scout→ingest→REM chain closes it from here.
                        # These three are LLM-bearing (scout-gap / metaphor / structural analogy) —
                        # the daydream DRIFT above is wave-only and keeps running, but the heavy
                        # tail YIELDS while the senses own the loop, or it stalls the drive mid-
                        # corner (`_senses_live`). It resumes the moment the stream quiets.
                        if not self._senses_live():
                            self._maybe_self_gap(emb, text)
                            # SYNTHESIS: the held portrait may be RIPE to bind — two distant concepts
                            # held at once fuse into a new one (a metaphor), the wave's «create new».
                            self._maybe_bind_insight()
                            # ROLE-BRIDGE: a spontaneous STRUCTURAL analogy — the drift word's role-
                            # mate in another domain surfaces (папа → солнце), drift by FORM.
                            self._maybe_role_bridge(text)
            except Exception:
                swallowed()
            ph = self._cortical_text_adapter.encode(drift_text)
            self._set_cortical_input_slot(*self.CORTICAL_PHONEMIC_SLOTS, ph)
            # …and the MEANING slot beside it, the way a heard message does (process/chat: «units carry
            # sense, so cross-time STDP learns causal MEANING from lived experience, not just form-
            # transitions»). Only the chat half of that two-pathway design was ever wired: the drift wrote
            # FORM alone, so the substrate's OWN thinking taught its cortex nothing but sound-shape — and
            # form is the degenerate channel (different words sit at 0.81–0.92 phase-proximity, a cochlea
            # erases order by design). Its own thought deserves the same two pathways an outside voice gets.
            try:
                _sem = self._cortical_semantic_adapter.encode(drift_text, self.text_encoder)
                self._set_cortical_input_slot(*self.CORTICAL_SEMANTIC_SLOTS, _sem)
            except Exception:
                swallowed()

    def _maybe_self_gap(self, emb, text: str) -> None:
        """Self-learning-at-rest (docs how-baddle-works § «Сны наяву»). The daydream drift
        landed on a node whose causal neighbourhood is INCOMPLETE — `causal_completion`
        finds a gap on EXACTLY one side (cause XOR effect) → the substrate found its OWN
        gap and stores it as an open loop, so the graph grows from the drift, not only from
        user input. This is `_input_breaks_consistency` (process/open_question) applied to a
        node the drift WANDERED onto instead of a user utterance — the existing
        surface→scout→ingest→REM chain closes it.

        Three biological brakes keep it honest (Igor: «биологическая честность»):
          · ENERGY — an exhausted substrate doesn't open new loops (resource floor); paying
            the cost makes gaps self-limiting (scout spends energy → fewer gaps = anti-storm);
          · SHARP edge — fire only on a CRISP «знаю одну сторону, явно не знаю другую», an
            outlier-high over the substrate's own edge-sharpness (mean+kσ, not a magic floor);
          · LEARNABLE form — a readable shape, not alien key-mash (#5 оторванность, not a gap).
        The belief window is ALREADY loaded by the caller (_daydream_drift)."""
        import numpy as _np
        bc = getattr(self.substrate, "belief_core", None)
        if bc is None or bc.n_nodes < 2:
            return
        # ── energy brake — exhausted → don't open new loops ──
        if float(getattr(self.substrate, "energy", 1.0)) < _SELF_GAP_ENERGY_FLOOR:
            return
        q = _np.asarray(emb, dtype=float)
        qn = float(_np.linalg.norm(q)) or 1.0
        # ── ONE graph pass BEFORE the causal logic, carrying the convergence rules (Igor 2026-06-19):
        # (a) SOURCE-gate — a self-gap is born of EXPERIENCE, not of the substrate's OWN thought; if the
        #     nearest node is self-generated (a scout leaf / pump / hypothesis), DON'T open a gap — else
        #     each scout answer becomes a fresh gap and the frontier runs away (scout chases forever);
        # (b) DEDUP — a question (open OR dormant) this close already covers the topic → don't scatter;
        # (c) REVIVE — a DORMANT gap whose causal neighbourhood is NOW complete resolved itself
        #     («о, теперь понятно») → CLOSE it. Knowledge arriving ENDS a gap; we NEVER re-open (that
        #     would restart the chase and break the convergence). Done first so it fires even when the
        #     topic has since become causally complete (which would otherwise exit at the gap check). ──
        best_src, best_cos = None, -1.0
        for node in self.graph.nodes:
            ne = getattr(node, "embedding", None)
            if ne is None:
                continue
            cos = float(q @ _np.asarray(ne, dtype=float)) / (qn * (float(_np.linalg.norm(ne)) or 1.0))
            if getattr(node, "type", "") == "open_question":
                if cos >= _SELF_GAP_DEDUP_COS:
                    if (getattr(node, "extras", {}) or {}).get("status") == "dormant":
                        rev = bc.causal_completion_embed(q)
                        if rev.get("cause") is not None and rev.get("effect") is not None:
                            from process.open_question import close_question
                            close_question(self, int(node.id), resolved=True, resolution=1.0)
                    return                          # covered (open / still-dormant) → don't duplicate
                continue
            if cos > best_cos:
                best_cos, best_src = cos, node
        if (best_src is not None and best_cos >= _SELF_GAP_SOURCE_COS
                and getattr(best_src, "type", "") in _SELF_GENERATED_TYPES):
            return                                  # drift sits on its OWN thought — not experience
        # ── causal gap — exactly one side of the neighbourhood missing ──
        comp = bc.causal_completion_embed(q)
        cause, effect = comp.get("cause"), comp.get("effect")
        cause_gap, effect_gap = cause is None, effect is None
        if cause_gap == effect_gap:
            return                         # both complete → no gap; both empty → #5 оторванность
        # ── sharp-edge brake — the KNOWN side's overlap = how confident the present half is;
        # a sharp edge is an outlier over the running edge-sharpness (substrate-relative) ──
        present = effect if cause_gap else cause          # (key, overlap) of the known side
        sharp = float(present[1]) if present else 0.0
        if not self._edge_sharpness_outlier(sharp):
            return
        # ── form brake — readable shape, not noise ──
        try:
            if float(self._form_learnability(text)) < 0.5:
                return
        except Exception:
            swallowed()
        # pay the energy — a loop the substrate will later spend a scout to close
        self.substrate.energy = max(0.0, float(self.substrate.energy) - _SELF_GAP_ENERGY_COST)
        from process.open_question import note_gap
        val = getattr(self.loop, "_pending_felt_valence", None)
        try:
            sp = [float(p) for p in self._state_phase_signature()]
        except Exception:
            sp = None
        gap_kind = "почему" if cause_gap else "к чему"   # missing cause → почему; missing effect → к чему
        qid = note_gap(self, text, valence=(float(val) if val is not None else None),
                       state_phases=sp, gap_kind=gap_kind)
        if qid >= 0:
            node = self.graph.get_node(qid)
            if node is not None:
                node.extras["trigger"] = "drift_self_gap"   # provenance: born of drift, not user
            try:
                self._emit_event("self_gap", {"node_id": int(qid), "gap_kind": gap_kind})
            except Exception:
                swallowed()

    def _maybe_bind_insight(self) -> None:
        """Wave-algebra SYNTHESIS in the drift («волновой алхимик»). The held portrait carries several
        concepts at once; bind the two MOST DISTANT (belief_core.compose) into a NEW concept that is
        neither parent — a metaphor. It is planted so it can resonate later; if it never does, REM/prune
        cull it like an unused scout leaf. VERTICAL self-learning (synthesis) — the wave loop's own
        «create new», emerging from the drift holding the portrait, no external composer (litmus). Gated
        like a self-gap (energy + dedup); the belief window is already loaded by the caller."""
        bc = getattr(self.substrate, "belief_core", None)
        if bc is None or bc.n_nodes < _BIND_PORTRAIT_MIN:
            return                            # nothing really HELD at once — no synthesis to do
        if float(getattr(self.substrate, "energy", 1.0)) < _SELF_GAP_ENERGY_FLOOR:
            return                            # exhausted → don't synthesise
        res = bc.compose()
        if res is None:
            return                            # the portrait is one coherent thing — nothing distant to bind
        a, b, bound = res
        pair = tuple(sorted((str(a), str(b))))
        seen = getattr(self, "_bind_seen", None)
        if seen is None:
            seen = self._bind_seen = set()
        if pair in seen:
            return                            # already synthesised this pair — converge, don't loop
        if bc.decode(bound, bar=_SELF_GAP_DEDUP_COS):
            return                            # the bound pattern is already a held concept — not a fresh metaphor
        seen.add(pair)
        self.substrate.energy = max(0.0, float(self.substrate.energy) - _SELF_GAP_ENERGY_COST)
        key = f"{a}⊛{b}"
        try:
            bc.plant_node(key, bound)         # the metaphor enters the wave — resonates again or atrophies
        except Exception:
            return
        try:
            self._emit_event("bind_insight", {"a": str(a), "b": str(b), "metaphor": key})
        except Exception:
            swallowed()
        # VERBALIZE — the LLM speaks the bound concept into words (the parents → a fresh image), the way
        # scout voices a surfaced gap: the synthesis came from the WAVE, the LLM only puts it into language.
        # Best-effort, gated on the oracle being free + the shared voice cooldown so metaphors punctuate.
        try:
            import time as _t
            from process.open_question import QUESTION_COOLDOWN_S
            if (self._llm_active() and not self._llm_busy()
                    and _t.time() - float(getattr(self, "_last_question_ts", 0.0)) >= QUESTION_COOLDOWN_S):
                na, nb = self.graph.get_node(int(a)), self.graph.get_node(int(b))   # parents = graph nodes
                if na is not None and nb is not None and (na.text or "") and (nb.text or ""):
                    prompt = (f"Свяжи метафорически, неожиданно: «{na.text[:140]}» и «{nb.text[:140]}». "
                              "Один короткий свежий образ, рождённый из их сочетания — НЕ объяснение и не "
                              "«это как…». От первого лица или безлично, одной фразой, без кавычек.")
                    text = self.llm_gateway.chat(
                        prompt, self.substrate, self.loop.state,
                        graph=None, text_encoder=None, rag_top_k=0, runtime=self).strip()
                    if text:
                        mid = self.graph.add_node(
                            text[:300], node_type="bind_metaphor", topic="metaphor",
                            extras={"a": str(a), "b": str(b), "via": "wave_synthesis"})
                        try:
                            self._ingest_autonomic_to_wave([mid], source="scout_seed")
                        except Exception:
                            swallowed()
                        self._last_question_ts = _t.time()
                        self._emit_event("metaphor", {"text": text[:400], "node_id": int(mid)})
        except Exception:
            swallowed()

    def _maybe_role_bridge(self, text: str) -> None:
        """Structural analogy in the drift (docs/relational-topology.md) — the FORM counterpart of
        `_maybe_bind_insight`'s phase-distance synthesis. From the drifting thought take a role-bearing word
        and find its ROLE-MATE in another domain (`role_match`: same topological role, embedding-far) — папа →
        солнце. The mate's carrier node surfaces into the wave as a spontaneous structural analogy: «думал о
        папе — всплыло солнце, та же роль». This drifts by FORM (the topology channel), orthogonal to the
        causal/semantic wander above (which moves by meaning) and to bind_insight (which binds by phase
        distance). Gated like a self-gap — energy + dedup — so it punctuates and converges, not loops."""
        try:
            from process.role_topology import role_match, role_class, _tokens, transfer_relations
        except Exception:
            return
        if float(getattr(self.substrate, "energy", 1.0)) < _SELF_GAP_ENERGY_FLOOR:
            return                                   # exhausted → don't wander
        src = mate = None
        toks = _tokens(text)
        for w in toks:
            ctx = [t for t in toks if t != w]        # co-present words pick w's active SENSE (polysemy)
            ms = role_match(self, w, k=2, context=ctx)
            if ms:
                src, mate = w, ms[0][0]              # a role-mate in another domain (star/degree class match)
                break
        if mate is None:
            return                                   # no role-mate for this thought — nothing to bridge to
        seen = getattr(self, "_role_bridge_seen", None)
        if seen is None:
            seen = self._role_bridge_seen = set()
        pair = tuple(sorted((src, mate)))
        if pair in seen:
            return                                   # already bridged this pair — converge, don't loop
        # Surface a carrier node holding the role-mate word — via the word→node index, not an O(all nodes)
        # scan (F11 «one walk», the same fix as chat recall; nodes_with_words returns live, type-filtered ids).
        carriers = self.graph.nodes_with_words([mate], types=("user_message", "baddle_response", "wave_response"))
        if not carriers:
            return                                   # nothing holds the mate — nothing to surface
        cnid = carriers[0]
        seen.add(pair)
        self.substrate.energy = max(0.0, float(self.substrate.energy) - _SELF_GAP_ENERGY_COST)
        # PERSIST the bridge — the analogy found at rest becomes a `role_kin` graph edge, so a later recall
        # pulls «папа↔столица by role» directly instead of re-deriving it. This is the TOPOLOGY connection
        # (orthogonal to the embedder), not the Hebb hub it was once mistaken for — the связь между вещами is
        # kept on purpose (Igor «сохранится ли связь на потом»). Index lookup again, not a node scan.
        src_carriers = self.graph.nodes_with_words([src])
        if src_carriers and src_carriers[0] != cnid:
            self.graph.add_edge(src_carriers[0], cnid, "role_kin")
        try:
            self._ingest_autonomic_to_wave([cnid], source="scout_seed")
        except Exception:
            swallowed()
        try:
            self._emit_event("role_bridge", {"src": src, "mate": mate, "node_id": int(cnid)})
        except Exception:
            swallowed()
        # RICHNESS TRANSFER (Gentner structure-mapping) — папа inherits солнце's RELATIONS, not its bodies.
        # transfer_relations carries the analogue's relation-neighbours (греет/освещает; drops земля/марс); each
        # is planted as a belief_core EDGE папа→relation, so the FORM «X греет» surfaces from папа via
        # causal_completion → reaches S2 in recall FOR FREE (transfer_wave_probe: the wave subsumes the explicit
        # S2-food). An EDGE, not a «папа греет» fact node → no false-fact pollution. The relation is also
        # planted as a node so the causal drift can land on it.
        try:
            bc = getattr(self.substrate, "belief_core", None)
            rels = sorted(transfer_relations(self, mate)) if bc is not None else []
            if rels:
                emb_src = self.text_encoder.encode(src)
                for rel in rels[:3]:               # a few predicates, not a flood
                    emb_rel = self.text_encoder.encode(rel)
                    bc.plant_belief(rel, emb_rel)              # a landable attractor for the relation
                    bc.plant_relation(emb_src, emb_rel)        # папа → relation (the analogical edge)
                self._emit_event("richness_transfer", {"concept": src, "from": mate, "relations": rels[:3]})
        except Exception:
            swallowed()
        # VOICE the structural analogy — the «взрыв мозга»: baddle says «X in one world plays the same role as
        # Y in another», reaching a role-mate from MEMORY the held portrait didn't contain. Like the metaphor in
        # `_maybe_bind_insight`, but the bridge is by ROLE/form (topology), not phase-distance — a deliberate
        # cross-domain analogy. Gated on the shared voice cooldown + LLM free, so it punctuates RARELY (analogy
        # «когда неочевидно», not every drift — same spirit as the recall-side `_input_settled` gate).
        try:
            import time as _t
            from process.open_question import QUESTION_COOLDOWN_S
            if (self._llm_active() and not self._llm_busy()
                    and _t.time() - float(getattr(self, "_last_question_ts", 0.0)) >= QUESTION_COOLDOWN_S):
                cls = role_class(self, src) or "роль"
                prompt = (f"«{src}» и «{mate}» — из РАЗНЫХ миров, но играют ОДНУ структурную роль ({cls} — тот, "
                          "кто держит свою конфигурацию). Скажи это одним свежим образом: аналогия по ФОРМЕ "
                          "отношений, а не по смыслу слов. Одной фразой, без кавычек, без «это как».")
                text = self.llm_gateway.chat(
                    prompt, self.substrate, self.loop.state,
                    graph=None, text_encoder=None, rag_top_k=0, runtime=self).strip()
                if text:
                    mid = self.graph.add_node(text[:300], node_type="role_analogy", topic="analogy",
                                              extras={"src": src, "mate": mate, "via": "role_bridge"})
                    try:
                        self._ingest_autonomic_to_wave([mid], source="scout_seed")
                    except Exception:
                        swallowed()
                    self._last_question_ts = _t.time()
                    self._emit_event("role_analogy",
                                     {"src": src, "mate": mate, "text": text[:400], "node_id": int(mid)})
        except Exception:
            swallowed()
        return

    def _edge_sharpness_outlier(self, sharp: float) -> bool:
        """Is THIS causal edge's sharpness an outlier-high over the running distribution of
        edge-sharpness the drift has met? Substrate-relative mean+kσ with the same judge-then-
        absorb EMA the flow line uses (process/open_question._input_breaks_flow) — no magic
        floor. Cold/young → absorb a few first (no outlier yet) so it can't fire before it
        knows its own scale. So a self-gap is born only on a CRISP causal edge, not a vague
        half-match — the substrate learns where it's confident enough to feel a clean hole."""
        m = getattr(self, "_edge_sharp_mean", None)
        if m is None:
            self._edge_sharp_mean, self._edge_sharp_m2, self._edge_sharp_n = sharp, sharp ** 2, 1
            return False
        var = max(0.0, float(self._edge_sharp_m2) - m * m)
        n = int(getattr(self, "_edge_sharp_n", 1))
        fa = 0.9                                   # slow EMA — judge against the settled scale, then absorb
        self._edge_sharp_mean = fa * m + (1.0 - fa) * sharp
        self._edge_sharp_m2 = fa * float(self._edge_sharp_m2) + (1.0 - fa) * sharp ** 2
        self._edge_sharp_n = n + 1
        if n < 3:                                  # still settling — a couple of edges to learn the scale
            return False
        return sharp > m + 1.0 * var ** 0.5        # 1σ outlier-high → a clean, confident edge
