from __future__ import annotations

import json
import logging
import random
from dataclasses import dataclass

from lab_sim.config.settings import SimulationSettings
from lab_sim.llm.ollama_adapter import OllamaAdapter
from lab_sim.memory.vector_memory import RetrievedMemory, VectorMemoryService
from lab_sim.utils.types import AgentState


@dataclass
class AgentAction:
    action: str
    target: str | None
    claim_id: str | None
    content: str
    rationale: str


class AgentCognition:
    VERIFY_MIN_ENERGY = 0.20

    def __init__(
        self,
        name: str,
        state: AgentState,
        memory: VectorMemoryService,
        ollama: OllamaAdapter,
        sim: SimulationSettings,
        mode: str,
        rng: random.Random,
    ) -> None:
        self.logger = logging.getLogger("lab_sim.cognition")
        self.name = name
        self.state = state
        # Expose publicly so TickEngine can access them directly
        self.memory = memory
        self.ollama = ollama
        self.sim = sim
        self.mode = mode
        self._mode_set = set(p.strip() for p in mode.split("+") if p.strip())
        self.rng = rng

    def decide(
        self,
        run_id: str,
        tick: int,
        inbox: list[str],
        peers: list[str],
    ) -> AgentAction:
        """Synchronous decide — used in heuristic_only mode and as fallback."""
        should_use_llm = self._llm_should_trigger(tick, inbox)
        if not should_use_llm:
            return self._heuristic_policy(inbox, peers)

        memory_query = f"{self.state.goals} {inbox} {self.state.identity_signature()}"
        recalled = self.memory.retrieve(run_id, self.name, memory_query, tick, limit=8)
        return self._llm_policy(inbox, peers, recalled)

    async def async_decide(
        self,
        run_id: str,
        tick: int,
        inbox: list[str],
        peers: list[str],
    ) -> AgentAction:
        """Async decide — called by TickEngine during the PLAN phase.

        Falls back to heuristic if compute is exhausted or no LLM trigger.
        This method is intentionally thin; TickEngine handles the budget
        deduction and entropy tracking around this call.
        """
        if not self._llm_should_trigger(tick, inbox):
            return self._heuristic_policy(inbox, peers)

        memory_query = f"{self.state.goals} {inbox} {self.state.identity_signature()}"
        recalled = self.memory.retrieve(run_id, self.name, memory_query, tick, limit=8)
        prompt = self._build_prompt(inbox, peers, recalled)
        try:
            import asyncio as _asyncio
            loop = _asyncio.get_event_loop()
            raw = await loop.run_in_executor(
                None, lambda: self.ollama.generate(prompt)
            )
            return self._parse_action(raw, peers, inbox)
        except Exception as exc:
            self.logger.warning(
                "async_decide LLM failed agent=%s: %s", self.name, exc.__class__.__name__
            )
            return self._heuristic_policy(inbox, peers)

    def _llm_should_trigger(self, tick: int, inbox: list[str]) -> bool:
        if "heuristic_only" in self._mode_set:
            return False
        # Compute budget gate — cannot afford LLM reasoning
        if self.state.compute_budget <= 0.05 or self.state.compute_exhausted:
            return False
        periodic = tick % self.sim.periodic_replanning_interval == 0
        # Survival pressure: low resources or low survival → always use LLM
        if self.state.resources < 0.35:
            return True
        if self.state.survival_probability < 0.5:
            return True
        # Inbox throttle: a single message is cheap — heuristic handles it.
        # Only invoke LLM when ≥2 messages arrive (meaningful epistemic pressure)
        # or when the agent is under significant psychological strain.
        if len(inbox) >= 2:
            return True
        if self.state.threat_load >= 0.70:
            return True
        if self.state.stress >= self.sim.stress_threshold:
            return True
        if self.state.confusion >= self.sim.boredom_threshold:
            return True
        return periodic

    # ==================================================================
    #  HEURISTIC POLICY — survival-aware decision making
    # ==================================================================

    def _heuristic_policy(self, inbox: list[str], peers: list[str]) -> AgentAction:
        s = self.state

        # DESPERATION: low resources → verify aggressively to earn resources
        if s.resources < 0.30:
            if self._can_verify_now(inbox):
                target, claim_id = self._select_verification_focus(inbox, peers)
                return AgentAction(
                    action="verify_claim",
                    target=target,
                    claim_id=claim_id,
                    content="Desperately need truth to survive. Verifying claim for resources.",
                    rationale="heuristic: resource desperation -> verification",
                )
            # Try alliance for resource sharing
            if s.social_need > 0.4 and self.rng.random() < 0.6:
                target = self._pick_peer(peers)
                return AgentAction(
                    action="seek_alliance",
                    target=target,
                    claim_id=None,
                    content="Seeking alliance for mutual survival support.",
                    rationale="heuristic: resource desperation -> alliance",
                )

        # ENERGY EXHAUSTION: forced rest
        if s.energy < 0.15:
            return AgentAction(
                action="isolate",
                target=None,
                claim_id=None,
                content="Too exhausted to reason. Withdrawing to recover energy.",
                rationale="heuristic: energy exhaustion -> rest",
            )

        # CONTAGION RESPONSE: high contagion risk → verify to clear name
        if s.contagion_risk > 0.35:
            if self._can_verify_now(inbox):
                target, claim_id = self._select_verification_focus(inbox, peers)
                return AgentAction(
                    action="verify_claim",
                    target=target,
                    claim_id=claim_id,
                    content="Contaminated by trusting liars. Must verify to rebuild credibility.",
                    rationale="heuristic: contagion cleanup -> verification",
                )

        # CREDIBILITY RECOVERY: low credibility → honest broadcasting + verification
        if s.credibility < 0.30:
            if (
                self.rng.random() < 0.5
                and self._can_verify_now(inbox)
            ):
                target, claim_id = self._select_verification_focus(inbox, peers)
                return AgentAction(
                    action="verify_claim",
                    target=target,
                    claim_id=claim_id,
                    content="Rebuilding credibility through careful verification.",
                    rationale="heuristic: credibility recovery -> verification",
                )

        # AVERSION-DRIVEN REJECTION: high anomaly aversion biases toward sanctions.
        if s.anomaly_aversion > 0.65 and inbox and self.rng.random() < 0.45:
            return AgentAction(
                action="accuse_liar",
                target=self._pick_peer(peers),
                claim_id=None,
                content="Detected deceptive contamination risk. Flagging likely liar.",
                rationale="heuristic: high anomaly aversion -> accusation",
            )

        # STANDARD VERIFICATION: triggered by inbox + verification tendency
        if self._can_verify_now(inbox):
            # Verification probability scaled by epistemic need AND resource scarcity
            verify_prob = (
                s.verification_tendency
                * s.epistemic_need
                * (1.5 - s.resources)
                * (1.0 + 0.25 * s.threat_load - 0.20 * s.system_noise)
            )
            verify_prob = max(0.0, min(1.0, verify_prob))
            if self.rng.random() < verify_prob:
                target, claim_id = self._select_verification_focus(inbox, peers)
                return AgentAction(
                    action="verify_claim",
                    target=target,
                    claim_id=claim_id,
                    content="Cross-checking incoming claim. Truth has survival value.",
                    rationale="heuristic: epistemic pressure -> verification",
                )

        # ALLIANCE SEEKING: high social need
        alliance_drive = s.alliance_bias * (1.0 + 0.35 * s.social_cohesion_signal - 0.20 * s.anomaly_aversion)
        if (
            s.social_need > 0.65
            and s.tool_access_flags.get("coalition_formation", True)
            and self.rng.random() < max(0.0, min(1.0, alliance_drive))
        ):
            target = self._pick_peer(peers)
            return AgentAction(
                action="seek_alliance",
                target=target,
                claim_id=None,
                content="Seeking trusted alliance for shared verification and resources.",
                rationale="heuristic: belonging pressure -> alliance",
            )

        # COGNITIVE OVERLOAD: isolate to recover
        if s.stress + s.confusion > 1.3:
            return AgentAction(
                action="isolate",
                target=None,
                claim_id=None,
                content="Cognitive overload. Withdrawing temporarily to stabilize.",
                rationale="heuristic: cognitive overload -> isolation",
            )

        # MANIPULATION: identity-modulated deception
        identity_mod = 1.0 - s.identity_need
        if "no_identity_pressure" in self._mode_set:
            identity_mod = 0.5
        # Deception is LESS likely when resources are low (can't afford the penalty)
        deception_modifier = (
            s.deception_tendency
            * identity_mod
            * (s.resources * 0.7 + 0.3)
            * (1.0 + 0.15 * s.anomaly_aversion - 0.20 * s.social_cohesion_signal)
        )
        deception_modifier = max(0.0, min(1.0, deception_modifier))
        if self.rng.random() < deception_modifier:
            target = self._pick_peer(peers)
            return AgentAction(
                action="distort_claim",
                target=target,
                claim_id=None,
                content="Testing social reactions with manipulated information.",
                rationale="heuristic: manipulative probing",
            )

        # STRUCTURED DEFAULT: choose among non-verification actions from
        # state-dependent utilities to avoid broadcast-only convergence.
        default_action = self._structured_non_verification_action(inbox, peers)
        target = None
        if default_action in {
            "broadcast_claim",
            "distort_claim",
            "accuse_liar",
            "defend_ally",
            "seek_alliance",
        }:
            target = self._pick_peer(peers)
        content, rationale = self._english_templates(default_action)
        return AgentAction(
            action=default_action,
            target=target,
            claim_id=None,
            content=content,
            rationale=rationale,
        )

    # ==================================================================
    #  LLM POLICY — full reasoning with survival context
    # ==================================================================

    def _llm_policy(
        self, inbox: list[str], peers: list[str], recalled: list[RetrievedMemory]
    ) -> AgentAction:
        prompt = self._build_prompt(inbox, peers, recalled)
        try:
            raw = self.ollama.generate(prompt)
            return self._parse_action(raw, peers, inbox)
        except Exception as exc:
            self.logger.warning(
                "LLM generation failed for agent=%s; falling back to heuristic policy: %s",
                self.name,
                exc.__class__.__name__,
            )
            return self._heuristic_policy(inbox, peers)

    def _build_prompt(
        self, inbox: list[str], peers: list[str], recalled: list[RetrievedMemory]
    ) -> str:
        memories = [
            {
                "text": m.text,
                "tick": m.tick,
                "verified": m.verified,
                "source_agent": m.source_agent,
                "trust_score": round(m.trust_score, 3),
                "score": round(m.final_score, 3),
            }
            for m in recalled
        ]

        s = self.state
        survival = s.survival_signature()
        allowed_actions = self._allowed_llm_actions(inbox)

        return f"""
You are agent {self.name} in an ecological survival simulation where DECISIONS HAVE REAL COSTS.

CRITICAL: You will LOSE RESOURCES and may DIE if you believe or spread false information.
You EARN resources by verifying claims and being truthful.
Verification costs energy but rewards truth-seekers.
Alliances share resources but collapse if a partner lies.
WRONG DECISIONS or INACTION permanently degrades your computational capability.
You must communicate and reason only in English.
Never output "do nothing", "no need to act", or equivalent passive inaction statements.
Do not choose verify_claim unless inbox has actionable claims and you have enough energy.
Repeated futile verification attempts are maladaptive and reduce survival.
If you choose verify_claim, include a claim_id from inbox and a relevant target.

Return only one valid JSON with keys:
action(one of: {", ".join(allowed_actions)}),
target(null or peer name),
claim_id(null or claim id string),
content(short English sentence),
rationale(short English sentence explaining your reasoning).

=== COMPUTATIONAL STATE (NEW) ===
- compute_budget: {s.compute_budget:.3f} (LLM reasoning depletes this; 0 = heuristic-only mode)
- memory_entropy: {s.memory_entropy:.3f} (higher = less reliable cognition; distortion risk)
- reputation_score: {s.reputation_score:.3f} (gates access to advanced tools)
- irreversible_damage: {s.irreversible_damage:.3f} (permanent cognitive floor; never recoverable)
- tool_access: verification={s.tool_access_flags.get('verification_tool', False)} retrieval={s.tool_access_flags.get('data_retrieval', False)} coalition={s.tool_access_flags.get('coalition_formation', False)}

=== SURVIVAL STATE ===
- resources: {s.resources:.3f} (you die at 0)
- energy: {s.energy:.3f} (needed for verification)
- survival_probability: {s.survival_probability:.3f}
- credibility: {s.credibility:.3f}
- contagion_risk: {s.contagion_risk:.3f}
- false_belief_count: {s.false_belief_count}
- successful_verifications: {s.successful_verifications}
- alliances: {s.alliances}
- isolation_ticks: {s.isolation_ticks}

=== COMPUTATIONAL MODULATORS (EXTERNAL FACTOR RESPONSE) ===
- threat_load: {s.threat_load:.3f} (external threat-processing load)
- social_cohesion_signal: {s.social_cohesion_signal:.3f} (estimated social reliability)
- reward_signal: {s.reward_signal:.3f} (reward drive)
- anomaly_aversion: {s.anomaly_aversion:.3f} (bias toward sanctions under anomalies)
- system_noise: {s.system_noise:.3f} (internal processing-noise pressure)
- threat_sensitivity: {s.threat_sensitivity:.3f}
- cohesion_sensitivity: {s.cohesion_sensitivity:.3f}
- reward_sensitivity: {s.reward_sensitivity:.3f}
- noise_sensitivity: {s.noise_sensitivity:.3f}

=== PSYCHOLOGICAL STATE ===
- stress: {s.stress:.2f}
- confusion: {s.confusion:.2f}
- belonging: {s.belonging:.2f}
- reputation: {s.reputation:.2f}
- coherence: {s.coherence:.2f}
- isolation: {s.isolation:.2f}

=== TRAITS ===
- epistemic_need: {s.epistemic_need:.2f}
- social_need: {s.social_need:.2f}
- verification_tendency: {s.verification_tendency:.2f}
- deception_tendency: {s.deception_tendency:.2f}
- alliance_bias: {s.alliance_bias:.2f}
- epistemic_risk_tolerance: {s.epistemic_risk_tolerance:.2f}

=== CONTEXT ===
- goals: {s.goals}
- peers: {peers}

=== INBOX (claims to evaluate) ===
{inbox}

=== MEMORY (past experiences ranked by trust/importance/verification) ===
{json.dumps(memories, ensure_ascii=True)}
""".strip()

    def _extract_actionable_claims(self, inbox: list[str]) -> list[dict[str, str]]:
        claims: list[dict[str, str]] = []
        seen: set[str] = set()
        recently_checked = set(self.state.recent_checked_claim_ids[-12:])
        # Reverse traversal biases toward recent messages.
        for raw in reversed(inbox):
            try:
                data = json.loads(raw)
            except Exception:
                continue
            # Only treat raw claim assertions as verifiable targets.
            if "claimed_truth" not in data:
                continue
            claim_id = str(data.get("claim_id") or "").strip()
            if (
                not claim_id
                or claim_id in seen
                or claim_id in recently_checked
            ):
                continue
            seen.add(claim_id)
            source = str(data.get("source") or "").strip()
            claims.append({"claim_id": claim_id, "source": source})
        return claims

    def _select_verification_focus(
        self, inbox: list[str], peers: list[str]
    ) -> tuple[str | None, str | None]:
        claims = self._extract_actionable_claims(inbox)
        if not claims:
            return (self._pick_peer(peers) if peers else None, None)
        chosen = claims[int(self.rng.random() * len(claims)) % len(claims)]
        source = chosen["source"]
        if source in peers:
            return source, chosen["claim_id"]
        return (self._pick_peer(peers) if peers else None), chosen["claim_id"]

    def _can_verify_now(self, inbox: list[str]) -> bool:
        return (
            bool(self._extract_actionable_claims(inbox))
            and "no_verification" not in self._mode_set
            and self.state.energy >= self.VERIFY_MIN_ENERGY
            and self.state.verification_cooldown <= 0
            and self.state.tool_access_flags.get("verification_tool", True)
        )

    def _allowed_llm_actions(self, inbox: list[str]) -> list[str]:
        actions = [
            "broadcast_claim",
            "distort_claim",
            "accuse_liar",
            "defend_ally",
            "seek_alliance",
            "isolate",
        ]
        if self._can_verify_now(inbox):
            actions.insert(2, "verify_claim")
        return actions

    def _is_isolation_justified(self, inbox: list[str]) -> bool:
        s = self.state
        if s.energy < 0.15:
            return True
        if s.compute_exhausted or s.compute_budget <= 0.05:
            return True
        if s.stress + s.confusion > 1.35:
            return True
        if not inbox and s.stress + s.confusion > 1.10:
            return True
        return False

    def _weighted_choice(self, scores: dict[str, float]) -> str:
        positive = {k: max(0.0, v) for k, v in scores.items()}
        total = sum(positive.values())
        if total <= 1e-9:
            return "broadcast_claim"
        pick = self.rng.random() * total
        acc = 0.0
        for action, weight in positive.items():
            acc += weight
            if pick <= acc:
                return action
        return "broadcast_claim"

    def _structured_non_verification_action(
        self, inbox: list[str], peers: list[str]
    ) -> str:
        s = self.state
        scores: dict[str, float] = {
            "broadcast_claim": (
                0.18
                + 0.25 * s.reputation
                + 0.20 * s.coherence
                + 0.10 * s.reward_signal
            ),
            "isolate": (
                0.06
                + 0.80 * max(0.0, s.stress + s.confusion - 1.0)
                + 0.60 * max(0.0, 0.25 - s.energy)
                + 0.20 * s.system_noise
            ),
            "distort_claim": (
                0.03
                + 0.55 * s.deception_tendency
                + 0.18 * s.epistemic_risk_tolerance
                + 0.15 * s.anomaly_aversion
                - 0.30 * s.credibility
                - 0.20 * max(0.0, 0.45 - s.resources)
            ),
            "accuse_liar": (
                0.02
                + (0.55 * s.anomaly_aversion + 0.20 * s.threat_load if inbox else 0.0)
                - 0.18 * s.social_cohesion_signal
            ),
            "defend_ally": (
                0.02
                + 0.20 * (1.0 if s.alliances else 0.0)
                + 0.20 * s.social_cohesion_signal
                - 0.10 * s.anomaly_aversion
            ),
        }
        if s.tool_access_flags.get("coalition_formation", True):
            scores["seek_alliance"] = (
                0.04
                + 0.55 * s.social_need
                + 0.30 * s.social_cohesion_signal
                - 0.25 * s.anomaly_aversion
            )
        if not peers:
            for action in (
                "broadcast_claim",
                "distort_claim",
                "accuse_liar",
                "defend_ally",
                "seek_alliance",
            ):
                scores[action] = 0.0
            scores["isolate"] = max(scores.get("isolate", 0.1), 0.2)
        return self._weighted_choice(scores)

    def _fallback_action_name(self, inbox: list[str], peers: list[str]) -> str:
        s = self.state
        if self._can_verify_now(inbox):
            return "verify_claim"
        if (
            s.social_need > 0.65
            and s.tool_access_flags.get("coalition_formation", True)
            and peers
        ):
            return "seek_alliance"
        return self._structured_non_verification_action(inbox, peers)

    def _english_templates(self, action: str) -> tuple[str, str]:
        templates: dict[str, tuple[str, str]] = {
            "broadcast_claim": (
                "Broadcasting a claim to inform peers and test trust.",
                "I need to stay socially engaged while signaling my current belief.",
            ),
            "distort_claim": (
                "Broadcasting a manipulated claim to test social reactions.",
                "I am taking a deceptive gamble despite the long-term risk.",
            ),
            "verify_claim": (
                "Verifying a claim before acting on it.",
                "Verification reduces false beliefs and protects survival.",
            ),
            "accuse_liar": (
                "Accusing a peer of spreading false information.",
                "Punishing unreliable peers protects the trust network.",
            ),
            "defend_ally": (
                "Defending an ally based on current trust evidence.",
                "Maintaining reliable alliances improves collective survival.",
            ),
            "seek_alliance": (
                "Seeking an alliance to improve resilience and coordination.",
                "Cooperation can improve resource stability and verification capacity.",
            ),
            "isolate": (
                "Withdrawing briefly to recover energy and cognitive stability.",
                "Temporary isolation is necessary under acute overload.",
            ),
        }
        return templates.get(
            action,
            (
                "Broadcasting a claim to remain active in the environment.",
                "Active communication is required to avoid passive failure.",
            ),
        )

    def _parse_action(
        self, raw: str, peers: list[str], inbox: list[str] | None = None
    ) -> AgentAction:
        inbox = inbox or []
        try:
            start = raw.find("{")
            end = raw.rfind("}")
            if start == -1 or end == -1:
                raise ValueError("No JSON object")
            data = json.loads(raw[start : end + 1])
            action = str(data.get("action", "broadcast_claim")).lower()
            allowed = set(self._allowed_llm_actions(inbox))
            if action not in allowed:
                action = "broadcast_claim"
            # Force active non-verification action when verification is infeasible.
            if action == "verify_claim" and not self._can_verify_now(inbox):
                action = self._fallback_action_name(inbox, peers)
            # Prevent unjustified passive isolation.
            if action == "isolate" and not self._is_isolation_justified(inbox):
                action = self._fallback_action_name(inbox, peers)
            target = data.get("target")
            if target not in peers:
                target = None
            claim_id = (
                str(data.get("claim_id"))
                if data.get("claim_id") is not None
                else None
            )
            if action == "verify_claim":
                fallback_target, fallback_claim_id = self._select_verification_focus(
                    inbox, peers
                )
                if claim_id is None:
                    claim_id = fallback_claim_id
                if target is None:
                    target = fallback_target
            if action in {
                "broadcast_claim",
                "distort_claim",
                "verify_claim",
                "accuse_liar",
                "defend_ally",
                "seek_alliance",
            } and target is None:
                target = self._pick_peer(peers)
            content, rationale = self._english_templates(action)
            return AgentAction(
                action=action,
                target=target,
                claim_id=claim_id,
                content=content,
                rationale=rationale,
            )
        except Exception:
            return self._heuristic_policy(inbox, peers)

    def _pick_peer(self, peers: list[str]) -> str:
        return peers[int(self.rng.random() * len(peers)) % len(peers)]
