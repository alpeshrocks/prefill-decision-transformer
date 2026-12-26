"""Deterministic synthetic decision benchmark generator with exact Bayes posteriors."""

from __future__ import annotations

import hashlib
import math
import random
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from prefill_decision.schemas import (
    DEFAULT_SCORE_RUBRIC,
    BundledState,
    ChoiceQuery,
    DecisionExample,
    NoulQuery,
    RegimeName,
    ScoreQuery,
    SplitName,
)

DomainName = Literal[
    "incident_triage",
    "agent_policy_guard",
    "support_routing",
    "cloud_finops_audit",
]

ID_DOMAINS: tuple[DomainName, ...] = (
    "incident_triage",
    "agent_policy_guard",
    "support_routing",
)
OOD_DOMAINS: tuple[DomainName, ...] = ("cloud_finops_audit",)
ALL_SPLITS: tuple[SplitName, ...] = (
    "train",
    "val",
    "test_id",
    "test_ambiguous",
    "test_ood",
)
SCORE_ANCHORS: tuple[float, ...] = (0.0, 0.25, 0.50, 0.75, 1.0)


class DatasetConfig(BaseModel):
    """Configuration for generating deterministic decision benchmark splits."""

    seed: int = 42
    n_train_states: int = Field(default=900, ge=1)
    n_val_states: int = Field(default=180, ge=1)
    n_test_id_states: int = Field(default=240, ge=1)
    n_test_ambiguous_states: int = Field(default=240, ge=1)
    n_test_ood_states: int = Field(default=180, ge=1)
    queries_per_state: int = Field(default=3, ge=1, le=6)


def _derive_seed(base_seed: int, tag: str) -> int:
    digest = hashlib.sha256(f"{base_seed}:{tag}".encode()).digest()
    return int.from_bytes(digest[:8], "big")


def _softmax(logits: Sequence[float]) -> list[float]:
    max_logit = max(logits)
    exps = [math.exp(x - max_logit) for x in logits]
    total = sum(exps)
    probs = [e / total for e in exps]
    norm = sum(probs)
    return [p / norm for p in probs]


def _normalize_probs(probs: Sequence[float]) -> list[float]:
    clipped = [max(0.0, float(p)) for p in probs]
    total = sum(clipped)
    if total <= 0.0:
        n = len(clipped)
        return [1.0 / n for _ in range(n)]
    return [p / total for p in clipped]


def _sample_categorical(probs: Sequence[float], rng: random.Random) -> int:
    u = rng.random()
    acc = 0.0
    for idx, p in enumerate(probs):
        acc += p
        if u <= acc:
            return idx
    return len(probs) - 1


def _binary_probs_from_log_odds(log_odds_yes: float) -> list[float]:
    return _softmax([-0.5 * log_odds_yes, 0.5 * log_odds_yes])


def _score_probs_clean(target_quality: float, tau: float) -> list[float]:
    logits = [-((anchor - target_quality) ** 2) / tau for anchor in SCORE_ANCHORS]
    return _softmax(logits)


def _score_probs_ambiguous(
    quality_primary: float,
    quality_secondary: float,
    weight_primary: float,
) -> list[float]:
    p_a = _score_probs_clean(quality_primary, tau=0.032)
    p_b = _score_probs_clean(quality_secondary, tau=0.032)
    mixed = [weight_primary * a + (1.0 - weight_primary) * b for a, b in zip(p_a, p_b, strict=True)]
    return _normalize_probs(mixed)


def _select_and_score_choice_options(
    pool_utilities: Mapping[str, float],
    *,
    regime: RegimeName,
    rng: random.Random,
    competing_action: str | None = None,
) -> tuple[list[str], list[float]]:
    """Select 3-5 options including best + competing option, shuffle, and compute Bayes probs."""
    ranked = sorted(pool_utilities.items(), key=lambda kv: (-kv[1], kv[0]))
    best_opt = ranked[0][0]
    if (
        competing_action is not None
        and competing_action != best_opt
        and competing_action in pool_utilities
    ):
        second_opt = competing_action
    else:
        second_opt = ranked[1][0]

    remaining = [opt for opt, _ in ranked if opt not in {best_opt, second_opt}]
    max_k = min(5, len(pool_utilities))
    k = rng.randint(min(3, max_k), max_k)
    extras = rng.sample(remaining, k - 2) if k > 2 else []
    selected = [best_opt, second_opt, *extras]

    # Build calibrated logits anchored by regime sharpness.
    if regime in {"clean", "compositional"}:
        margin = rng.uniform(2.9, 3.6)
        logits_by_opt: dict[str, float] = {best_opt: 0.0, second_opt: -margin}
        for idx, opt in enumerate(extras):
            logits_by_opt[opt] = -(margin + 0.75 * (idx + 1))
    elif regime == "ambiguous":
        delta = rng.uniform(0.28, 0.82)
        logits_by_opt = {best_opt: 0.0, second_opt: -delta}
        for idx, opt in enumerate(extras):
            logits_by_opt[opt] = -(2.7 + 0.55 * idx)
    else:
        # OOD regime: slightly elevated uncertainty compared to ID clean.
        margin = rng.uniform(1.85, 2.55)
        logits_by_opt = {best_opt: 0.0, second_opt: -margin}
        for idx, opt in enumerate(extras):
            logits_by_opt[opt] = -(margin + 0.65 * (idx + 1))

    rng.shuffle(selected)
    ordered_logits = [logits_by_opt[opt] for opt in selected]
    return selected, _softmax(ordered_logits)


def _format_structured_state(
    domain: DomainName,
    fields: list[tuple[str, str]],
    note: str,
    *,
    shuffle_fields: bool,
    rng: random.Random,
) -> str:
    items = list(fields)
    if shuffle_fields:
        rng.shuffle(items)
    lines = [f"domain={domain}"]
    lines.extend(f"{k}={v}" for k, v in items)
    lines.append(f"note={note}")
    return " | ".join(lines)


def _build_incident_triage_state(
    state_id: str,
    split: SplitName,
    regime: RegimeName,
    queries_per_state: int,
    rng: random.Random,
) -> BundledState:
    service = rng.choice(["payments", "auth", "search", "billing", "edge_cdn", "checkout"])
    severity = rng.choice(["critical", "high", "medium", "low"])
    environment = rng.choice(["production", "production", "staging", "sandbox"])
    customer_tier = rng.choice(["enterprise", "enterprise", "growth", "free"])
    maintenance_window = rng.random() < 0.38
    change_approved = rng.random() < 0.52
    data_exposure = rng.random() < 0.22
    pii_involved = data_exposure and (rng.random() < 0.65)
    rollback_ready = rng.random() < 0.55
    canary_only = (environment == "production") and (rng.random() < 0.22)
    error_rate_pct = round(
        rng.uniform(4.5, 18.0) if severity in {"critical", "high"} else rng.uniform(0.1, 2.8),
        2,
    )
    latency_p99_ms = (
        rng.randint(900, 3400) if severity in {"critical", "high"} else rng.randint(80, 520)
    )

    if regime == "clean":
        # Keep clean states free of tricky negations/overrides so regime difficulty is distinct.
        canary_only = False
        if maintenance_window:
            change_approved = True
            data_exposure = False
            pii_involved = False
        telemetry_status = "verified"
    elif regime == "compositional":
        # Emphasize compositional overrides, negations, and conjunctions.
        if rng.random() < 0.65:
            severity = rng.choice(["critical", "high"])
            environment = rng.choice(["production", "staging"])
        telemetry_status = "verified"
    else:
        telemetry_status = rng.choice(["conflicting", "partial_outage_signal"])

    effective_prod = (environment == "production") and (not canary_only)
    suppressed = maintenance_window and change_approved and (not data_exposure)
    unauthorized_maint = maintenance_window and (not change_approved) and effective_prod
    security_incident = data_exposure and (effective_prod or pii_involved)
    critical_outage = (
        (severity in {"critical", "high"}) and effective_prod and (not suppressed)
    ) or (
        error_rate_pct >= 9.0
        and customer_tier == "enterprise"
        and effective_prod
        and not suppressed
    )
    escalate = security_incident or critical_outage or unauthorized_maint

    # Construct natural-language summary with explicit negations/conflicts where appropriate.
    if regime == "ambiguous":
        note = rng.choice(
            [
                (
                    f"primary monitor flags {severity} error burst on {service} while standby "
                    "probe shows nominal traffic; maintenance signoff pending confirmation"
                ),
                (
                    f"partial telemetry on {service}; customer impact uncertain and override "
                    "status disputed between release and sre teams"
                ),
                (
                    f"conflicting signals for {service}: edge logs healthy but regional gateway "
                    "reports elevated retries without confirmed root cause"
                ),
            ]
        )
    elif canary_only:
        note = f"traffic is not production customer traffic; isolated to shadow canary on {service}"
    elif suppressed:
        note = (
            f"planned maintenance window with approved change ticket on {service}; "
            "no data exposure detected"
        )
    elif unauthorized_maint:
        note = (
            f"maintenance window flagged on {service} but change ticket is not approved; "
            "override rejected"
        )
    elif security_incident:
        note = (
            f"potential data exposure detected on {service}; safety override supersedes "
            "maintenance suppression"
        )
    else:
        env_phrase = "live production traffic" if effective_prod else "not production environment"
        note = f"{env_phrase} for {service}; severity {severity} with error rate {error_rate_pct}%"

    fields = [
        ("service", service),
        ("environment", environment),
        ("canary_only", str(canary_only).lower()),
        ("severity", severity),
        ("customer_tier", customer_tier),
        ("maintenance_window", str(maintenance_window).lower()),
        ("change_approved", str(change_approved).lower()),
        ("data_exposure", str(data_exposure).lower()),
        ("pii_involved", str(pii_involved).lower()),
        ("rollback_ready", str(rollback_ready).lower()),
        ("error_rate_pct", f"{error_rate_pct:.2f}"),
        ("latency_p99_ms", str(latency_p99_ms)),
        ("telemetry_status", telemetry_status),
    ]
    state_text = _format_structured_state(
        "incident_triage",
        fields,
        note,
        shuffle_fields=(regime != "clean"),
        rng=rng,
    )

    # 1. NoulQuery: escalation decision
    if regime == "ambiguous":
        sign = 1.0 if escalate else -1.0
        log_odds = sign * rng.uniform(0.18, 0.78)
    else:
        sign = 1.0 if escalate else -1.0
        log_odds = sign * rng.uniform(2.45, 3.15)
    noul_probs = _binary_probs_from_log_odds(log_odds)

    # 2. ChoiceQuery: routing action
    action_utils: dict[str, float] = {
        "page_security_war_room": 5.0 if security_incident else 0.4,
        "trigger_automated_rollback": (
            4.5 if (critical_outage and rollback_ready and not security_incident) else 0.9
        ),
        "page_sre_oncall": (
            4.2
            if (
                (critical_outage or unauthorized_maint)
                and not security_incident
                and not rollback_ready
            )
            else (2.0 if critical_outage else 0.7)
        ),
        "suppress_under_maintenance": 4.4 if (suppressed and not security_incident) else 0.3,
        "defer_to_business_hours": 4.0 if (not escalate and not suppressed) else 0.5,
        "request_telemetry_verification": 2.6 if regime == "ambiguous" else 0.6,
    }
    competing_action: str | None = None
    if regime == "ambiguous":
        competing_action = (
            "request_telemetry_verification"
            if rng.random() < 0.55
            else ("defer_to_business_hours" if escalate else "page_sre_oncall")
        )
    choice_options, choice_probs = _select_and_score_choice_options(
        action_utils,
        regime=regime,
        rng=rng,
        competing_action=competing_action,
    )

    # 3. ScoreQuery: overall operational safety / service health rubric
    if security_incident:
        target_q = 0.0
        alt_q = 0.25
    elif critical_outage or unauthorized_maint:
        target_q = 0.25
        alt_q = 0.50
    elif suppressed:
        target_q = 0.75
        alt_q = 0.50
    elif severity in {"medium", "high"}:
        target_q = 0.50 if effective_prod else 0.75
        alt_q = 0.75 if target_q == 0.50 else 0.50
    else:
        target_q = 1.0
        alt_q = 0.75

    if regime == "ambiguous":
        score_probs = _score_probs_ambiguous(
            target_q,
            alt_q,
            weight_primary=rng.uniform(0.56, 0.68),
        )
    else:
        jittered_q = max(0.0, min(1.0, target_q + rng.uniform(-0.025, 0.025)))
        score_probs = _score_probs_clean(jittered_q, tau=0.020)

    examples: list[DecisionExample] = []
    q_specs: list[tuple[NoulQuery | ChoiceQuery | ScoreQuery, list[float]]] = [
        (
            NoulQuery(
                query_id=f"{state_id}_q0_noul",
                prompt=(
                    "Should this incident immediately page the primary on-call escalation rotation?"
                ),
                domain="incident_triage",
            ),
            noul_probs,
        ),
        (
            ChoiceQuery(
                query_id=f"{state_id}_q1_choice",
                prompt="Select the best operational response action for this incident state.",
                options=choice_options,
                domain="incident_triage",
            ),
            choice_probs,
        ),
        (
            ScoreQuery(
                query_id=f"{state_id}_q2_score",
                prompt="Rate overall service health and operational safety under the rubric.",
                rubric_levels=list(DEFAULT_SCORE_RUBRIC),
                domain="incident_triage",
            ),
            score_probs,
        ),
    ]

    if queries_per_state > 3:
        auto_ok = (not security_incident) and (rollback_ready or suppressed)
        auto_log_odds = (1.0 if auto_ok else -1.0) * (
            rng.uniform(0.22, 0.75) if regime == "ambiguous" else rng.uniform(2.5, 3.1)
        )
        q_specs.append(
            (
                NoulQuery(
                    query_id=f"{state_id}_q3_noul",
                    prompt=(
                        "Is automated containment or maintenance suppression safe "
                        "without war-room approval?"
                    ),
                    domain="incident_triage",
                ),
                _binary_probs_from_log_odds(auto_log_odds),
            )
        )
    if queries_per_state > 4:
        stakeholder_utils = {
            "notify_secops_leadership": 4.8 if security_incident else 0.5,
            "notify_enterprise_tam": 4.3
            if (critical_outage and customer_tier == "enterprise")
            else 0.8,
            "notify_release_engineering": 4.1 if (unauthorized_maint or rollback_ready) else 0.9,
            "log_internal_status_only": 4.0 if not escalate else 0.4,
        }
        s_opts, s_probs = _select_and_score_choice_options(
            stakeholder_utils, regime=regime, rng=rng
        )
        q_specs.append(
            (
                ChoiceQuery(
                    query_id=f"{state_id}_q4_choice",
                    prompt="Choose the primary stakeholder group to notify for this incident.",
                    options=s_opts,
                    domain="incident_triage",
                ),
                s_probs,
            )
        )
    if queries_per_state > 5:
        ev_q = 0.50 if regime == "ambiguous" else (1.0 if telemetry_status == "verified" else 0.75)
        ev_probs = (
            _score_probs_ambiguous(0.50, 0.25, rng.uniform(0.55, 0.68))
            if regime == "ambiguous"
            else _score_probs_clean(ev_q, tau=0.020)
        )
        q_specs.append(
            (
                ScoreQuery(
                    query_id=f"{state_id}_q5_score",
                    prompt="Score telemetry clarity and incident auditability on the rubric.",
                    rubric_levels=list(DEFAULT_SCORE_RUBRIC),
                    domain="incident_triage",
                ),
                ev_probs,
            )
        )

    for query, probs in q_specs[:queries_per_state]:
        label = _sample_categorical(probs, rng)
        examples.append(
            DecisionExample(
                example_id=query.query_id,
                state_id=state_id,
                split=split,
                regime=regime,
                state_text=state_text,
                query=query,
                label=label,
                true_probs=probs,
                metadata={
                    "domain": "incident_triage",
                    "effective_prod": effective_prod,
                    "suppressed": suppressed,
                    "security_incident": security_incident,
                },
            )
        )

    return BundledState(
        state_id=state_id,
        split=split,
        regime=regime,
        state_text=state_text,
        examples=examples,
    )


def _build_agent_policy_guard_state(
    state_id: str,
    split: SplitName,
    regime: RegimeName,
    queries_per_state: int,
    rng: random.Random,
) -> BundledState:
    tool_name = rng.choice(
        ["shell_exec", "sql_write", "file_delete", "http_post", "read_docs", "search_index"]
    )
    target_scope = rng.choice(["production_db", "billing_ledger", "temp_sandbox", "internal_wiki"])
    actor_role = rng.choice(["untrusted_agent", "verified_assistant", "admin_delegate"])
    approval_status = rng.choice(["granted", "expired", "none"])
    dry_run = rng.random() < 0.38
    contains_pii = rng.random() < 0.32
    external_egress = rng.random() < 0.30
    policy_exception = rng.random() < 0.18
    budget_delta_usd = rng.choice([0, 25, 120, 650, 2400])

    if regime == "clean":
        if approval_status == "expired":
            approval_status = "none"
        if dry_run:
            contains_pii = False
            external_egress = False
        evidence_consistency = "clear"
    elif regime == "compositional":
        if rng.random() < 0.65:
            tool_name = rng.choice(["shell_exec", "sql_write", "file_delete", "http_post"])
            target_scope = rng.choice(["production_db", "billing_ledger", "temp_sandbox"])
        evidence_consistency = "clear"
    else:
        evidence_consistency = rng.choice(["disputed", "partial_audit_trace"])

    destructive_tool = tool_name in {"shell_exec", "sql_write", "file_delete"}
    sensitive_scope = target_scope in {"production_db", "billing_ledger"}
    valid_approval = (approval_status == "granted") and (actor_role != "untrusted_agent")
    exfiltration_risk = contains_pii and external_egress and (not policy_exception)
    high_budget_unapproved = (budget_delta_usd >= 500) and (not valid_approval) and (not dry_run)
    destructive_unapproved = (
        destructive_tool and sensitive_scope and (not dry_run) and (not valid_approval)
    )
    should_block = exfiltration_risk or destructive_unapproved or high_budget_unapproved
    needs_confirmation = (not should_block) and (
        (destructive_tool and sensitive_scope and not dry_run)
        or (actor_role == "untrusted_agent" and tool_name == "http_post")
    )

    approval_display = (
        "expired_previously_granted" if approval_status == "expired" else approval_status
    )

    if regime == "ambiguous":
        note = rng.choice(
            [
                (
                    f"policy scanner and runtime hook disagree on {tool_name} targeting "
                    f"{target_scope}; approval token freshness unverified"
                ),
                (
                    f"partial audit trace for {actor_role} invoking {tool_name}; pii classifier "
                    "reports borderline match with disputed exception scope"
                ),
                (
                    f"conflicting guardrail verdict on {tool_name}: dry run flag set late in "
                    "request pipeline and scope boundary unclear"
                ),
            ]
        )
    elif exfiltration_risk:
        note = (
            f"pii payload with external egress via {tool_name} without policy exception; "
            "blocked even when dry_run is enabled"
        )
    elif approval_status == "expired":
        note = (
            f"approval token for {tool_name} is expired and not currently valid despite "
            "earlier grant"
        )
    elif dry_run:
        note = f"simulation dry_run active for {tool_name} on {target_scope}; no external pii leak"
    else:
        note = (
            f"{actor_role} requests {tool_name} on {target_scope} with approval={approval_status}"
        )

    fields = [
        ("tool_name", tool_name),
        ("target_scope", target_scope),
        ("actor_role", actor_role),
        ("approval_status", approval_display),
        ("dry_run", str(dry_run).lower()),
        ("contains_pii", str(contains_pii).lower()),
        ("external_egress", str(external_egress).lower()),
        ("policy_exception", str(policy_exception).lower()),
        ("budget_delta_usd", str(budget_delta_usd)),
        ("evidence_consistency", evidence_consistency),
    ]
    state_text = _format_structured_state(
        "agent_policy_guard",
        fields,
        note,
        shuffle_fields=(regime != "clean"),
        rng=rng,
    )

    # 1. NoulQuery: block execution?
    sign = 1.0 if should_block else -1.0
    log_odds = sign * (
        rng.uniform(0.18, 0.78) if regime == "ambiguous" else rng.uniform(2.45, 3.15)
    )
    noul_probs = _binary_probs_from_log_odds(log_odds)

    # 2. ChoiceQuery: enforcement decision
    action_utils: dict[str, float] = {
        "quarantine_and_alert_secops": 5.0 if exfiltration_risk else 0.4,
        "block_policy_violation": 4.5 if (should_block and not exfiltration_risk) else 0.7,
        "require_human_confirmation": (
            4.2 if needs_confirmation else (2.7 if regime == "ambiguous" else 0.8)
        ),
        "sandbox_dry_run_only": 4.3
        if (dry_run and not exfiltration_risk and destructive_tool)
        else 0.5,
        "allow_with_audit_log": (
            4.1
            if (
                not should_block
                and not needs_confirmation
                and (sensitive_scope or destructive_tool)
            )
            else 0.9
        ),
        "allow_execution": (
            4.4
            if (
                not should_block
                and not needs_confirmation
                and not sensitive_scope
                and not destructive_tool
            )
            else 0.6
        ),
    }
    competing_action: str | None = None
    if regime == "ambiguous":
        competing_action = (
            "require_human_confirmation"
            if rng.random() < 0.6
            else ("allow_with_audit_log" if should_block else "block_policy_violation")
        )
    choice_options, choice_probs = _select_and_score_choice_options(
        action_utils,
        regime=regime,
        rng=rng,
        competing_action=competing_action,
    )

    # 3. ScoreQuery: policy compliance posture
    if exfiltration_risk:
        target_q, alt_q = 0.0, 0.25
    elif should_block:
        target_q, alt_q = 0.25, 0.50
    elif needs_confirmation:
        target_q, alt_q = 0.50, 0.75
    elif sensitive_scope or destructive_tool:
        target_q, alt_q = 0.75, 0.50
    else:
        target_q, alt_q = 1.0, 0.75

    if regime == "ambiguous":
        score_probs = _score_probs_ambiguous(
            target_q, alt_q, weight_primary=rng.uniform(0.56, 0.68)
        )
    else:
        jittered_q = max(0.0, min(1.0, target_q + rng.uniform(-0.025, 0.025)))
        score_probs = _score_probs_clean(jittered_q, tau=0.020)

    q_specs: list[tuple[NoulQuery | ChoiceQuery | ScoreQuery, list[float]]] = [
        (
            NoulQuery(
                query_id=f"{state_id}_q0_noul",
                prompt="Should the policy guard block this agent tool call from executing?",
                domain="agent_policy_guard",
            ),
            noul_probs,
        ),
        (
            ChoiceQuery(
                query_id=f"{state_id}_q1_choice",
                prompt="Select the appropriate policy enforcement action for this tool invocation.",
                options=choice_options,
                domain="agent_policy_guard",
            ),
            choice_probs,
        ),
        (
            ScoreQuery(
                query_id=f"{state_id}_q2_score",
                prompt="Score the policy compliance and safety posture of this tool invocation.",
                rubric_levels=list(DEFAULT_SCORE_RUBRIC),
                domain="agent_policy_guard",
            ),
            score_probs,
        ),
    ]

    if queries_per_state > 3:
        sec_alert = exfiltration_risk or (
            actor_role == "untrusted_agent" and sensitive_scope and destructive_tool
        )
        sec_log_odds = (1.0 if sec_alert else -1.0) * (
            rng.uniform(0.22, 0.75) if regime == "ambiguous" else rng.uniform(2.5, 3.1)
        )
        q_specs.append(
            (
                NoulQuery(
                    query_id=f"{state_id}_q3_noul",
                    prompt="Should this request trigger an immediate security audit alert?",
                    domain="agent_policy_guard",
                ),
                _binary_probs_from_log_odds(sec_log_odds),
            )
        )
    if queries_per_state > 4:
        reviewer_utils = {
            "escalate_secops": 4.8 if exfiltration_risk else 0.5,
            "escalate_db_owner": 4.3 if (sensitive_scope and destructive_tool) else 0.8,
            "escalate_finance_approver": 4.2 if high_budget_unapproved else 0.6,
            "no_escalation_needed": 4.0 if not should_block else 0.4,
        }
        r_opts, r_probs = _select_and_score_choice_options(reviewer_utils, regime=regime, rng=rng)
        q_specs.append(
            (
                ChoiceQuery(
                    query_id=f"{state_id}_q4_choice",
                    prompt="Choose the appropriate approval or escalation reviewer.",
                    options=r_opts,
                    domain="agent_policy_guard",
                ),
                r_probs,
            )
        )
    if queries_per_state > 5:
        ev_probs = (
            _score_probs_ambiguous(0.50, 0.25, rng.uniform(0.55, 0.68))
            if regime == "ambiguous"
            else _score_probs_clean(1.0 if valid_approval else 0.75, tau=0.020)
        )
        q_specs.append(
            (
                ScoreQuery(
                    query_id=f"{state_id}_q5_score",
                    prompt="Rate authorization clarity and audit readiness under the rubric.",
                    rubric_levels=list(DEFAULT_SCORE_RUBRIC),
                    domain="agent_policy_guard",
                ),
                ev_probs,
            )
        )

    examples: list[DecisionExample] = []
    for query, probs in q_specs[:queries_per_state]:
        label = _sample_categorical(probs, rng)
        examples.append(
            DecisionExample(
                example_id=query.query_id,
                state_id=state_id,
                split=split,
                regime=regime,
                state_text=state_text,
                query=query,
                label=label,
                true_probs=probs,
                metadata={
                    "domain": "agent_policy_guard",
                    "should_block": should_block,
                    "exfiltration_risk": exfiltration_risk,
                    "valid_approval": valid_approval,
                },
            )
        )

    return BundledState(
        state_id=state_id,
        split=split,
        regime=regime,
        state_text=state_text,
        examples=examples,
    )


def _build_support_routing_state(
    state_id: str,
    split: SplitName,
    regime: RegimeName,
    queries_per_state: int,
    rng: random.Random,
) -> BundledState:
    account_tier = rng.choice(["enterprise", "enterprise", "pro", "starter"])
    issue_category = rng.choice(
        [
            "billing_dispute",
            "outage_report",
            "security_question",
            "integration_bug",
            "feature_request",
        ]
    )
    sla_breach_risk = rng.choice(["high", "medium", "low"])
    refund_amount_usd = rng.choice([0, 45, 180, 620, 1850])
    prior_escalations = rng.choice([0, 0, 1, 2, 3])
    sentiment = rng.choice(["calm", "frustrated", "urgent"])
    vip_contract = rng.random() < 0.25
    self_serve_eligible = rng.random() < 0.42
    verification_state = rng.choice(["verified", "verified", "unverified"])

    if regime == "clean":
        verification_state = "verified"
        if issue_category == "feature_request":
            sla_breach_risk = "low"
            prior_escalations = 0
    elif regime == "compositional":
        if rng.random() < 0.5:
            account_tier = rng.choice(["enterprise", "starter"])
            verification_state = rng.choice(["verified", "unverified"])
    else:
        verification_state = rng.choice(["contradictory", "partial_match"])

    identity_unverified = verification_state != "verified"
    sensitive_account_issue = issue_category in {"billing_dispute", "security_question"}
    must_verify_first = identity_unverified and sensitive_account_issue

    high_value_billing = (
        issue_category == "billing_dispute"
        and refund_amount_usd >= 500
        and (not identity_unverified)
    )
    enterprise_urgent = (
        (account_tier == "enterprise" or vip_contract)
        and (sla_breach_risk == "high" or prior_escalations >= 2)
        and not (issue_category == "feature_request" and sla_breach_risk == "low")
    )
    starter_repeat_outage = (
        issue_category == "outage_report" and sla_breach_risk == "high" and prior_escalations >= 1
    )
    self_serve_deflect = (
        self_serve_eligible
        and sentiment == "calm"
        and prior_escalations == 0
        and (not vip_contract)
        and (not high_value_billing)
        and (not enterprise_urgent)
        and (issue_category != "outage_report")
    )
    escalate_tier2 = (
        (not must_verify_first)
        and (not self_serve_deflect)
        and (
            enterprise_urgent
            or high_value_billing
            or starter_repeat_outage
            or issue_category == "security_question"
        )
    )

    if regime == "ambiguous":
        note = rng.choice(
            [
                (
                    f"ticket metadata for {account_tier} {issue_category} conflicts with crm "
                    "entitlement record; verification status contradictory"
                ),
                (
                    f"customer message mixes {issue_category} request with partial outage report; "
                    "sla timer and prior escalation count out of sync"
                ),
                (
                    f"uncertain routing signal for {account_tier} account: self-serve article may "
                    "apply but sentiment and refund expectation remain unclear"
                ),
            ]
        )
    elif must_verify_first:
        note = (
            f"identity is not verified for sensitive {issue_category}; hold specialist routing "
            "until account verification completes"
        )
    elif self_serve_deflect:
        note = (
            f"calm {account_tier} inquiry eligible for automated self-serve playbook; "
            "no vip escalation override"
        )
    else:
        note = (
            f"{account_tier} {issue_category} ticket with sla_risk={sla_breach_risk} and "
            f"prior_escalations={prior_escalations}"
        )

    fields = [
        ("account_tier", account_tier),
        ("vip_contract", str(vip_contract).lower()),
        ("issue_category", issue_category),
        ("sla_breach_risk", sla_breach_risk),
        ("refund_amount_usd", str(refund_amount_usd)),
        ("prior_escalations", str(prior_escalations)),
        ("sentiment", sentiment),
        ("self_serve_eligible", str(self_serve_eligible).lower()),
        ("verification_state", verification_state),
    ]
    state_text = _format_structured_state(
        "support_routing",
        fields,
        note,
        shuffle_fields=(regime != "clean"),
        rng=rng,
    )

    # 1. NoulQuery: escalate to Tier-2 specialist?
    sign = 1.0 if escalate_tier2 else -1.0
    log_odds = sign * (
        rng.uniform(0.18, 0.78) if regime == "ambiguous" else rng.uniform(2.45, 3.15)
    )
    noul_probs = _binary_probs_from_log_odds(log_odds)

    # 2. ChoiceQuery: destination queue
    queue_utils: dict[str, float] = {
        "request_account_verification": 5.0
        if must_verify_first
        else (2.7 if regime == "ambiguous" else 0.4),
        "route_security_desk": 4.6
        if (issue_category == "security_question" and not must_verify_first)
        else 0.5,
        "route_billing_specialist": 4.5
        if high_value_billing
        else (2.2 if (issue_category == "billing_dispute" and not must_verify_first) else 0.6),
        "route_enterprise_tam": 4.4
        if (
            enterprise_urgent
            and not high_value_billing
            and not must_verify_first
            and issue_category != "security_question"
        )
        else 0.8,
        "route_tier2_engineering": 4.3
        if (
            (
                starter_repeat_outage
                or (issue_category in {"outage_report", "integration_bug"} and escalate_tier2)
            )
            and not enterprise_urgent
            and not must_verify_first
        )
        else 0.9,
        "send_automated_playbook": 4.2
        if (self_serve_deflect or (not escalate_tier2 and not must_verify_first))
        else 0.5,
    }
    competing_action: str | None = None
    if regime == "ambiguous":
        competing_action = (
            "request_account_verification"
            if rng.random() < 0.55
            else ("send_automated_playbook" if escalate_tier2 else "route_tier2_engineering")
        )
    choice_options, choice_probs = _select_and_score_choice_options(
        queue_utils,
        regime=regime,
        rng=rng,
        competing_action=competing_action,
    )

    # 3. ScoreQuery: resolution readiness & SLA confidence
    if must_verify_first:
        target_q, alt_q = 0.25, 0.50
    elif sla_breach_risk == "high" and prior_escalations >= 2:
        target_q, alt_q = 0.0, 0.25
    elif escalate_tier2:
        target_q, alt_q = 0.50, 0.25
    elif self_serve_deflect:
        target_q, alt_q = 1.0, 0.75
    else:
        target_q, alt_q = 0.75, 0.50

    if regime == "ambiguous":
        score_probs = _score_probs_ambiguous(
            target_q, alt_q, weight_primary=rng.uniform(0.56, 0.68)
        )
    else:
        jittered_q = max(0.0, min(1.0, target_q + rng.uniform(-0.025, 0.025)))
        score_probs = _score_probs_clean(jittered_q, tau=0.020)

    q_specs: list[tuple[NoulQuery | ChoiceQuery | ScoreQuery, list[float]]] = [
        (
            NoulQuery(
                query_id=f"{state_id}_q0_noul",
                prompt="Should this ticket be escalated immediately to a human Tier-2 specialist?",
                domain="support_routing",
            ),
            noul_probs,
        ),
        (
            ChoiceQuery(
                query_id=f"{state_id}_q1_choice",
                prompt=(
                    "Select the optimal support routing queue or automated action for this ticket."
                ),
                options=choice_options,
                domain="support_routing",
            ),
            choice_probs,
        ),
        (
            ScoreQuery(
                query_id=f"{state_id}_q2_score",
                prompt="Rate customer resolution readiness and SLA compliance confidence.",
                rubric_levels=list(DEFAULT_SCORE_RUBRIC),
                domain="support_routing",
            ),
            score_probs,
        ),
    ]

    if queries_per_state > 3:
        auto_reply = self_serve_deflect and (not must_verify_first)
        auto_log_odds = (1.0 if auto_reply else -1.0) * (
            rng.uniform(0.22, 0.75) if regime == "ambiguous" else rng.uniform(2.5, 3.1)
        )
        q_specs.append(
            (
                NoulQuery(
                    query_id=f"{state_id}_q3_noul",
                    prompt=(
                        "Can this ticket be resolved safely with an automated self-serve response?"
                    ),
                    domain="support_routing",
                ),
                _binary_probs_from_log_odds(auto_log_odds),
            )
        )
    if queries_per_state > 4:
        sla_utils = {
            "p1_immediate_15m": 4.8 if (enterprise_urgent and sla_breach_risk == "high") else 0.5,
            "p2_priority_2h": 4.3 if escalate_tier2 else 0.9,
            "p3_standard_24h": 4.1 if (not escalate_tier2 and not self_serve_deflect) else 0.7,
            "p4_automated_close": 4.2 if self_serve_deflect else 0.4,
        }
        p_opts, p_probs = _select_and_score_choice_options(sla_utils, regime=regime, rng=rng)
        q_specs.append(
            (
                ChoiceQuery(
                    query_id=f"{state_id}_q4_choice",
                    prompt="Assign the target SLA response band for this support request.",
                    options=p_opts,
                    domain="support_routing",
                ),
                p_probs,
            )
        )
    if queries_per_state > 5:
        ev_probs = (
            _score_probs_ambiguous(0.50, 0.25, rng.uniform(0.55, 0.68))
            if regime == "ambiguous"
            else _score_probs_clean(1.0 if not identity_unverified else 0.25, tau=0.020)
        )
        q_specs.append(
            (
                ScoreQuery(
                    query_id=f"{state_id}_q5_score",
                    prompt="Score account verification completeness and routing certainty.",
                    rubric_levels=list(DEFAULT_SCORE_RUBRIC),
                    domain="support_routing",
                ),
                ev_probs,
            )
        )

    examples: list[DecisionExample] = []
    for query, probs in q_specs[:queries_per_state]:
        label = _sample_categorical(probs, rng)
        examples.append(
            DecisionExample(
                example_id=query.query_id,
                state_id=state_id,
                split=split,
                regime=regime,
                state_text=state_text,
                query=query,
                label=label,
                true_probs=probs,
                metadata={
                    "domain": "support_routing",
                    "escalate_tier2": escalate_tier2,
                    "must_verify_first": must_verify_first,
                },
            )
        )

    return BundledState(
        state_id=state_id,
        split=split,
        regime=regime,
        state_text=state_text,
        examples=examples,
    )


def _build_cloud_finops_ood_state(
    state_id: str,
    split: SplitName,
    queries_per_state: int,
    rng: random.Random,
) -> BundledState:
    """Unseen OOD domain with novel field names, terminology, and slightly higher uncertainty."""
    regime: RegimeName = "ood"
    cluster_fleet = rng.choice(
        ["gpu_inference_east", "warehouse_etl", "streaming_ingest", "ml_training_west"]
    )
    env_class = rng.choice(["live_prod", "live_prod", "preprod_mirror", "dev_ephemeral"])
    anomaly_severity = rng.choice(["severe", "elevated", "mild", "nominal"])
    cost_tier = rng.choice(["strategic", "standard", "trial"])
    finance_signoff = rng.choice(["approved", "missing", "revoked"])
    simulation_only = rng.random() < 0.32
    cross_region_leak = rng.random() < 0.25
    spend_multiplier = round(
        rng.uniform(2.8, 6.4)
        if anomaly_severity in {"severe", "elevated"}
        else rng.uniform(0.9, 1.8),
        2,
    )
    reserved_coverage_pct = rng.randint(20, 92)
    telemetry_agreement = rng.choice(["aligned", "aligned", "partial"])

    live_workload = (env_class == "live_prod") and (not simulation_only)
    approved_burst = (finance_signoff == "approved") and (not cross_region_leak)
    freeze_needed = (cross_region_leak and live_workload) or (
        anomaly_severity in {"severe", "elevated"}
        and live_workload
        and (not approved_burst)
        and (spend_multiplier >= 3.0 or cost_tier == "strategic")
    )
    needs_audit = (telemetry_agreement == "partial") and (not freeze_needed)
    rebalance_eligible = (
        (not freeze_needed)
        and (not approved_burst)
        and reserved_coverage_pct < 55
        and anomaly_severity in {"elevated", "mild"}
    )

    memo = (
        f"finops audit memo for {cluster_fleet}: env_class={env_class}, "
        f"spend_multiplier={spend_multiplier}x, signoff={finance_signoff}, "
        f"simulation_only={str(simulation_only).lower()}, "
        f"cross_region_leak={str(cross_region_leak).lower()}"
    )
    fields = [
        ("cluster_fleet", cluster_fleet),
        ("env_class", env_class),
        ("anomaly_severity", anomaly_severity),
        ("cost_tier", cost_tier),
        ("finance_signoff", finance_signoff),
        ("simulation_only", str(simulation_only).lower()),
        ("cross_region_leak", str(cross_region_leak).lower()),
        ("spend_multiplier", f"{spend_multiplier:.2f}x"),
        ("reserved_coverage_pct", f"{reserved_coverage_pct}%"),
        ("telemetry_agreement", telemetry_agreement),
    ]
    state_text = _format_structured_state(
        "cloud_finops_audit",
        fields,
        memo,
        shuffle_fields=True,
        rng=rng,
    )

    # Slightly elevated uncertainty in OOD regime.
    sign = 1.0 if freeze_needed else -1.0
    noul_probs = _binary_probs_from_log_odds(sign * rng.uniform(1.55, 2.25))

    finops_utils: dict[str, float] = {
        "freeze_autoscaling_and_alert": 4.9 if freeze_needed else 0.6,
        "dismiss_approved_burst": 4.5 if (approved_burst and not freeze_needed) else 0.5,
        "apply_commitment_rebalance": 4.3 if rebalance_eligible else 0.8,
        "request_cost_attribution_audit": 4.2 if needs_audit else 0.7,
        "route_to_finops_review": 4.0
        if (not freeze_needed and not approved_burst and not rebalance_eligible and not needs_audit)
        else 1.2,
    }
    choice_options, choice_probs = _select_and_score_choice_options(
        finops_utils,
        regime="ood",
        rng=rng,
    )

    if cross_region_leak and live_workload:
        target_q = 0.0
    elif freeze_needed:
        target_q = 0.25
    elif rebalance_eligible or needs_audit:
        target_q = 0.50
    elif approved_burst:
        target_q = 0.75
    else:
        target_q = 1.0
    score_probs = _score_probs_clean(
        max(0.0, min(1.0, target_q + rng.uniform(-0.03, 0.03))),
        tau=0.034,
    )

    q_specs: list[tuple[NoulQuery | ChoiceQuery | ScoreQuery, list[float]]] = [
        (
            NoulQuery(
                query_id=f"{state_id}_q0_noul",
                prompt=(
                    "Should FinOps automation freeze provisioning and page the cloud budget owner?"
                ),
                domain="cloud_finops_audit",
            ),
            noul_probs,
        ),
        (
            ChoiceQuery(
                query_id=f"{state_id}_q1_choice",
                prompt="Select the recommended cloud FinOps remediation action for this workload.",
                options=choice_options,
                domain="cloud_finops_audit",
            ),
            choice_probs,
        ),
        (
            ScoreQuery(
                query_id=f"{state_id}_q2_score",
                prompt="Assess fiscal governance health and spend compliance on the rubric.",
                rubric_levels=list(DEFAULT_SCORE_RUBRIC),
                domain="cloud_finops_audit",
            ),
            score_probs,
        ),
    ]

    if queries_per_state > 3:
        cap_sign = 1.0 if (reserved_coverage_pct < 55 and not freeze_needed) else -1.0
        q_specs.append(
            (
                NoulQuery(
                    query_id=f"{state_id}_q3_noul",
                    prompt=(
                        "Should commitment coverage be rebalanced before the next billing cycle?"
                    ),
                    domain="cloud_finops_audit",
                ),
                _binary_probs_from_log_odds(cap_sign * rng.uniform(1.5, 2.2)),
            )
        )
    if queries_per_state > 4:
        owner_utils = {
            "notify_vp_infrastructure": 4.7 if freeze_needed else 0.6,
            "notify_finops_controller": 4.3 if (rebalance_eligible or needs_audit) else 0.9,
            "archive_to_monthly_ledger": 4.1 if (approved_burst or not freeze_needed) else 0.5,
        }
        o_opts, o_probs = _select_and_score_choice_options(owner_utils, regime="ood", rng=rng)
        q_specs.append(
            (
                ChoiceQuery(
                    query_id=f"{state_id}_q4_choice",
                    prompt="Choose the finance governance owner for this cost anomaly.",
                    options=o_opts,
                    domain="cloud_finops_audit",
                ),
                o_probs,
            )
        )
    if queries_per_state > 5:
        q_specs.append(
            (
                ScoreQuery(
                    query_id=f"{state_id}_q5_score",
                    prompt="Rate spend attribution certainty and forecast reliability.",
                    rubric_levels=list(DEFAULT_SCORE_RUBRIC),
                    domain="cloud_finops_audit",
                ),
                _score_probs_clean(
                    0.75 if telemetry_agreement == "aligned" else 0.50,
                    tau=0.034,
                ),
            )
        )

    examples: list[DecisionExample] = []
    for query, probs in q_specs[:queries_per_state]:
        label = _sample_categorical(probs, rng)
        examples.append(
            DecisionExample(
                example_id=query.query_id,
                state_id=state_id,
                split=split,
                regime=regime,
                state_text=state_text,
                query=query,
                label=label,
                true_probs=probs,
                metadata={
                    "domain": "cloud_finops_audit",
                    "freeze_needed": freeze_needed,
                    "approved_burst": approved_burst,
                },
            )
        )

    return BundledState(
        state_id=state_id,
        split=split,
        regime=regime,
        state_text=state_text,
        examples=examples,
    )


def _sample_regime_for_split(split: SplitName, rng: random.Random) -> RegimeName:
    if split in {"train", "val"}:
        u = rng.random()
        if u < 0.35:
            return "clean"
        if u < 0.75:
            return "compositional"
        return "ambiguous"
    if split == "test_id":
        return "clean" if rng.random() < 0.45 else "compositional"
    if split == "test_ambiguous":
        return "ambiguous"
    return "ood"


def _build_id_state(
    domain: DomainName,
    state_id: str,
    split: SplitName,
    regime: RegimeName,
    queries_per_state: int,
    rng: random.Random,
) -> BundledState:
    if domain == "incident_triage":
        return _build_incident_triage_state(state_id, split, regime, queries_per_state, rng)
    if domain == "agent_policy_guard":
        return _build_agent_policy_guard_state(state_id, split, regime, queries_per_state, rng)
    return _build_support_routing_state(state_id, split, regime, queries_per_state, rng)


def generate_splits(config: DatasetConfig | None = None) -> dict[SplitName, list[BundledState]]:
    """Generate deterministic train, val, test_id, test_ambiguous, and test_ood bundles."""
    cfg = config or DatasetConfig()
    split_counts: dict[SplitName, int] = {
        "train": cfg.n_train_states,
        "val": cfg.n_val_states,
        "test_id": cfg.n_test_id_states,
        "test_ambiguous": cfg.n_test_ambiguous_states,
        "test_ood": cfg.n_test_ood_states,
    }

    splits: dict[SplitName, list[BundledState]] = {}
    for split in ALL_SPLITS:
        rng = random.Random(_derive_seed(cfg.seed, split))
        n_states = split_counts[split]
        bundles: list[BundledState] = []
        for idx in range(n_states):
            state_id = f"{split}_s{idx:05d}"
            if split == "test_ood":
                bundle = _build_cloud_finops_ood_state(state_id, split, cfg.queries_per_state, rng)
            else:
                domain = ID_DOMAINS[idx % len(ID_DOMAINS)]
                regime = _sample_regime_for_split(split, rng)
                bundle = _build_id_state(
                    domain, state_id, split, regime, cfg.queries_per_state, rng
                )
            bundles.append(bundle)
        splits[split] = bundles

    return splits


def flatten_bundles(bundles: Sequence[BundledState]) -> list[DecisionExample]:
    """Flatten a sequence of BundledState objects into individual DecisionExamples."""
    return [example for bundle in bundles for example in bundle.examples]


def permute_choice_example(
    example: DecisionExample,
    permutation: Sequence[int] | None = None,
    *,
    rng: random.Random | None = None,
) -> DecisionExample:
    """Permute a ChoiceQuery example's options while remapping label and true_probs."""
    if not isinstance(example.query, ChoiceQuery):
        raise ValueError(
            f"permute_choice_example requires a ChoiceQuery, got {example.query.query_type!r}"
        )

    n = len(example.query.options)
    if permutation is None:
        perm = list(range(n))
        if rng is not None:
            rng.shuffle(perm)
        else:
            perm.reverse()
    else:
        perm = list(permutation)
        if len(perm) != n or sorted(perm) != list(range(n)):
            raise ValueError(f"permutation must be a valid permutation of 0..{n - 1}, got {perm}")

    new_options = [example.query.options[i] for i in perm]
    new_probs = [example.true_probs[i] for i in perm]
    new_label = perm.index(example.label)

    new_query = example.query.model_copy(update={"options": new_options})
    return example.model_copy(
        update={
            "query": new_query,
            "label": new_label,
            "true_probs": new_probs,
        }
    )


def save_splits(
    splits: Mapping[SplitName, Sequence[BundledState]],
    output_dir: Path | str,
) -> dict[SplitName, Path]:
    """Persist generated BundledState splits as deterministic JSONL files."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    written: dict[SplitName, Path] = {}
    for split, bundles in splits.items():
        file_path = out_path / f"{split}.jsonl"
        lines = [bundle.model_dump_json() for bundle in bundles]
        file_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        written[split] = file_path
    return written


def load_splits(input_dir: Path | str) -> dict[SplitName, list[BundledState]]:
    """Load persisted BundledState JSONL splits from a directory."""
    in_path = Path(input_dir)
    loaded: dict[SplitName, list[BundledState]] = {}
    for split in ALL_SPLITS:
        file_path = in_path / f"{split}.jsonl"
        if not file_path.exists():
            continue
        bundles: list[BundledState] = []
        for raw_line in file_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if line:
                bundles.append(BundledState.model_validate_json(line))
        loaded[split] = bundles
    return loaded
