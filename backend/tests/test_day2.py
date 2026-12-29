"""Day 2 Verification Tests:
(a) Model-to-plan coupling: perturbing Influencer Intel predictions changes the plan.
(b) Numeric allow-list grounding guard catches invented numbers and allows grounded ones.
(c) FastAPI /api/plan (₹10,00,000 sunscreen brief) + /api/revise (₹6,00,000 cut & Why-not query).
(d) Non-accusatory wording in Campaign Auditor flags.
"""

from __future__ import annotations

import sys
from pathlib import Path

from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.main import app
from backend.app.orchestrator import get_orchestrator
from backend.app.services.grounding import validate_text_against_payload

client = TestClient(app)


def test_model_to_plan_coupling() -> None:
    """Changing Influencer Intel predictions MUST visibly change the allocated plan."""
    orch = get_orchestrator()
    intent = orch.llm.parse_campaign_goal(
        "We are launching a sunscreen for college students and we have ₹10,00,000"
    )
    base_plan, _ = orch.build_plan_from_intent(intent)
    assert len(base_plan.allocations) >= 2, "Expected at least 2 creators in base plan"

    # Drastically cut the top booked creator's predicted performance (0.05x)
    top_creator = base_plan.allocations[0].creator_id
    perturbed_plan, _ = orch.build_plan_from_intent(
        intent,
        prediction_overrides={top_creator: 0.05},
    )

    base_map = {a.creator_id: a.total_spend_inr_simulated for a in base_plan.allocations}
    pert_map = {a.creator_id: a.total_spend_inr_simulated for a in perturbed_plan.allocations}
    assert base_map != pert_map, "Plan did NOT change after perturbing Influencer Intel prediction!"
    assert pert_map.get(top_creator, 0) < base_map[top_creator], (
        f"Expected spend on {top_creator} to drop after 0.05x prediction override!"
    )


def test_numeric_grounding_guard() -> None:
    """Numeric allow-list validator must pass grounded text and reject invented figures."""
    plan = get_orchestrator().create_plan(
        "We are launching a sunscreen for college students and we have ₹10,00,000"
    )
    payload = plan.model_dump()

    # Exact deterministic summary MUST pass grounding check
    ok, bad = validate_text_against_payload(plan.executive_summary, payload)
    assert ok, f"Deterministic summary unexpectedly rejected: {bad}"

    # Inject hallucinated revenue / reach numbers -> MUST be caught!
    hallucinated = (
        f"This plan spends ₹{plan.totals.total_spend_inr_simulated:,} and will generate "
        "47,912,345 views with a 73.4% conversion rate and 9.8x ROI."
    )
    ok_bad, bad_tokens = validate_text_against_payload(hallucinated, payload)
    assert not ok_bad, "Grounding guard FAILED to catch invented numbers!"
    assert any("73.4" in tok for tok in bad_tokens)
    assert any("9.8" in tok for tok in bad_tokens)


def test_api_plan_and_revise_end_to_end() -> None:
    """POST /api/plan (₹10L) and POST /api/revise (₹6L cut + Why-not query)."""
    h = client.get("/api/health")
    assert h.status_code == 200
    assert h.json()["status"] == "ok"

    # 1) Create ₹10,00,000 sunscreen campaign plan
    res_plan = client.post(
        "/api/plan",
        json={"goal": "We are launching a sunscreen for college students and we have ₹10,00,000"},
    )
    assert res_plan.status_code == 200, res_plan.text
    plan = res_plan.json()
    assert plan["totals"]["budget_inr_simulated"] == 1_000_000
    assert plan["totals"]["total_spend_inr_simulated"] <= 1_000_000
    assert 1 <= plan["totals"]["creators_selected"] <= 8
    assert plan["is_simulated_pricing"] is True
    assert len(plan["allocations"]) >= 1
    assert len(plan["tradeoffs"]["what_could_prove_it_wrong"]) >= 2

    # Ensure zero raw handles & non-accusatory language
    banned_words = ("fake followers", "bought bots", "fraudster", "scammer", "cheating")
    full_blob = str(plan).lower()
    for bw in banned_words:
        assert bw not in full_blob, f"Accusatory wording found: {bw}"

    # 2) Revise: "Cut the budget to ₹6,00,000"
    res_cut = client.post(
        "/api/revise",
        json={
            "current_intent": plan["intent"],
            "message": "Cut the budget to ₹6,00,000",
        },
    )
    assert res_cut.status_code == 200, res_cut.text
    cut = res_cut.json()
    assert cut["action_taken"] == "update_budget"
    assert cut["plan"]["totals"]["budget_inr_simulated"] == 600_000
    assert cut["plan"]["totals"]["total_spend_inr_simulated"] <= 600_000
    assert cut["delta_summary"]["budget_delta_inr"] == -400_000

    # 3) Revise: "Why not Creator_012?"
    res_why = client.post(
        "/api/revise",
        json={
            "current_intent": cut["plan"]["intent"],
            "message": "Why not Creator_012?",
        },
    )
    assert res_why.status_code == 200, res_why.text
    why = res_why.json()
    assert why["action_taken"] == "explain_creator"
    assert why["creator_qa"] is not None
    assert why["creator_qa"]["creator_id"] == "Creator_012"
    assert "Creator_012" in why["explanation"]


def test_api_validation_endpoint() -> None:
    res = client.get("/api/validation")
    assert res.status_code == 200
    body = res.json()
    assert "check_1_temporal_split" in body
    assert "check_3_interval_calibration" in body


def test_smart_clarifier_and_specific_brief() -> None:
    vague = client.post("/api/plan", json={"goal": "We need a campaign"})
    assert vague.status_code == 200
    ambiguous = vague.json()
    assert ambiguous["needs_clarification"] is True
    assert isinstance(ambiguous["question"], str)
    assert 1 <= len(ambiguous["options"]) <= 4

    specific = client.post(
        "/api/plan",
        json={"goal": "We are launching a sunscreen for college students and we have ₹10,00,000"},
    )
    assert specific.status_code == 200
    plan = specific.json()
    assert "needs_clarification" not in plan
    assert plan["totals"]["budget_inr_simulated"] == 1_000_000
    assert len(plan["allocations"]) >= 1


def test_decision_memo_export() -> None:
    plan = get_orchestrator().create_plan(
        "We are launching a sunscreen for college students and we have ₹10,00,000"
    )
    res = client.post("/api/decision-memo", json=plan.model_dump())
    assert res.status_code == 200
    assert res.headers["content-type"].startswith("text/markdown")
    assert "attachment;" in res.headers["content-disposition"]
    text = res.text
    assert "# Spend It Right — Decision Memo" in text
    assert "## Allocation" in text
    assert "p10" in text and "p90" in text
    assert "simulated" in text.lower()
