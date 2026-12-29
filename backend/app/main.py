"""FastAPI entrypoint for Spend It Right (Day 2 backend + Day 3 static UI host)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from backend.app.config import ARTIFACTS_DIR, PROJECT_ROOT
from backend.app.orchestrator import get_orchestrator
from backend.app.schemas import PlanPayload, PlanRequest, ReviseRequest, ReviseResponse

app = FastAPI(
    title="Spend It Right — EnCode AI-Native Creator Campaign Co-Pilot",
    version="0.2.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health() -> dict[str, Any]:
    orch = get_orchestrator()
    return {
        "status": "ok",
        "as_of_date": orch.default_as_of.strftime("%Y-%m-%d"),
        "creators_loaded": int(orch.rate_cards["creator_id"].nunique()),
        "llm_mode": orch.llm.mode,
    }


@app.get("/api/validation")
def validation() -> dict[str, Any]:
    orch = get_orchestrator()
    report = orch.get_validation_report()
    day2_bt_path = ARTIFACTS_DIR / "day2_backtest.json"
    if day2_bt_path.exists():
        with open(day2_bt_path, "r", encoding="utf-8") as f:
            report["day2_capped_optimizer_backtest"] = json.load(f)
    return report


@app.post("/api/plan", response_model=PlanPayload)
def create_plan(req: PlanRequest) -> PlanPayload:
    try:
        return get_orchestrator().create_plan(req.goal, as_of_date=req.as_of_date)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/revise", response_model=ReviseResponse)
def revise_plan(req: ReviseRequest) -> ReviseResponse:
    try:
        return get_orchestrator().revise_plan(
            req.current_intent,
            req.message,
            as_of_date=req.as_of_date,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


# Mount Day 3 static UI automatically once frontend/index.html exists
FRONTEND_DIR: Path = PROJECT_ROOT / "frontend"
if (FRONTEND_DIR / "index.html").exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
