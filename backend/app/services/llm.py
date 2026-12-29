"""Unified LLM wrapper supporting Groq/OpenAI-compatible APIs and Google Gemini,
with deterministic offline fallback whenever no API key is configured.

Rules:
- Supports:
    1) LLM_PROVIDER=openai_compatible (LLM_API_KEY, LLM_BASE_URL, LLM_MODEL — e.g. Groq)
    2) Google Gemini via google-genai (GEMINI_API_KEY, GEMINI_MODEL)
    3) Deterministic offline fallback (no external calls, zero errors)
- Never logs or prints secret API keys.
- All narrative outputs MUST pass `grounding.validate_text_against_payload`.
"""

from __future__ import annotations

import json
import re
import time
from typing import Any

import requests

from backend.app.config import (
    DEFAULT_BUDGET_INR,
    GEMINI_API_KEY,
    GEMINI_MODEL,
    LLM_API_KEY,
    LLM_BASE_URL,
    LLM_MODEL,
    LLM_PROVIDER,
)
from backend.app.schemas import CampaignIntent, PlanPayload
from backend.app.services.formatting import format_indian_int, format_inr
from backend.app.services.grounding import validate_text_against_payload

NUMBER_RE = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?")
CREATOR_ID_RE = re.compile(r"\b(Creator_\d{3})\b", re.IGNORECASE)

CATEGORY_HINTS: dict[str, list[str]] = {
    "Howto & Style": ["sunscreen", "skincare", "beauty", "makeup", "fashion", "style", "tutorial", "routine", "grooming", "hair", "skin", "glow"],
    "Science & Technology": ["tech", "phone", "app", "gadget", "laptop", "ai", "software", "saas", "headphone", "earbud", "earbuds", "gamer", "gaming"],
    "Education": ["college", "student", "students", "study", "exam", "course", "career", "learn", "education", "upsc", "jee", "prep"],
    "Entertainment": ["entertainment", "movie", "web series", "lifestyle", "pop", "viral", "vlog", "show"],
    "Comedy": ["comedy", "meme", "sketch", "funny", "relatable", "humor"],
    "People & Blogs": ["vlog", "lifestyle", "daily", "campus", "youth"],
    "Sports": ["fitness", "gym", "protein", "sport", "cricket", "run", "workout"],
    "Music": ["music", "song", "concert", "audio", "festival"],
    "News & Politics": ["news", "finance", "policy", "economy"],
    "Film & Animation": ["film", "animation", "trailer", "cinema"],
}

AUDIENCE_HINTS = (
    "student", "students", "college", "gen z", "genz", "teen", "teens", "youth",
    "young", "gamer", "gamers", "women", "men", "parent", "parents", "mom", "dad",
    "professional", "professionals", "founder", "founders", "developer", "developers",
    "fitness", "runner", "runners", "family", "families", "india", "indian", "audience",
    "creators", "buyer", "buyers", "shopper", "shoppers",
)

OBJECTIVE_HINTS = (
    "awareness", "reach", "views", "eyeballs", "engagement", "comments", "likes",
    "community", "trust", "tutorial", "review", "launch", "launching", "conversion",
    "sales", "signups", "downloads", "installs", "balanced",
)

GENERIC_PRODUCTS = {
    "", "campaign product", "something", "product", "brand", "creators",
    "influencer campaign", "campaign", "stuff", "thing", "it", "this",
}


def parse_budget_inr(text: str, default_budget: int = DEFAULT_BUDGET_INR) -> int:
    """Extract Indian ₹ budget from plain language (e.g., '₹10,00,000', '10 lakh', '6L', '₹600000')."""
    t = text.lower()
    m_lakh = re.search(r"(?:₹|rs\.?|inr)?\s*(\d+(?:\.\d+)?)\s*(?:lakh|lakhs|lac|lacs|l\b)", t)
    if m_lakh:
        return int(max(15_000, round(float(m_lakh.group(1)) * 100_000)))
    m_cr = re.search(r"(?:₹|rs\.?|inr)?\s*(\d+(?:\.\d+)?)\s*(?:crore|crores|cr\b)", t)
    if m_cr:
        return int(min(50_000_000, round(float(m_cr.group(1)) * 10_000_000)))
    m_abs = re.search(r"(?:₹|rs\.?|inr)\s*(\d[\d,]*)", t)
    if m_abs:
        val = int(m_abs.group(1).replace(",", ""))
        if val >= 15_000:
            return val
    for m in re.finditer(r"\b(\d[\d,]{4,})\b", t):
        val = int(m.group(1).replace(",", ""))
        if val >= 15_000:
            return val
    return default_budget


def _normalize_creator_id(text: str) -> str | None:
    m = CREATOR_ID_RE.search(text)
    if m:
        digits = m.group(1).split("_")[1]
        return f"Creator_{int(digits):03d}"
    return None


def deterministic_narrative(plan: PlanPayload) -> str:
    """Zero-hallucination deterministic summary built strictly from PlanPayload."""
    t = plan.totals
    top_names = ", ".join(f"{a.creator_id} ({format_inr(a.total_spend_inr_simulated)})" for a in plan.allocations[:3])
    held_n = len(plan.watchlist)
    msg = (
        f"For your simulated {format_inr(t.budget_inr_simulated)} brief, the plan allocates "
        f"{format_inr(t.total_spend_inr_simulated)} ({t.utilization_pct:.1f}%) across "
        f"{t.creators_selected} creators ({t.total_posts_booked} posts), led by {top_names}. "
        f"Expected total reach is {format_indian_int(t.expected_p50_views)} views "
        f"(80% range {format_indian_int(t.expected_p10_views)}–{format_indian_int(t.expected_p90_views)}, simulated CPM ₹{t.expected_cpm_inr_simulated:.2f}). "
    )
    if held_n > 0:
        msg += f"{held_n} high-potential creator(s) were held on the watchlist for verification before booking. "
    msg += f"{format_inr(t.unspent_inr_simulated)} remains unspent."
    return msg


def check_brief_ambiguity(raw_goal: str) -> dict[str, Any] | None:
    """Return a single material clarifying question ONLY if a brief is genuinely vague.

    Specific briefs (e.g., 'We are launching a sunscreen for college students and we have ₹10,00,000')
    ALWAYS return None and jump straight to the spending plan.
    """
    t = raw_goal.lower().strip()
    matched_cats = [cat for cat, hints in CATEGORY_HINTS.items() if any(re.search(rf"\b{re.escape(h)}\b", t) for h in hints)]
    has_product_or_topic = bool(matched_cats) or bool(
        re.search(r"launching\s+(?:a|an|our)?\s*(?!something|anything|campaign)[a-z]{3,}", t)
    )
    has_audience = bool(
        re.search(r"\bfor\s+(?!creators?\b|me\b|us\b|this\b|a\b|my\b)[a-z]{3,}", t)
        and any(re.search(rf"\b{re.escape(h)}\b", t) for h in AUDIENCE_HINTS)
    ) or any(h in t for h in ("college", "student", "gamer", "gen z", "youth", "women", "men", "parent", "professional"))
    has_objective = any(
        re.search(rf"\b{re.escape(h)}\b", t)
        for h in ("reach", "awareness", "views", "engagement", "comments", "likes", "community", "trust", "tutorial", "review", "launch", "launching")
    )

    missing: list[str] = []
    if not has_product_or_topic:
        missing.append("product/category")
    if not has_audience:
        missing.append("target audience")
    if not has_objective:
        missing.append("primary objective")

    # Interrupt only for a materially incomplete brief. The specific reference
    # sunscreen example has product, audience, and an objective signal.
    if len(missing) == 0:
        return None

    budget = parse_budget_inr(raw_goal, DEFAULT_BUDGET_INR)
    b_str = format_inr(budget)

    if "product/category" in missing:
        question = (
            f"Before I allocate your simulated {b_str}, what type of product or audience should I match creators to? "
            "(This changes which creators and trend categories qualify.)"
        )
        options = [
            f"Skincare / beauty tutorials for college students (balanced) · {b_str}",
            f"Tech gadgets & apps for young Indians (reach focus) · {b_str}",
            f"Exam-prep / education for students (engagement focus) · {b_str}",
            f"Broad brand awareness across top categories · {b_str}",
        ]
    elif "target audience" in missing:
        question = (
            f"Who should this simulated {b_str} campaign primarily reach?"
        )
        options = [
            "College students and young Indian audiences",
            "Working professionals and founders",
            "Parents and family shoppers",
            "Broad India-wide digital audience",
        ]
    else:
        question = (
            f"Quick check before I finalize your simulated {b_str} plan — should I optimize for maximum views, "
            "or prioritize higher engagement & community trust?"
        )
        options = [
            f"{raw_goal.strip()} — focus on maximum reach for young Indian audiences",
            f"{raw_goal.strip()} — focus on engagement & tutorials for college students",
            f"{raw_goal.strip()} — balanced reach and engagement",
        ]

    return {
        "needs_clarification": True,
        "question": question,
        "missing_aspects": missing,
        "options": options,
        "original_goal": raw_goal.strip(),
    }


class LLMClient:
    """Provider-agnostic LLM wrapper (Groq/OpenAI-compatible OR Gemini OR offline fallback)."""

    def __init__(
        self,
        provider: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        gemini_api_key: str | None = None,
        gemini_model: str | None = None,
    ) -> None:
        prov = (provider if provider is not None else LLM_PROVIDER).strip().lower()
        oa_key = (api_key if api_key is not None else LLM_API_KEY).strip()
        oa_base = (base_url if base_url is not None else LLM_BASE_URL).strip().rstrip("/")
        oa_model = (model if model is not None else LLM_MODEL).strip() or "openai/gpt-oss-120b"
        gem_key = (gemini_api_key if gemini_api_key is not None else GEMINI_API_KEY).strip()
        gem_model = (gemini_model if gemini_model is not None else GEMINI_MODEL).strip() or "gemini-2.5-flash"

        self.provider = "offline"
        self.base_url = oa_base
        self.api_key = ""
        self.model = ""
        self._gemini_client = None

        if prov == "openai_compatible" and oa_key:
            self.provider = "openai_compatible"
            self.api_key = oa_key
            self.model = oa_model
        elif oa_key and prov in ("", "groq", "openai"):
            self.provider = "openai_compatible"
            self.api_key = oa_key
            self.model = oa_model
        elif gem_key:
            try:
                from google import genai  # type: ignore

                self._gemini_client = genai.Client(api_key=gem_key)
                self.provider = "gemini"
                self.api_key = gem_key
                self.model = gem_model
            except Exception:
                self._gemini_client = None

    @property
    def is_live(self) -> bool:
        return self.provider in ("openai_compatible", "gemini")

    @property
    def mode(self) -> str:
        if self.provider == "openai_compatible":
            return "openai_compatible_live"
        if self.provider == "gemini":
            return "gemini_live"
        return "offline_fallback_no_api_key"

    def _call_chat(
        self,
        prompt: str,
        max_tokens: int = 320,
        temperature: float = 0.0,
        timeout: int = 30,
        retries: int = 3,
    ) -> str | None:
        """Execute a single prompt against the configured provider with 429 backoff."""
        if self.provider == "openai_compatible":
            url = f"{self.base_url}/chat/completions"
            headers = {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            }
            payload = {
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
            delay = 8.0
            for attempt in range(retries + 1):
                try:
                    resp = requests.post(url, headers=headers, json=payload, timeout=timeout)
                    if resp.status_code == 200:
                        data = resp.json()
                        choices = data.get("choices") or []
                        if choices:
                            msg = choices[0].get("message") or {}
                            content = msg.get("content")
                            if isinstance(content, str) and content.strip():
                                return content.strip()
                        return None
                    if resp.status_code in (429, 500, 502, 503, 504) and attempt < retries:
                        ra = resp.headers.get("Retry-After")
                        wait_s = float(ra) if (ra and ra.replace(".", "", 1).isdigit()) else delay
                        wait_s = min(max(wait_s, 4.0), 65.0)
                        time.sleep(wait_s)
                        delay = min(delay * 2.0, 60.0)
                        continue
                    return None
                except requests.RequestException:
                    if attempt < retries:
                        time.sleep(delay)
                        delay = min(delay * 2.0, 60.0)
                        continue
                    return None
            return None

        if self.provider == "gemini" and self._gemini_client is not None:
            delay = 6.0
            for attempt in range(retries + 1):
                try:
                    response = self._gemini_client.models.generate_content(
                        model=self.model,
                        contents=prompt,
                    )
                    text = (response.text or "").strip()
                    return text or None
                except Exception as exc:
                    err_s = str(exc)
                    if ("429" in err_s or "RESOURCE_EXHAUSTED" in err_s) and attempt < retries:
                        time.sleep(delay)
                        delay = min(delay * 2.0, 60.0)
                        continue
                    return None
        return None

    def check_brief_ambiguity(self, raw_goal: str) -> dict[str, Any] | None:
        """Return one clarification payload for a genuinely incomplete brief."""
        return check_brief_ambiguity(raw_goal)

    def estimate_post_views(
        self,
        context: dict[str, Any],
        global_median_views: float,
    ) -> tuple[float, str]:
        """Baseline B: Ask live LLM to guess next-post views from pre-post context ONLY."""
        if self.is_live:
            prompt = (
                'Respond with ONLY valid JSON: {"predicted_views":100000}\n'
                f"Context: {json.dumps(context, ensure_ascii=False)}"
            )
            text = self._call_chat(prompt, max_tokens=100, temperature=0.0, timeout=20, retries=1)
            if text:
                json_match = re.search(r"\{.*?\}", text, re.DOTALL)
                if json_match:
                    try:
                        payload = json.loads(json_match.group(0))
                        val = float(payload.get("predicted_views", 0))
                        if val > 0:
                            return val, self.mode
                    except (ValueError, json.JSONDecodeError):
                        pass
                nums = [float(n.replace(",", "")) for n in NUMBER_RE.findall(text)]
                nums = [n for n in nums if n >= 100]
                if nums:
                    return nums[0], self.mode

        prior_all = context.get("prior_all_avg_views")
        last_views = context.get("last_post_views")
        cat_avg = context.get("category_30d_avg_views") or global_median_views
        if prior_all and last_views:
            guess = 0.50 * float(last_views) + 0.35 * float(prior_all) + 0.15 * float(cat_avg)
        elif prior_all:
            guess = 0.70 * float(prior_all) + 0.30 * float(cat_avg)
        else:
            guess = float(cat_avg)
        return max(1.0, guess), "offline_fallback_no_api_key"

    def parse_campaign_goal(self, raw_goal: str, default_budget_inr: int = DEFAULT_BUDGET_INR) -> CampaignIntent:
        """Parse 1–2 sentences into structured CampaignIntent (live LLM or deterministic offline)."""
        budget = parse_budget_inr(raw_goal, default_budget_inr)

        if self.is_live:
            valid_cats = list(CATEGORY_HINTS.keys())
            prompt = (
                "Extract a campaign brief JSON from the manager's goal. Do NOT invent metrics.\n"
                f"Allowed categories: {valid_cats}\n"
                "Return ONLY JSON with keys: product (str), audience (str), primary_objective "
                '("reach"|"engagement"|"balanced"), target_categories (list[str]), '
                "keywords (list[str]), avoid_keywords (list[str]), max_creators (int 1..20).\n\n"
                f"Goal: {raw_goal}"
            )
            text = self._call_chat(prompt, max_tokens=260, temperature=0.0, timeout=20, retries=1)
            if text:
                m = re.search(r"\{.*\}", text, re.DOTALL)
                if m:
                    try:
                        data = json.loads(m.group(0))
                        cats = [c for c in data.get("target_categories", []) if c in valid_cats]
                        obj = data.get("primary_objective", "balanced")
                        if obj not in ("reach", "engagement", "balanced"):
                            obj = "balanced"
                        mc = max(1, min(20, int(data.get("max_creators", 8))))
                        return CampaignIntent(
                            raw_goal=raw_goal,
                            budget_inr=budget,
                            product=str(data.get("product", "Campaign product"))[:120],
                            audience=str(data.get("audience", "Indian digital audience"))[:120],
                            primary_objective=obj,
                            target_categories=cats,
                            keywords=[str(k) for k in data.get("keywords", [])][:12],
                            avoid_keywords=[str(k) for k in data.get("avoid_keywords", [])][:8],
                            max_creators=mc,
                        )
                    except (ValueError, json.JSONDecodeError):
                        pass

        # Deterministic offline parser
        t = raw_goal.lower()
        target_cats = [cat for cat, hints in CATEGORY_HINTS.items() if any(h in t for h in hints)]

        m_prod = re.search(r"launching\s+(?:a|an|our)?\s*([^.,]+?)(?:\s+for\s+|\s+with\s+|\s+and\s+|$)", t)
        product = m_prod.group(1).strip() if m_prod else raw_goal[:60].strip()
        m_aud = re.search(r"for\s+([^.,]+?)(?:\s+and\s+|\s+with\s+|$)", t)
        audience = m_aud.group(1).strip() if m_aud else "Indian youth & digital audience"

        if any(w in t for w in ("awareness", "reach", "views", "eyeballs")):
            objective = "reach"
        elif any(w in t for w in ("engagement", "comments", "likes", "community", "trust")):
            objective = "engagement"
        else:
            objective = "balanced"

        m_cap = re.search(r"(?:max|at most|up to|top)\s+(\d{1,2})\s+creators?", t)
        max_creators = max(1, min(20, int(m_cap.group(1)))) if m_cap else 8

        stop = {"we", "are", "launching", "a", "an", "for", "and", "have", "with", "want", "to", "in", "on", "the", "of", "our", "budget", "lakh", "crore", "rs", "inr"}
        kws = [w for w in re.findall(r"[a-z]{3,}", t) if w not in stop][:10]
        avoid_kws = []
        m_avoid = re.search(r"avoid\s+([^.,]+)", t)
        if m_avoid:
            avoid_kws = [w for w in re.findall(r"[a-z]{3,}", m_avoid.group(1)) if w not in stop][:5]

        return CampaignIntent(
            raw_goal=raw_goal,
            budget_inr=budget,
            product=product,
            audience=audience,
            primary_objective=objective,
            target_categories=target_cats[:4],
            keywords=kws,
            avoid_keywords=avoid_kws,
            max_creators=max_creators,
        )

    def parse_revision(self, message: str, current_intent: CampaignIntent) -> tuple[str, CampaignIntent, str | None]:
        """Parse plain-language follow-up edits like 'Cut budget to ₹6,00,000' or 'Why not Creator_012?'"""
        t = message.lower().strip()
        updated = current_intent.model_copy(deep=True)
        cid = _normalize_creator_id(message)

        if cid and any(p in t for p in ("why not", "why was", "why isn't", "explain", "what about", "tell me about")):
            return "explain_creator", updated, cid
        if cid and any(p in t for p in ("drop", "remove", "exclude", "skip", "cut creator")):
            if cid not in updated.excluded_creators:
                updated.excluded_creators.append(cid)
            updated.forced_creators = [c for c in updated.forced_creators if c != cid]
            return "exclude_creator", updated, cid
        if cid and any(p in t for p in ("include", "add", "force", "book", "override", "back")):
            if cid not in updated.forced_creators:
                updated.forced_creators.append(cid)
            updated.excluded_creators = [c for c in updated.excluded_creators if c != cid]
            return "include_creator", updated, cid
        if any(p in t for p in ("budget", "cut", "reduce", "increase", "raise", "₹", "lakh", "crore", "rs")):
            new_b = parse_budget_inr(message, current_intent.budget_inr)
            if new_b != current_intent.budget_inr:
                updated.budget_inr = new_b
                return "update_budget", updated, None
        m_cap = re.search(r"(?:max|at most|up to|limit to|only)\s+(\d{1,2})\s+creators?", t)
        if m_cap:
            updated.max_creators = max(1, min(20, int(m_cap.group(1))))
            return "update_max_creators", updated, None
        if any(p in t for p in ("allow flagged", "include flagged", "try watchlist", "override flag")):
            updated.allow_flagged_creators = True
            return "allow_flagged", updated, None
        if any(p in t for p in ("remove flagged", "swap out anyone flagged", "no flagged", "strict audit", "clean only")):
            updated.allow_flagged_creators = False
            return "strict_audit", updated, None
        if any(p in t for p in ("tutorial", "tutorials", "how-to", "howto")):
            if "Howto & Style" not in updated.target_categories:
                updated.target_categories.append("Howto & Style")
            if "tutorial" not in updated.keywords:
                updated.keywords.append("tutorial")
            return "refocus_topics", updated, None
        if "engagement" in t:
            updated.primary_objective = "engagement"
            return "update_objective", updated, None
        if "reach" in t or "views" in t:
            updated.primary_objective = "reach"
            return "update_objective", updated, None

        stop = {"focus", "more", "on", "please", "try", "prefer", "with", "the", "and"}
        extra = [w for w in re.findall(r"[a-z]{4,}", t) if w not in stop][:4]
        if extra:
            updated.keywords = list(dict.fromkeys(updated.keywords + extra))[:12]
            return "refine_keywords", updated, None
        return "no_change", updated, cid

    def narrate_plan(self, plan: PlanPayload) -> tuple[str, str, list[str]]:
        """Generate grounded executive summary; block ANY ungrounded LLM numbers."""
        det_text = deterministic_narrative(plan)
        if not self.is_live:
            return det_text, "deterministic_template", []

        payload_dict = plan.model_dump()
        context_for_llm = {
            "totals": payload_dict["totals"],
            "allocations": [
                {
                    "creator_id": a["creator_id"],
                    "posts_booked": a["posts_booked"],
                    "total_spend_inr_simulated": a["total_spend_inr_simulated"],
                    "expected_p50_views": a["expected_p50_views"],
                    "expected_p10_views": a["expected_p10_views"],
                    "expected_p90_views": a["expected_p90_views"],
                    "trend_status": a["trend_status"],
                    "brand_fit_score": a["brand_fit_score"],
                }
                for a in payload_dict["allocations"]
            ],
            "watchlist_count": len(payload_dict["watchlist"]),
        }
        prompt = (
            "Write a concise 2–3 sentence campaign recommendation for a non-technical brand manager.\n"
            "STRICT RULE: Use ONLY exact numbers present in the JSON below (copy digits faithfully; "
            "do NOT calculate, round differently, or invent any number). Label ₹ fees as simulated.\n\n"
            f"JSON:\n{json.dumps(context_for_llm, ensure_ascii=False)}"
        )
        text = self._call_chat(prompt, max_tokens=220, temperature=0.0, timeout=20, retries=1)
        if not text:
            return det_text, "deterministic_template", []

        is_ok, bad_tokens = validate_text_against_payload(text, payload_dict)
        if is_ok:
            return text, "grounded_llm", []
        return det_text, "fallback_ungrounded_number_blocked", bad_tokens


# Backwards-compatible alias for Day 1/2 imports
GeminiClient = LLMClient
