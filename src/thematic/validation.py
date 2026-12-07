"""Audit metrics that make every run inspectable and reportable."""

from __future__ import annotations

from collections import Counter
from typing import Any


def compute_audit(state: Any) -> dict[str, Any]:
    segs = state.segments
    codes = state.codes
    coded_segments = {c.segment_id for c in codes}
    verified = sum(1 for c in codes if c.quote_verified)
    sc_sizes = [len(s.code_ids) for s in state.subcategories]
    cat_sizes = [len(c.subcategory_ids) for c in state.categories]
    codes_in_cats = sum(
        len(next(s for s in state.subcategories if s.subcategory_id == sid).code_ids)
        for cat in state.categories for sid in cat.subcategory_ids
    )
    issue_counts = Counter(i["type"] for i in state.id_issues)

    def pct(a: int, b: int) -> float:
        return round(100 * a / b, 1) if b else 0.0

    limit = getattr(state.config, "max_label_words", 2)
    long_sc = [s.name for s in state.subcategories if len(s.name.split()) > limit]
    long_cat = [c.name for c in state.categories if len(c.name.split()) > limit]

    cfg = state.config
    kp = [c for c in codes if c.unit == "key_point"]
    kp_status = Counter(c.key_point_status for c in kp)
    usage = list(getattr(state, "segment_usage", {}).values())
    req = [u.get("successful_requests", 0) for u in usage if u]
    tok = [u.get("total_tokens", 0) for u in usage if u]

    return {
        "coding_unit": getattr(cfg, "coding_unit", "open_code"),
        "use_summarizer": getattr(cfg, "use_summarizer", True),
        "key_points_exact": kp_status.get("exact", 0),
        "key_points_repaired": kp_status.get("repaired", 0),
        "key_points_not_found": kp_status.get("not_found", 0),
        "key_point_exact_pct": pct(kp_status.get("exact", 0) + kp_status.get("repaired", 0), len(kp)) if kp else None,
        "model_requests_per_segment_mean": round(sum(req) / len(req), 1) if req else None,
        "tokens_per_segment_mean": round(sum(tok) / len(tok)) if tok else None,
        "max_label_words": limit,
        "long_subcategory_names": long_sc,
        "long_category_names": long_cat,
        "n_segments": len(segs),
        "n_segments_coded": len(coded_segments),
        "n_segments_failed": len(state.failures),
        "segment_coverage_pct": pct(len(coded_segments), len(segs)),
        "n_codes": len(codes),
        "codes_per_segment_mean": round(len(codes) / len(coded_segments), 2) if coded_segments else 0,
        "n_unique_code_labels": len({c.unit_text().lower() for c in codes}),
        "quotes_verified": verified,
        "quote_verification_pct": pct(verified, len(codes)),
        "n_semantic_codes": sum(1 for c in codes if c.code_type == "semantic"),
        "n_latent_codes": sum(1 for c in codes if c.code_type == "latent"),
        "n_subcategories": len(state.subcategories),
        "codes_per_subcategory_mean": round(sum(sc_sizes) / len(sc_sizes), 2) if sc_sizes else 0,
        "singleton_subcategories": sum(1 for x in sc_sizes if x == 1),
        "n_unassigned_codes": len(state.unassigned_code_ids),
        "code_assignment_pct": pct(len(codes) - len(state.unassigned_code_ids), len(codes)),
        "n_categories": len(state.categories),
        "subcategories_per_category_mean": round(sum(cat_sizes) / len(cat_sizes), 2) if cat_sizes else 0,
        "n_unassigned_subcategories": len(state.unassigned_subcategory_ids),
        "codes_reaching_a_category_pct": pct(codes_in_cats, len(codes)),
        "id_issues": dict(issue_counts),
        "tokens": state.usage.model_dump(),
    }
