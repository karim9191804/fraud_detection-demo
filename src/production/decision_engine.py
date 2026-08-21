def compute_final_score(tx_type, fusion_score, aml_score, config):
    scoring_cfg = config.get("scoring", {})

    if tx_type == "deposit":
        weights = scoring_cfg.get("deposit", {})
    else:
        weights = scoring_cfg.get("payment", {})

    # Defaults mirror config_prod.yaml — must stay in sync
    w_fusion = float(weights.get("fusion_weight", 0.50))
    w_aml    = float(weights.get("aml_weight", 0.50))

    aml_norm = aml_score / 100.0 if aml_score > 1 else aml_score

    # For payments without AML signal, keep the ML/risk fusion score to avoid halving high-confidence frauds.
    if tx_type != "deposit" and aml_norm <= 0.0:
        return min(1.0, max(0.0, float(fusion_score)))

    w_total = w_fusion + w_aml
    final   = (w_fusion * fusion_score + w_aml * aml_norm) / w_total
    return min(1.0, final)


def compute_decision(final_score, config):
    decision_cfg = config.get("decision", {})

    # Defaults mirror config_prod.yaml — must stay in sync
    legit_max   = float(decision_cfg.get("legit_max", 0.20))
    suspect_max = float(decision_cfg.get("suspect_max", 0.40))

    if final_score < legit_max:
        return "LEGIT", "ALLOW", False

    elif final_score < suspect_max:
        return "SUSPECT", "REVIEW", True

    else:
        return "FRAUD", "BLOCK", True


def process_decision(tx, fusion_score, aml_score, config, aml_details=None):
    tx_type = tx.get("tx_type", "payment")

    final_score = compute_final_score(
        tx_type,
        fusion_score,
        aml_score,
        config
    )

    decision, action, review_required = compute_decision(final_score, config)

    # Court-circuit BLOCK : pattern AML avéré même sans fusion score
    # (cold-start ou compte inconnu du modèle de fusion)
    if decision != "FRAUD" and aml_details:
        score_rules = float(aml_details.get("score_rules", 0))
        is_laundering = bool(aml_details.get("is_laundering", False))
        block_threshold = float(
            config.get("decision", {}).get("aml_rules_block_threshold", 0.75)
        )
        if score_rules >= block_threshold or (is_laundering and score_rules >= 0.60):
            decision, action, review_required = "FRAUD", "BLOCK", True
            final_score = max(final_score, block_threshold)

    return {
        "fusion_score": fusion_score,
        "aml_score": aml_score,
        "final_score": round(min(1.0, final_score), 4),
        "decision": decision,
        "action": action,
        "review_required": review_required
    }
