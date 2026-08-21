"""
LLM Explainer — Ollama local inference
Transaction signals + GNN/AML scores → explication langage naturel pour auditeurs BCT
"""

import os
import json
import time

OLLAMA_HOST  = os.getenv("OLLAMA_HOST",  "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "mistral")

# ── Métriques cumulatives (session en cours) ──────────────────────────────────
_metrics = {
    "total_calls":       0,
    "success":           0,
    "fallback":          0,
    "total_latency_s":   0.0,
    "total_tokens_gen":  0,
    "total_tokens_prompt": 0,
    "last_latency_s":    None,
    "last_tokens_gen":   None,
    "last_tokens_per_s": None,
    "last_model":        None,
}

try:
    from src.production.country_rules_registry import get_bct_note as _get_bct_note
    _USE_COUNTRY_REGISTRY = True
except ImportError:
    _USE_COUNTRY_REGISTRY = False


def get_llm_metrics() -> dict:
    """Retourne un snapshot des métriques LLM de la session en cours."""
    m = dict(_metrics)
    if m["success"] > 0:
        m["avg_latency_s"]    = round(m["total_latency_s"] / m["success"], 2)
        m["avg_tokens_gen"]   = round(m["total_tokens_gen"] / m["success"], 1)
        m["avg_tokens_prompt"]= round(m["total_tokens_prompt"] / m["success"], 1)
    else:
        m["avg_latency_s"]    = None
        m["avg_tokens_gen"]   = None
        m["avg_tokens_prompt"]= None
    m["fallback_rate"] = (
        round(m["fallback"] / m["total_calls"], 3) if m["total_calls"] > 0 else 0.0
    )
    return m


def _call_ollama(prompt: str) -> str:
    import requests
    url = f"{OLLAMA_HOST}/api/generate"
    payload = {
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {"num_predict": 500, "temperature": 0.1},
    }
    t0 = time.perf_counter()
    resp = requests.post(url, json=payload, timeout=120)
    resp.raise_for_status()
    elapsed = time.perf_counter() - t0

    data = resp.json()

    # Métriques retournées par Ollama (durées en nanosecondes)
    total_ns       = data.get("total_duration", 0) or 0
    eval_count     = data.get("eval_count", 0) or 0
    eval_ns        = data.get("eval_duration", 0) or 0
    prompt_tokens  = data.get("prompt_eval_count", 0) or 0

    latency_s      = total_ns / 1e9 if total_ns else elapsed
    tokens_per_s   = eval_count / (eval_ns / 1e9) if eval_ns > 0 else None

    _metrics["success"]           += 1
    _metrics["total_latency_s"]   += latency_s
    _metrics["total_tokens_gen"]  += eval_count
    _metrics["total_tokens_prompt"] += prompt_tokens
    _metrics["last_latency_s"]    = round(latency_s, 2)
    _metrics["last_tokens_gen"]   = eval_count
    _metrics["last_tokens_per_s"] = round(tokens_per_s, 1) if tokens_per_s else None
    _metrics["last_model"]        = data.get("model", OLLAMA_MODEL)

    return data["response"].strip()


def _build_prompt(tx: dict) -> str:
    amount = float(tx.get("amount", tx.get("TransactionAmt", 0)) or 0)
    is_dep = tx.get("is_deposit", False) or str(
        tx.get("tx_type", "")
    ).upper() in ("DEPOSIT", "DEPOSIT_SUSPECT", "DEPOSIT_NORMAL")
    tx_type   = "DÉPÔT" if is_dep else "PAIEMENT"
    merchant  = tx.get("merchant", "—")
    client    = tx.get("client_name", "—")
    location  = tx.get("location", "—")
    account   = tx.get("account_number", tx.get("account_from", tx.get("account_id", "—")))

    final_score = float(tx.get("fraud_prob", tx.get("fraud_probability", 0)) or 0)
    gnn_prob    = float(tx.get("gnn_prob",   0) or 0)
    lgbm_prob   = float(tx.get("lgbm_prob",  0) or 0)
    xgb_prob    = float(tx.get("xgb_prob",   0) or 0)
    aml_score   = float(tx.get("aml_score",  tx.get("aml_adjustment", 0)) or 0)
    fusion_prob = float(tx.get("fusion_prob", final_score) or 0)

    decision    = tx.get("decision", tx.get("expert_decision", "?"))
    action      = tx.get("action",   tx.get("decision_action", "?"))
    aml_pattern = tx.get("aml_pattern", "—")
    fan_out     = int(tx.get("aml_fan_out", tx.get("fan_out", 0)) or 0)
    tx_count    = int(tx.get("aml_tx_count", tx.get("velocity_24h", 0)) or 0)

    aml_reasons  = tx.get("aml_reasons",  []) or []
    shap_reasons = tx.get("shap_reasons", []) or []

    shap_fraud = [r for r in shap_reasons if "FRAUD" in str(r)][:4]
    shap_legit = [r for r in shap_reasons if "LEGIT" in str(r)][:3]

    shap_fraud_text = (
        "\n".join(f"  + {r}" for r in shap_fraud)
        if shap_fraud else "  (aucun signal SHAP fraude disponible)"
    )
    shap_legit_text = (
        "\n".join(f"  - {r}" for r in shap_legit)
        if shap_legit else "  (aucun contre-signal)"
    )

    aml_text = (
        "\n".join(f"  ! {r}" for r in aml_reasons[:4])
        if aml_reasons else "  Aucun pattern AML detecte (fan-out=0, velocite=0, montant normal)"
    )

    # Determine which component drove the decision
    if fusion_prob >= 0.70 and aml_score < 0.35:
        driver = (
            f"IMPORTANT : La decision est portee par les modeles ML comportementaux "
            f"(Fusion={fusion_prob:.0%}). Le score AML est FAIBLE ({aml_score:.0%}) — "
            f"aucun pattern reseau ni comportemental anormal detecte. "
            f"Score final = moyenne(ML={fusion_prob:.0%}, AML={aml_score:.0%}) = {final_score:.0%}."
        )
    elif aml_score >= 0.60 and fusion_prob >= 0.60:
        driver = (
            f"Decision portee conjointement par les modeles ML (Fusion={fusion_prob:.0%}) "
            f"ET les regles AML ({aml_score:.0%}). Score final={final_score:.0%}."
        )
    elif aml_score >= 0.60:
        driver = (
            f"Decision portee principalement par les regles AML ({aml_score:.0%}). "
            f"Modeles ML moderement actives (Fusion={fusion_prob:.0%}). Score final={final_score:.0%}."
        )
    else:
        driver = (
            f"Fusion ML={fusion_prob:.0%} | AML={aml_score:.0%} | "
            f"Score final={final_score:.0%} (moyenne des deux composantes)."
        )

    country  = str(tx.get("country", "TN") or "TN").upper()
    currency = str(tx.get("currency", "TND") or "TND").upper()
    if _USE_COUNTRY_REGISTRY:
        bct_note = _get_bct_note(amount, country, currency)
    elif amount >= 50_000:
        bct_note = "OBLIGATION BCT : Montant >= 50 000 TND -> declaration obligatoire (art. 34 loi AML)."
    elif amount >= 30_000:
        bct_note = "OBLIGATION BCT : Montant >= 30 000 TND -> declaration obligatoire (art. 34 loi AML)."
    elif amount >= 8_000:
        bct_note = "OBLIGATION BCT : Montant >= 8 000 TND -> declaration obligatoire (art. 34 loi AML)."
    else:
        bct_note = f"Pas d'obligation declarative BCT (montant {amount:,.0f} TND < seuil 8 000 TND)."

    return f"""Tu es un analyste financier senior de la Banque Centrale de Tunisie (BCT).
Redige un rapport d'analyse concis (6-8 lignes) en francais pour l'auditeur BCT.

TRANSACTION :
- Type : {tx_type} | Montant : {amount:,.0f} TND
- Client : {client} | Compte : {account}
- Destination : {merchant} | Localisation : {location}

SCORES MODELES IA :
- LightGBM (comportemental) : {lgbm_prob:.1%}
- XGBoost (IEEE-CIS) : {xgb_prob:.1%}
- GNN (reseau graphe) : {gnn_prob:.1%}
- Fusion ML totale : {fusion_prob:.1%}
- Score AML/regles metier : {aml_score:.1%}
- Score final systeme : {final_score:.1%}
- Decision : {decision} -> {action}

CONTEXTE DECISION (a respecter imperativement) :
{driver}

SIGNAUX SHAP VERS FRAUDE (features ML qui poussent vers fraude) :
{shap_fraud_text}

CONTRE-SIGNAUX SHAP VERS LEGITIME (features qui moderent le score) :
{shap_legit_text}

SIGNAUX AML / REGLES METIER :
{aml_text}
- Pattern reseau : {aml_pattern} | Fan-out : {fan_out} | Velocite 24h : {tx_count} tx

REGLEMENTATION :
{bct_note}

Redige en 6-8 lignes professionnelles EN RESPECTANT ces regles :
1. Ligne 1-2 : Identifie la SOURCE reelle de la suspicion (ML comportemental ou AML) selon CONTEXTE DECISION
2. Ligne 3-4 : Cite les 2-3 signaux SHAP les plus determinants avec leurs valeurs numeriques
3. Ligne 5 : Si des contre-signaux LEGIT existent, explique pourquoi le score n'est pas 100%
4. Ligne 6 : Obligation reglementaire BCT (copie exacte depuis REGLEMENTATION ci-dessus)
5. Ligne 6 : Ecris UNE SEULE phrase sur la reglementation BCT, basee sur REGLEMENTATION ci-dessus.
6. Ligne 7-8 : Recommandation concrete parmi : verification immediate / contact client 24h / deblocage conditionnel / classement sans suite

INTERDIT : Ne JAMAIS ecrire "obligation BCT" si REGLEMENTATION dit "Pas d'obligation". Ne jamais inventer de signaux absents."""


def explain_transaction(tx: dict) -> str:
    """
    Genere une explication LLM (Ollama local) pour la transaction tx.
    tx : dict issu de _fraud_store ou du pipeline production.
    Retourne str — explication ou message de fallback si Ollama indisponible.
    """
    _metrics["total_calls"] += 1
    try:
        return _call_ollama(_build_prompt(tx))
    except Exception as exc:
        _metrics["fallback"] += 1
        return _fallback_explanation(tx) + f"\n\n[Ollama indisponible ({OLLAMA_HOST}) — {type(exc).__name__}: {exc}]"


def _fallback_explanation(tx: dict) -> str:
    """Explication deterministe hors-LLM basee sur les signaux disponibles."""
    amount      = float(tx.get("amount", 0) or 0)
    final_score = float(tx.get("fraud_prob", tx.get("fraud_probability", 0)) or 0)
    decision    = tx.get("decision", tx.get("action", tx.get("decision_action", "—")))
    fan_out     = int(tx.get("aml_fan_out",  0) or 0)
    tx_count    = int(tx.get("aml_tx_count", 0) or 0)
    aml_reasons = (
        tx.get("aml_reasons", [])
        or tx.get("shap_reasons", [])
        or tx.get("fraud_reasons", [])
        or []
    )

    lines = [
        f"Decision : {decision} — Score final : {final_score:.1%}",
        f"Montant : {amount:,.0f} TND — Compte : {tx.get('account_number', '?')}",
    ]
    if aml_reasons:
        lines.append("Signaux detectes :")
        for r in aml_reasons[:4]:
            lines.append(f"  . {r}")
    if fan_out >= 3:
        lines.append(f"  . Fan-out : {fan_out} destinations distinctes")
    if tx_count >= 5:
        lines.append(f"  . Velocite : {tx_count} transactions en 24h")
    if amount >= 8_000:
        lines.append("-> Obligation declarative BCT art.34 applicable.")

    return "\n".join(lines)
