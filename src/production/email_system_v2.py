"""
╔══════════════════════════════════════════════════════════════╗
║         SYSTÈME EMAIL V2 — BANQUE ↔ CLIENT                  ║
║                                                              ║
║  RÈGLE STRICTE DES DESTINATAIRES :                          ║
║  ┌─────────────┬──────────────────────────────────────────┐ ║
║  │ Client      │ Email immédiat si fraude détectée         │ ║
║  │ Entreprise  │ Email immédiat si dépôt suspect           │ ║
║  │ Expert      │ Notification validation requise           │ ║
║  │ Chef DevOps │ UN SEUL email à 07h00 — rapport RLHF     │ ║
║  │             │ JAMAIS sur fraude individuelle            │ ║
║  └─────────────┴──────────────────────────────────────────┘ ║
╚══════════════════════════════════════════════════════════════╝
"""

import smtplib
import json
import os
import logging
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from datetime import datetime
from typing import Optional, Dict

logger = logging.getLogger(__name__)

# ─── Configuration Email ──────────────────────────────────────
EMAIL_CONFIG = {
    "sender":       os.getenv("FRAUD_EMAIL_SENDER",   "banque.antifraude@banktn.tn"),
    "password":     os.getenv("FRAUD_EMAIL_PASSWORD", ""),
    "smtp_server":  "smtp.gmail.com",
    "smtp_port":    587,
    "devops_chief": os.getenv("DEVOPS_CHIEF_EMAIL",   "chef.devops@banktn.tn"),
    "expert_email": os.getenv("EXPERT_EMAIL",         "expert.fraude@banktn.tn"),
    "bank_name":    "BankTN Anti-Fraude",
    "simulation":   True,
}

# ─── Compteur global d'emails par transaction ─────────────────
EMAIL_COUNTER: Dict[str, int] = {}
EMAIL_LOG_DIR = "./outputs/logs"
EMAIL_LOG_FILE = os.path.join(EMAIL_LOG_DIR, "email_log.json")

# ─── Garde-fou : 1 seul email matinal chef par jour ───────────
_DEVOPS_EMAIL_SENT_TODAY: Optional[str] = None   # date "YYYY-MM-DD"


def _load_email_log():
    global EMAIL_COUNTER
    if os.path.exists(EMAIL_LOG_FILE):
        try:
            with open(EMAIL_LOG_FILE) as f:
                raw = json.load(f)
                # Supporte les deux formats : dict (compteur) et list (log)
                if isinstance(raw, dict):
                    EMAIL_COUNTER = raw
                elif isinstance(raw, list):
                    EMAIL_COUNTER = {}
        except Exception:
            EMAIL_COUNTER = {}


def _save_email_log():
    os.makedirs(EMAIL_LOG_DIR, exist_ok=True)
    with open(EMAIL_LOG_FILE, "w") as f:
        json.dump(EMAIL_COUNTER, f, indent=2)


def get_email_count(tx_id: str) -> int:
    return EMAIL_COUNTER.get(tx_id, 0)


def get_total_emails_today() -> int:
    return sum(EMAIL_COUNTER.values())


def _increment_counter(tx_id: str):
    EMAIL_COUNTER[tx_id] = EMAIL_COUNTER.get(tx_id, 0) + 1
    _save_email_log()


# ─── Envoi réel ou simulation ─────────────────────────────────
def _send_email(to: str, subject: str, html_body: str,
                tx_id: str = None, recipient_type: str = "client") -> bool:
    """
    Envoie un email.
    recipient_type : 'client' | 'company' | 'expert' | 'devops'
    Le chef DevOps ne peut recevoir d'email que via send_daily_report_to_devops().
    """
    # ── Garde-fou : JAMAIS d'email direct au chef sur une fraude
    # ── Double garde-fou : bloque par type ET par adresse
    devops_addr = EMAIL_CONFIG.get("devops_chief", "")
    if recipient_type == "devops" or (devops_addr and to == devops_addr):
        logger.error(
            f"⛔ Email direct au chef DevOps BLOQUÉ ({to}) — "
            "utiliser send_daily_report_to_devops() uniquement à 07h00"
        )
        return False

    if tx_id:
        _increment_counter(tx_id)

    if EMAIL_CONFIG["simulation"] or not EMAIL_CONFIG["password"]:
        logger.info(f"📧 Email envoyé à {to} ({recipient_type.upper()}, SIMULATION)")
        _log_email_to_file(to, subject, html_body, tx_id, recipient_type)
        return True

    try:
        msg = MIMEMultipart("alternative")
        msg["Subject"] = subject
        msg["From"]    = f"{EMAIL_CONFIG['bank_name']} <{EMAIL_CONFIG['sender']}>"
        msg["To"]      = to
        msg.attach(MIMEText(html_body, "html", "utf-8"))
        with smtplib.SMTP(EMAIL_CONFIG["smtp_server"], EMAIL_CONFIG["smtp_port"]) as srv:
            srv.starttls()
            srv.login(EMAIL_CONFIG["sender"], EMAIL_CONFIG["password"])
            srv.sendmail(EMAIL_CONFIG["sender"], to, msg.as_string())
        logger.info(f"✅ Email envoyé → {to}")
        return True
    except Exception as e:
        logger.error(f"❌ Erreur email: {e}")
        return False


def send_html_email(to: str, subject: str, html_body: str) -> bool:
    """
    Interface générique pour mlops_interface.
    Utilisé UNIQUEMENT pour le rapport matinal chef DevOps.
    """
    if EMAIL_CONFIG["simulation"] or not EMAIL_CONFIG["password"]:
        logger.info(f"📧 Email HTML envoyé à {to} (SIMULATION)")
        _log_email_to_file(to, subject, html_body, None, "devops_morning")
        return True
    try:
        msg = MIMEMultipart("alternative")
        msg["Subject"] = subject
        msg["From"]    = f"{EMAIL_CONFIG['bank_name']} <{EMAIL_CONFIG['sender']}>"
        msg["To"]      = to
        msg.attach(MIMEText(html_body, "html", "utf-8"))
        with smtplib.SMTP(EMAIL_CONFIG["smtp_server"], EMAIL_CONFIG["smtp_port"]) as srv:
            srv.starttls()
            srv.login(EMAIL_CONFIG["sender"], EMAIL_CONFIG["password"])
            srv.sendmail(EMAIL_CONFIG["sender"], to, msg.as_string())
        logger.info(f"✅ Email HTML envoyé → {to}")
        return True
    except Exception as e:
        logger.error(f"❌ Erreur email HTML: {e}")
        return False


def _log_email_to_file(to: str, subject: str, body: str,
                       tx_id: str = None, recipient_type: str = "client"):
    log_path = os.path.join(EMAIL_LOG_DIR, "emails_sent.jsonl")
    os.makedirs(EMAIL_LOG_DIR, exist_ok=True)
    entry = {
        "ts":           datetime.now().isoformat(),
        "to":           to,
        "subject":      subject,
        "tx_id":        tx_id,
        "type":         recipient_type,
        "body_preview": body[:300],
    }
    with open(log_path, "a") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


# ══════════════════════════════════════════════════════════════
# EMAIL 1 — CLIENT (fraude détectée)
# ══════════════════════════════════════════════════════════════

def send_fraud_alert_to_client(tx: dict) -> bool:
    """Email immédiat au CLIENT quand une transaction suspecte est détectée."""
    client_name  = tx.get("client_name",  "Client")
    client_email = tx.get("client_email", "client@example.com")
    tx_id        = tx.get("tx_id",        "???")
    amount       = tx.get("amount",       0)
    tx_type      = tx.get("tx_type",      "PAIEMENT")
    fraud_prob   = tx.get("fraud_prob",   0)
    device       = tx.get("device",       "Inconnu")
    location     = tx.get("location",     "Inconnue")
    merchant     = tx.get("merchant",     "Commerçant inconnu")
    timestamp    = tx.get("timestamp",    datetime.now().strftime("%d/%m/%Y %H:%M"))
    reasons      = _generate_fraud_reasons(tx)

    subject = f"⚠️ ALERTE SÉCURITÉ — Transaction suspecte #{tx_id} bloquée"

    html = f"""
<!DOCTYPE html><html><head><meta charset="utf-8"></head>
<body style="font-family:Arial,sans-serif;background:#f4f4f4;margin:0;padding:20px">
<div style="max-width:600px;margin:0 auto;background:white;border-radius:12px;
            overflow:hidden;box-shadow:0 4px 20px rgba(0,0,0,0.1)">
  <div style="background:linear-gradient(135deg,#c0392b,#e74c3c);padding:30px;text-align:center">
    <h1 style="color:white;margin:0;font-size:24px">🚨 ALERTE SÉCURITÉ</h1>
    <p style="color:rgba(255,255,255,0.9);margin:8px 0 0">BankTN — Système Anti-Fraude</p>
  </div>
  <div style="padding:30px">
    <p style="font-size:16px">Bonjour <strong>{client_name}</strong>,</p>
    <p>Notre système a identifié une <strong style="color:#e74c3c">activité suspecte</strong>
    sur votre compte. Cette transaction a été <strong>temporairement bloquée</strong>.</p>
    <div style="background:#fff8f8;border:2px solid #e74c3c;border-radius:8px;padding:20px;margin:20px 0">
      <h3 style="margin:0 0 15px;color:#c0392b">📋 Détails de la transaction</h3>
      <table style="width:100%;border-collapse:collapse">
        <tr><td style="padding:6px 0;color:#666;width:40%">Référence</td>
            <td style="padding:6px 0;font-weight:bold">#{tx_id}</td></tr>
        <tr><td style="padding:6px 0;color:#666">Type</td>
            <td style="padding:6px 0;font-weight:bold">{tx_type}</td></tr>
        <tr><td style="padding:6px 0;color:#666">Montant</td>
            <td style="padding:6px 0;font-weight:bold;font-size:18px;color:#c0392b">{amount:,.2f} TND</td></tr>
        <tr><td style="padding:6px 0;color:#666">Date/Heure</td>
            <td style="padding:6px 0">{timestamp}</td></tr>
        <tr><td style="padding:6px 0;color:#666">Commerçant</td>
            <td style="padding:6px 0">{merchant}</td></tr>
        <tr><td style="padding:6px 0;color:#666">Appareil</td>
            <td style="padding:6px 0">📱 {device}</td></tr>
        <tr><td style="padding:6px 0;color:#666">Localisation</td>
            <td style="padding:6px 0">📍 {location}</td></tr>
        <tr><td style="padding:6px 0;color:#666">Score de risque</td>
            <td style="padding:6px 0">
              <span style="background:#e74c3c;color:white;padding:2px 10px;
                           border-radius:12px;font-weight:bold">{fraud_prob:.0%} 🔴</span>
            </td></tr>
      </table>
    </div>
    <div style="background:#fff3cd;border:1px solid #ffc107;border-radius:8px;
                padding:15px;margin:20px 0">
      <h4 style="margin:0 0 10px;color:#856404">⚠️ Éléments suspects détectés</h4>
      <ul style="margin:0;padding-left:20px">
        {"".join(f"<li style='margin:5px 0'>{r}</li>" for r in reasons)}
      </ul>
    </div>
    <div style="background:#e8f5e9;border:1px solid #4caf50;border-radius:8px;
                padding:20px;margin:20px 0;text-align:center">
      <p style="font-size:18px;font-weight:bold;margin:0 0 15px">
        ❓ Êtes-vous à l'origine de cette transaction ?
      </p>
      <p style="background:#f0f0f0;padding:10px;border-radius:6px;
                font-family:monospace;margin:10px 0">
        OUI — C'est bien moi, je confirme<br>
        NON — Je ne reconnais pas cette transaction
      </p>
    </div>
    <p style="color:#666;font-size:13px">
      ⏱️ <strong>Délai : 24 heures</strong> — Sans réponse, votre carte sera bloquée.<br>
      Urgence : <strong>71 000 000</strong> (24h/24)
    </p>
  </div>
  <div style="background:#f8f9fa;padding:15px;text-align:center;border-top:1px solid #dee2e6">
    <p style="margin:0;color:#999;font-size:12px">BankTN — Système Anti-Fraude Automatisé</p>
  </div>
</div>
</body></html>"""

    return _send_email(client_email, subject, html, tx_id, recipient_type="client")


# ══════════════════════════════════════════════════════════════
# EMAIL 2 — ENTREPRISE (dépôt suspect)
# ══════════════════════════════════════════════════════════════

def send_fraud_alert_to_company(tx: dict) -> bool:
    """Email immédiat à l'ENTREPRISE pour un dépôt suspect."""
    company_name  = tx.get("company_name",  "Entreprise")
    company_email = tx.get("company_email", "contact@company.tn")
    tx_id         = tx.get("tx_id",         "???")
    amount        = tx.get("amount",        0)
    tx_type       = tx.get("tx_type",       "DÉPÔT")
    timestamp     = tx.get("timestamp",     datetime.now().strftime("%d/%m/%Y %H:%M"))
    reasons       = _generate_fraud_reasons(tx)

    subject = f"🏢 ALERTE CONFORMITÉ — Dépôt suspect #{tx_id} | {company_name}"

    html = f"""
<!DOCTYPE html><html><head><meta charset="utf-8"></head>
<body style="font-family:Arial,sans-serif;background:#f4f4f4;margin:0;padding:20px">
<div style="max-width:600px;margin:0 auto;background:white;border-radius:12px;
            overflow:hidden;box-shadow:0 4px 20px rgba(0,0,0,0.1)">
  <div style="background:linear-gradient(135deg,#1a237e,#283593);padding:30px;text-align:center">
    <h1 style="color:white;margin:0;font-size:22px">🏦 ALERTE CONFORMITÉ BANCAIRE</h1>
    <p style="color:rgba(255,255,255,0.8);margin:5px 0 0">Service Anti-Blanchiment — BankTN</p>
  </div>
  <div style="padding:30px">
    <p>Madame/Monsieur,</p>
    <p>Nous avons détecté un <strong>dépôt présentant des caractéristiques inhabituelles</strong>
    au nom de <strong>{company_name}</strong>. Ce dépôt est soumis à vérification de conformité
    (LBC/FT).</p>
    <div style="background:#e3f2fd;border-left:4px solid #1976d2;padding:20px;margin:20px 0">
      <h3 style="margin:0 0 12px;color:#1565c0">📋 Détails du dépôt</h3>
      <table style="width:100%">
        <tr><td style="color:#666;padding:4px 0;width:40%">Référence</td>
            <td style="font-weight:bold">#{tx_id}</td></tr>
        <tr><td style="color:#666;padding:4px 0">Montant</td>
            <td style="font-weight:bold;font-size:16px;color:#1565c0">{amount:,.2f} TND</td></tr>
        <tr><td style="color:#666;padding:4px 0">Type</td><td>{tx_type}</td></tr>
        <tr><td style="color:#666;padding:4px 0">Date</td><td>{timestamp}</td></tr>
      </table>
    </div>
    <div style="background:#fff8e1;border:1px solid #ffd54f;border-radius:8px;
                padding:15px;margin:20px 0">
      <h4 style="margin:0 0 8px;color:#f57f17">⚠️ Points de vigilance</h4>
      <ul>{"".join(f"<li>{r}</li>" for r in reasons)}</ul>
    </div>
    <p><strong>Documents requis dans les 48 heures :</strong></p>
    <ol>
      <li>Justificatif de l'origine des fonds</li>
      <li>Coordonnées du donneur d'ordre</li>
      <li>Objet commercial de l'opération</li>
    </ol>
    <p style="color:#d32f2f;font-weight:bold">
      ⚠️ Sans justificatif, le dossier sera transmis aux autorités compétentes.
    </p>
    <p>Cordialement,<br><strong>Service Conformité — BankTN</strong><br>
    compliance@banktn.tn | 71 000 001</p>
  </div>
</div>
</body></html>"""

    return _send_email(company_email, subject, html, tx_id, recipient_type="company")


# ══════════════════════════════════════════════════════════════
# EMAIL 3 — EXPERT (validation requise)
# ══════════════════════════════════════════════════════════════

def send_case_to_expert(tx: dict, history: list = None) -> bool:
    """Email à l'EXPERT avec détails complets + historique."""
    tx_id      = tx.get("tx_id",        "???")
    amount     = tx.get("amount",       0)
    tx_type    = tx.get("tx_type",      "PAIEMENT")
    fraud_prob = tx.get("fraud_prob",   0)
    gnn_prob   = tx.get("gnn_prob",     0)
    xgb_prob   = tx.get("xgb_prob",     0)
    gnn_w      = tx.get("gnn_weight",   0.3)
    xgb_w      = tx.get("xgb_weight",   0.7)
    client     = tx.get("client_name",  "?")
    device     = tx.get("device",       "?")
    location   = tx.get("location",     "?")
    timestamp  = tx.get("timestamp",    "?")
    reasons    = _generate_fraud_reasons(tx)

    history_html = ""
    if history:
        rows = "".join(f"""<tr style="background:{'#ffebee' if h.get('is_fraud') else '#f1f8e9'}">
          <td style="padding:6px;border:1px solid #ddd">{h.get('date','?')}</td>
          <td style="padding:6px;border:1px solid #ddd">{h.get('amount',0):,.0f} TND</td>
          <td style="padding:6px;border:1px solid #ddd">{h.get('type','?')}</td>
          <td style="padding:6px;border:1px solid #ddd;font-weight:bold;
                     color:{'#c0392b' if h.get('is_fraud') else '#27ae60'}">
            {'🔴 FRAUDE' if h.get('is_fraud') else '🟢 OK'}</td>
        </tr>""" for h in history[-10:])
        history_html = f"""
        <h3 style="color:#555;margin-top:25px">📅 10 dernières transactions</h3>
        <table style="width:100%;border-collapse:collapse;font-size:13px">
          <tr style="background:#37474f;color:white">
            <th style="padding:8px;text-align:left">Date</th>
            <th style="padding:8px;text-align:left">Montant</th>
            <th style="padding:8px;text-align:left">Type</th>
            <th style="padding:8px;text-align:left">Statut</th>
          </tr>{rows}
        </table>"""

    subject = f"🔍 [EXPERT] Cas #{tx_id} — {amount:,.0f} TND | Score {fraud_prob:.0%}"

    html = f"""
<!DOCTYPE html><html><head><meta charset="utf-8"></head>
<body style="font-family:Arial,sans-serif;background:#f0f0f0;padding:20px">
<div style="max-width:700px;margin:0 auto;background:white;border-radius:12px;
            overflow:hidden;box-shadow:0 4px 20px rgba(0,0,0,0.15)">
  <div style="background:linear-gradient(135deg,#4a148c,#6a1b9a);padding:25px;text-align:center">
    <h1 style="color:white;margin:0;font-size:20px">🔍 VALIDATION EXPERT REQUISE</h1>
    <p style="color:rgba(255,255,255,0.8);margin:5px 0 0">
      Cas #{tx_id} — Confiance: {fraud_prob:.1%}
    </p>
  </div>
  <div style="padding:30px">
    <div style="display:flex;gap:15px;margin-bottom:20px">
      <div style="flex:1;background:#fce4ec;border-radius:8px;padding:15px;text-align:center">
        <div style="font-size:28px;font-weight:bold;color:#c62828">{fraud_prob:.0%}</div>
        <div style="color:#666;font-size:13px">Score Final</div>
      </div>
      <div style="flex:1;background:#e8eaf6;border-radius:8px;padding:15px;text-align:center">
        <div style="font-size:22px;font-weight:bold;color:#283593">{gnn_prob:.0%}</div>
        <div style="color:#666;font-size:13px">GNN ({gnn_w:.0%})</div>
      </div>
      <div style="flex:1;background:#e0f2f1;border-radius:8px;padding:15px;text-align:center">
        <div style="font-size:22px;font-weight:bold;color:#00695c">{xgb_prob:.0%}</div>
        <div style="color:#666;font-size:13px">XGBoost ({xgb_w:.0%})</div>
      </div>
    </div>
    <table style="width:100%;border-collapse:collapse;font-size:14px">
      <tr><td style="padding:8px;color:#666;background:#f8f9fa;width:35%">Client</td>
          <td style="padding:8px;font-weight:bold">{client}</td></tr>
      <tr><td style="padding:8px;color:#666;background:#f8f9fa">Montant</td>
          <td style="padding:8px;font-weight:bold;font-size:16px">{amount:,.2f} TND</td></tr>
      <tr><td style="padding:8px;color:#666;background:#f8f9fa">Type</td>
          <td style="padding:8px">{tx_type}</td></tr>
      <tr><td style="padding:8px;color:#666;background:#f8f9fa">Date/Heure</td>
          <td style="padding:8px">{timestamp}</td></tr>
      <tr><td style="padding:8px;color:#666;background:#f8f9fa">Appareil</td>
          <td style="padding:8px">📱 {device}</td></tr>
      <tr><td style="padding:8px;color:#666;background:#f8f9fa">Localisation</td>
          <td style="padding:8px">📍 {location}</td></tr>
    </table>
    <div style="background:#fff8e1;border-left:4px solid #ffc107;padding:15px;margin:20px 0">
      <strong>Pourquoi l'IA a détecté cette fraude :</strong>
      <ul style="margin:8px 0">
        {"".join(f"<li>{r}</li>" for r in reasons)}
      </ul>
    </div>
    {history_html}
    <div style="background:#e8f5e9;border:2px solid #4caf50;border-radius:8px;
                padding:20px;margin:20px 0;text-align:center">
      <p style="font-size:16px;font-weight:bold;margin:0">
        → Interface Expert : http://localhost:7860 — Onglet "Validation Expert"
      </p>
    </div>
  </div>
</div>
</body></html>"""

    return _send_email(EMAIL_CONFIG["expert_email"], subject, html, tx_id,
                       recipient_type="expert")


# ══════════════════════════════════════════════════════════════
# EMAIL 4 — CHEF DEVOPS : RAPPORT MATINAL 07h00 UNIQUEMENT
#
# ⛔ NE PAS appeler cette fonction sur une fraude individuelle
# ✅ Appelée automatiquement à 07h00 par mlops_interface.py
# ✅ Appelée manuellement via bouton "Email test DevOps"
# Contenu : statut RLHF nocturne, décision déploiement,
#           métriques COMBINED GAT+XGBoost, activité nuit
# ══════════════════════════════════════════════════════════════

def send_daily_report_to_devops(metrics: dict) -> bool:
    """
    ✅ Email matinal 07h00 → Chef d'équipe DevOps.
    Contient :
      - Statut RLHF nocturne (complété / échoué)
      - Décision déploiement (nouveau modèle déployé OU ancien conservé)
      - Métriques COMBINED GAT+XGBoost (F1, Précision, Recall, AUC)
      - Activité de la nuit précédente

    ⛔ Ne jamais appeler sur fraude individuelle.
    """
    global _DEVOPS_EMAIL_SENT_TODAY

    date_str    = datetime.now().strftime("%d/%m/%Y")
    today_key   = datetime.now().strftime("%Y-%m-%d")

    # ── Métriques COMBINED
    f1_before   = metrics.get("f1_before",   metrics.get("f1_old",   0))
    f1_after    = metrics.get("f1_after",    metrics.get("f1_new",   0))
    prec        = metrics.get("precision",   metrics.get("combined_prec",   0))
    rec         = metrics.get("recall",      metrics.get("combined_recall", 0))
    auc         = metrics.get("auc",         metrics.get("combined_auc",    0))

    # GNN seul et XGBoost seul (pour tableau comparatif)
    gnn_f1      = metrics.get("f1_staging",  metrics.get("gnn_f1",    f1_after))
    gnn_prec    = metrics.get("precision_gnn", metrics.get("gnn_precision", prec))
    gnn_rec     = metrics.get("recall_gnn",    metrics.get("gnn_recall",    rec))
    gnn_auc     = metrics.get("auc_gnn",       metrics.get("gnn_auc_roc",   auc))
    xgb_f1      = metrics.get("f1_xgb",        metrics.get("xgb_f1",        0))
    xgb_prec    = metrics.get("precision_xgb", metrics.get("xgb_precision", 0))
    xgb_rec     = metrics.get("recall_xgb",    metrics.get("xgb_recall",    0))
    xgb_auc     = metrics.get("auc_xgb",       metrics.get("xgb_auc_roc",   0))

    model_saved = metrics.get("model_saved",   metrics.get("deployed", False))
    rlhf_ok     = metrics.get("rlhf_completed", False)
    morning_ok  = metrics.get("morning_validation_done", False)
    gnn_w       = metrics.get("gnn_weight",    0.30)
    xgb_w       = metrics.get("xgb_weight",    0.70)
    rlhf_cycles = metrics.get("rlhf_cycles",   0)
    n_cases     = metrics.get("rlhf_cases",    metrics.get("n_validations", 0))
    n_fraud_v   = metrics.get("n_fraud",       0)
    n_legit_v   = metrics.get("n_legit",       0)
    alerts      = metrics.get("alerts",        [])

    delta_f1    = round(f1_after - f1_before, 4)
    delta_str   = f"+{delta_f1:.4f}" if delta_f1 >= 0 else f"{delta_f1:.4f}"
    delta_color = "#27ae60" if delta_f1 >= 0 else "#e74c3c"
    f1_color    = "#27ae60" if f1_after >= 0.75 else "#f39c12" if f1_after >= 0.60 else "#e74c3c"

    dep_color   = "#27ae60" if model_saved else "#e67e22"
    dep_icon    = "✅ DÉPLOYÉ" if model_saved else "⚠️ ROLLBACK"
    dep_msg     = (f"Nouveau modèle déployé — ΔF1 = {delta_str} | "
                   f"F1 Production précédente : {f1_before:.4f}"
                   if model_saved else
                   f"Ancien modèle conservé — F1 nouveau ({f1_after:.4f}) "
                   f"≤ F1 précédent ({f1_before:.4f})")

    alerts_html = ""
    if alerts:
        rows = "".join(f"<li style='color:#c0392b'>{a}</li>" for a in alerts)
        alerts_html = f"<h3 style='color:#e74c3c'>🚨 Alertes</h3><ul>{rows}</ul>"

    subject = (f"📊 Rapport Matinal Anti-Fraude — {date_str} | "
               f"F1={f1_after:.4f} | RLHF Cycle #{rlhf_cycles} | "
               f"{'DÉPLOYÉ' if model_saved else 'ROLLBACK'}")

    html = f"""
<!DOCTYPE html><html><head><meta charset="utf-8"></head>
<body style="font-family:Arial,sans-serif;background:#eceff1;margin:0;padding:20px">
<div style="max-width:700px;margin:0 auto;background:white;border-radius:12px;
            overflow:hidden;box-shadow:0 4px 20px rgba(0,0,0,0.1)">

  <!-- HEADER -->
  <div style="background:linear-gradient(135deg,#0d0d2e,#1a1a40);padding:30px;text-align:center">
    <div style="font-size:48px;margin-bottom:8px">🏦</div>
    <h1 style="color:#3498db;margin:0;font-size:28px;font-weight:800;letter-spacing:2px">
      RAPPORT MATINAL
    </h1>
    <p style="color:white;margin:6px 0 0;font-size:15px">
      Système Anti-Fraude — Validation Automatique
    </p>
    <p style="color:#7f8c8d;margin:8px 0 0;font-size:13px">
      📅 {datetime.now().strftime("%Y-%m-%d")} &nbsp;|&nbsp;
      ⏰ {datetime.now().strftime("%Y-%m-%d %H:%M")}
    </p>
  </div>

  <!-- DÉPLOIEMENT -->
  <div style="background:{dep_color};padding:24px;text-align:center">
    <h2 style="color:white;margin:0;font-size:22px">{dep_icon}</h2>
    <p style="color:rgba(255,255,255,0.9);margin:8px 0 0;font-size:15px">{dep_msg}</p>
  </div>

  <div style="padding:30px">

    <!-- MÉTRIQUES COMBINED -->
    <div style="margin-bottom:25px">
      <h2 style="color:#263238;margin:0 0 5px;font-size:18px">
        📊 Performance Modèle — GAT + XGBoost
      </h2>
      <p style="color:#7f8c8d;font-size:13px;margin:0 0 15px">
        Métriques COMBINED = GAT × {gnn_w:.0%} + XGBoost × {xgb_w:.0%}
      </p>
      <table style="width:100%;border-collapse:collapse;font-size:14px">
        <thead>
          <tr style="background:#0d0d2e;color:white">
            <th style="padding:12px;text-align:left">Métrique</th>
            <th style="padding:12px;text-align:center;color:#9b59b6">GAT (GNN)</th>
            <th style="padding:12px;text-align:center;color:#f39c12">XGBoost</th>
            <th style="padding:12px;text-align:center;background:#1a5276;color:white">
              ✅ Production
            </th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td style="padding:10px 12px;border:1px solid #ecf0f1;font-weight:bold">F1 Score</td>
            <td style="padding:10px;border:1px solid #ecf0f1;text-align:center;
                       color:#9b59b6;font-weight:bold">{gnn_f1:.4f}</td>
            <td style="padding:10px;border:1px solid #ecf0f1;text-align:center;
                       color:#f39c12;font-weight:bold">{xgb_f1:.4f}</td>
            <td style="padding:10px;border:1px solid #ecf0f1;text-align:center;
                       background:#eafaf1;color:#27ae60;font-weight:bold;font-size:16px">
              {f1_after:.4f} ✅</td>
          </tr>
          <tr style="background:#fafafa">
            <td style="padding:10px 12px;border:1px solid #ecf0f1;font-weight:bold">Precision</td>
            <td style="padding:10px;border:1px solid #ecf0f1;text-align:center;color:#9b59b6">{gnn_prec:.4f}</td>
            <td style="padding:10px;border:1px solid #ecf0f1;text-align:center;color:#f39c12">{xgb_prec:.4f}</td>
            <td style="padding:10px;border:1px solid #ecf0f1;text-align:center;
                       background:#eafaf1;color:#27ae60;font-weight:bold">{prec:.4f} ✅</td>
          </tr>
          <tr>
            <td style="padding:10px 12px;border:1px solid #ecf0f1;font-weight:bold">Recall</td>
            <td style="padding:10px;border:1px solid #ecf0f1;text-align:center;color:#9b59b6">{gnn_rec:.4f}</td>
            <td style="padding:10px;border:1px solid #ecf0f1;text-align:center;color:#f39c12">{xgb_rec:.4f}</td>
            <td style="padding:10px;border:1px solid #ecf0f1;text-align:center;
                       background:#eafaf1;color:#27ae60;font-weight:bold">{rec:.4f} ✅</td>
          </tr>
          <tr style="background:#fafafa">
            <td style="padding:10px 12px;border:1px solid #ecf0f1;font-weight:bold">AUC</td>
            <td style="padding:10px;border:1px solid #ecf0f1;text-align:center;color:#9b59b6">{gnn_auc:.4f}</td>
            <td style="padding:10px;border:1px solid #ecf0f1;text-align:center;color:#f39c12">{xgb_auc:.4f}</td>
            <td style="padding:10px;border:1px solid #ecf0f1;text-align:center;
                       background:#eafaf1;color:#27ae60;font-weight:bold">{auc:.4f} ✅</td>
          </tr>
        </tbody>
      </table>
    </div>

    <!-- RLHF NOCTURNE -->
    <div style="background:#e8f0fe;border-left:4px solid #3498db;
                border-radius:8px;padding:20px;margin-bottom:20px">
      <h3 style="margin:0 0 12px;color:#1a5276;font-size:16px">🔄 Cycle RLHF Nocturne</h3>
      <table style="width:100%">
        <tr>
          <td style="color:#555;padding:4px 0">📚 Cas expert utilisés</td>
          <td style="font-weight:bold;font-size:16px">{n_cases}</td>
        </tr>
        <tr>
          <td style="color:#555;padding:4px 0">⏰ Fine-tuning → Validation</td>
          <td>22h00 → 07h00</td>
        </tr>
        <tr>
          <td style="color:#555;padding:4px 0">📈 F1 Combined</td>
          <td>
            <strong>{f1_before:.4f}</strong>
            → <strong style="color:{dep_color}">{f1_after:.4f}</strong>
            <span style="color:{delta_color};font-weight:bold">({delta_str})</span>
          </td>
        </tr>
        <tr>
          <td style="color:#555;padding:4px 0">🧠 Fraudes validées</td>
          <td style="color:#e74c3c;font-weight:bold">{n_fraud_v}</td>
        </tr>
        <tr>
          <td style="color:#555;padding:4px 0">✅ Légitimes confirmés</td>
          <td style="color:#27ae60;font-weight:bold">{n_legit_v}</td>
        </tr>
      </table>
    </div>

    <!-- STATUT PIPELINE -->
    <table style="width:100%;border-collapse:collapse;margin-bottom:20px">
      <tr>
        <td style="padding:12px;border:1px solid #ecf0f1;background:#f8f9fa">
          🌙 <strong>RLHF Nocturne (22h00)</strong>
        </td>
        <td style="padding:12px;border:1px solid #ecf0f1;
                   color:{'#27ae60' if rlhf_ok else '#e74c3c'};font-weight:bold">
          {"✅ Complété" if rlhf_ok else "❌ Échoué / En attente"}
        </td>
      </tr>
      <tr>
        <td style="padding:12px;border:1px solid #ecf0f1;background:#f8f9fa">
          🌅 <strong>Validation Matinale (07h00)</strong>
        </td>
        <td style="padding:12px;border:1px solid #ecf0f1;
                   color:{'#27ae60' if morning_ok else '#e74c3c'};font-weight:bold">
          {"✅ Complétée" if morning_ok else "❌ Échouée"}
        </td>
      </tr>
      <tr>
        <td style="padding:12px;border:1px solid #ecf0f1;background:#f8f9fa">
          ⚖️ <strong>Poids Ensemble (Cycle #{rlhf_cycles})</strong>
        </td>
        <td style="padding:12px;border:1px solid #ecf0f1">
          <span style="background:#283593;color:white;padding:3px 10px;
                       border-radius:12px;font-size:13px;margin-right:8px">
            GAT: {gnn_w:.0%}
          </span>
          <span style="background:#00695c;color:white;padding:3px 10px;
                       border-radius:12px;font-size:13px">
            XGBoost: {xgb_w:.0%}
          </span>
        </td>
      </tr>
    </table>

    {alerts_html}

    <div style="background:{'#e8f5e9' if not alerts else '#fff8e1'};border-radius:8px;
                padding:15px;margin-top:10px">
      <strong>💡 Recommandation</strong><br>
      {'✅ Système stable — aucune intervention requise.' if not alerts
       else '⚠️ Vérification recommandée — alertes détectées.'}
    </div>
  </div>

  <div style="background:#0d0d2e;padding:15px;text-align:center">
    <p style="color:#7f8c8d;margin:0;font-size:12px">
      🏦 Système Anti-Fraude Automatique | PFE 2025-2026<br>
      Rapport généré automatiquement le {datetime.now().strftime("%Y-%m-%d %H:%M")}
    </p>
  </div>
</div>
</body></html>"""

    # ── Envoi via SMTP ou simulation
    result = False
    to = EMAIL_CONFIG["devops_chief"]

    if EMAIL_CONFIG["simulation"] or not EMAIL_CONFIG["password"]:
        logger.info(f"📧 [DEVOPS MORNING REPORT] → {to} | {subject}")
        _log_email_to_file(to, subject, html, None, "devops_morning")
        result = True
    else:
        try:
            msg = MIMEMultipart("alternative")
            msg["Subject"] = subject
            msg["From"]    = f"{EMAIL_CONFIG['bank_name']} <{EMAIL_CONFIG['sender']}>"
            msg["To"]      = to
            msg.attach(MIMEText(html, "html", "utf-8"))
            with smtplib.SMTP(EMAIL_CONFIG["smtp_server"], EMAIL_CONFIG["smtp_port"]) as srv:
                srv.starttls()
                srv.login(EMAIL_CONFIG["sender"], EMAIL_CONFIG["password"])
                srv.sendmail(EMAIL_CONFIG["sender"], to, msg.as_string())
            logger.info(f"✅ Rapport matinal envoyé → {to}")
            result = True
        except Exception as e:
            logger.error(f"❌ Erreur rapport matinal: {e}")

    _DEVOPS_EMAIL_SENT_TODAY = today_key
    return result


# ══════════════════════════════════════════════════════════════
# UTILITAIRES
# ══════════════════════════════════════════════════════════════

def _generate_fraud_reasons(tx: dict) -> list:
    reasons = []
    amount     = tx.get("amount",     0)
    fraud_prob = tx.get("fraud_prob", 0)
    location   = tx.get("location",   "")
    device     = tx.get("device",     "")
    tx_type    = tx.get("tx_type",    "")

    if amount > 5000:
        reasons.append(f"Montant élevé inhabituel ({amount:,.0f} TND)")
    if fraud_prob > 0.8:
        reasons.append("Score de risque très élevé — modèle GNN+XGBoost")
    if location and location not in ["Tunis", "Sfax", "Sousse"]:
        reasons.append(f"Localisation inhabituelle ({location})")
    if "DEPOSIT" in str(tx_type).upper():
        reasons.append("Dépôt nécessitant justification d'origine des fonds")
    if device and "inconnu" in str(device).lower():
        reasons.append("Appareil non reconnu")
    if not reasons:
        reasons.append("Comportement transactionnel inhabituel détecté par l'IA")
        reasons.append("Combinaison de paramètres identifiée comme à risque")
    return reasons


def simulate_client_response(tx_id: str, response: str,
                              justification: str = "") -> dict:
    return {
        "tx_id":         tx_id,
        "client_said":   response,
        "justification": justification,
        "responded_at":  datetime.now().isoformat(),
    }


class AutoFraudSystem:
    """
    Façade de production pour l'envoi d'alertes fraude via email.
    Wraps les fonctions email_system_v2 dans une interface orientée objet
    compatible avec KafkaStreamingSystem.fraud_system.
    """

    def __init__(self, model=None, device="cpu", threshold=0.50, clients_db=None):
        self.model      = model
        self.device     = device
        self.threshold  = threshold
        self.clients_db = clients_db
        self.stats = {
            "total_processed":        0,
            "frauds_detected":        0,
            "transactions_bloquees":  0,
            "emails_sent":            0,
        }

    def process_transaction(
        self,
        tx_id:        str   = "",
        fraud_prob:   float = 0.0,
        amount:       float = 0.0,
        client_email: str   = "",
        product_cd:   str   = None,
        client_name:  str   = "Client",
        account_type: str   = "Standard",
    ) -> dict:
        """Envoie les alertes email si la transaction dépasse le seuil de fraude."""
        self.stats["total_processed"] += 1

        if fraud_prob < self.threshold:
            return {"status": "APPROVED", "fraud_prob": fraud_prob}

        self.stats["frauds_detected"]       += 1
        self.stats["transactions_bloquees"] += 1

        tx = {
            "tx_id":        tx_id,
            "transaction_id": tx_id,
            "fraud_prob":   fraud_prob,
            "fraud_probability": fraud_prob,
            "amount":       amount,
            "client_email": client_email,
            "client_name":  client_name,
            "account_type": account_type,
            "product_cd":   product_cd or "",
        }

        try:
            sent = send_fraud_alert_to_client(tx)
            if sent:
                self.stats["emails_sent"] += 1
        except Exception as e:
            import logging as _log
            _log.getLogger(__name__).warning("AutoFraudSystem email error: %s", e)

        return {
            "status":     "BLOCKED",
            "fraud_prob": fraud_prob,
            "emails_sent": self.stats["emails_sent"],
        }


# ── Init au démarrage
_load_email_log()
