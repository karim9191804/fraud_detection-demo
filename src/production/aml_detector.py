"""
AML Detector — XGBoost + Règles BCT + Graphe Glissant
Architecture finale : sans GNN (effondrement gradient sur IBM AML 0.1% fraudes)
"""
import os, sys, pickle, logging, json, hashlib
from pathlib import Path
import numpy as np

# Resolve project root relative to this file (src/production/ → ../../)
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

logger = logging.getLogger(__name__)

BCT_LOW    = 8_000
BCT_MEDIUM = 30_000
BCT_HIGH   = 50_000

_instance = None


def _stable_str_hash(s: str) -> int:
    """Hash entier déterministe et stable entre processus/redémarrages.

    Sprint 9 : remplace le hash() natif Python utilisé précédemment pour
    encoder des features ML (feat_bank_from/feat_bank_to/feat_fmt_enc) —
    hash() natif est randomisé par processus (PYTHONHASHSEED, PEP 456), donc
    non reproductible d'un redémarrage à l'autre à entrée strictement
    identique (démontré et prouvé causalement dans SPRINT_8_REPORT.md §7).
    MD5 est utilisé uniquement comme digest déterministe non cryptographique
    (pas de garantie de sécurité requise ici — simple encodage de feature),
    stdlib uniquement, aucune dépendance ajoutée.
    """
    return int(hashlib.md5(s.encode("utf-8")).hexdigest(), 16)

class AMLDetector:
    def _normalize_name(self, s: str) -> str:
        s = str(s or '').strip().lower()
        for ch in ['_', '-', '.', ',', ';', ':', '/', '\\']:
            s = s.replace(ch, ' ')
        s = ' '.join(s.split())
        return s

    def __init__(self):
        self.xgb_model         = None
        self.encoders          = {}
        self.features          = []
        self._fmt_encoder      = None  # Sprint 15 : LabelEncoder training pour feat_fmt_enc
        self._emb_scaler       = None  # Sprint 16 : StandardScaler training (32D gnn_emb_*)
        self._tab_scaler       = None  # Sprint 16 : StandardScaler training (13D feat_*)
        self.threshold         = 0.9347
        self._aml_cols         = []   # colonnes du modèle AML (chargées depuis xgboost_aml_cols.json)
        self.graph_buffer      = []
        self.account_tx_count  = {}
        self.account_tx_dests  = {}
        self.to_account_sources = {}   # to_acc -> set of source accounts (fan_in)
        self.destination_accounts = set()  # all accounts that received money (relay detection)
        self.known_launder_sources = set()
        self.suspect_merchants = set()
        self._load_models()
        self._load_expert_sources()

    def _load_models(self):
        base = os.path.join(os.path.dirname(__file__), '..', '..', 'outputs', 'models')
        base = os.path.normpath(base)
        try:
            import xgboost as xgb
            self.xgb_model = xgb.XGBClassifier()
            self.xgb_model.load_model(os.path.join(base, 'xgboost_aml.json'))
            logger.info("✅ XGBoost AML chargé")
        except Exception as e:
            logger.warning(f"⚠️ XGBoost AML: {e}")
        try:
            with open(os.path.join(base, 'aml_encoders.pkl'), 'rb') as f:
                d = pickle.load(f)
                self.encoders = d.get('encoders', {})
                self.features = d.get('features', [])
                # Sprint 15 : la structure réelle du fichier est {'fmt': LabelEncoder(...)},
                # pas {'encoders': {...}} — les deux attributs assignés juste
                # au-dessus restent vides (bug identifié Sprint 14, non corrigé
                # ici pour rester minimal). L'attribut ci-dessous charge le
                # VRAI LabelEncoder training pour feat_fmt_enc.
                self._fmt_encoder = d.get('fmt')
                if self._fmt_encoder is not None:
                    logger.info(
                        "✅ Encodeur feat_fmt_enc (training) chargé: %d classes",
                        len(getattr(self._fmt_encoder, 'classes_', [])),
                    )
        except Exception as e:
            logger.warning(f"⚠️ Encodeurs AML: {e}")
            self._fmt_encoder = None
        try:
            with open(os.path.join(base, 'aml_threshold.pkl'), 'rb') as f:
                d = pickle.load(f)
                self.threshold = d.get('threshold', 0.9347)
                logger.info(f"✅ Seuil AML: {self.threshold:.4f} (F1={d.get('f1',0):.4f})")
        except Exception as e:
            # Sprint 19 : repli sûr conservé (self.threshold reste à sa
            # valeur par défaut 0.9347, fixée dans __init__), mais désormais
            # journalisé — ce repli change significativement le comportement
            # de décision (0.9347 vs 0.5 chargé habituellement) et devrait
            # être visible en opération, pas silencieux.
            logger.warning(f"⚠️ Seuil AML: aml_threshold.pkl indisponible, repli sur défaut {self.threshold:.4f} : {e}")
        try:
            with open(os.path.join(base, 'aml_scalers.pkl'), 'rb') as f:
                d = pickle.load(f)
                # Sprint 16 : aml_scalers.pkl['emb']/['tab'] sont les
                # StandardScaler d'entraînement retrouvés, prouvés
                # appliqués au training de xgboost_aml.json (preuve par
                # forensique des seuils de split de l'arbre —
                # SPRINT_15_REPORT.md §18-20). Chargés ici mais NON
                # appliqués si la dimension ne correspond pas exactement
                # au contrat attendu (32D / 13D) — filet de sécurité.
                _emb = d.get('emb')
                _tab = d.get('tab')
                if _emb is not None and getattr(_emb, 'n_features_in_', None) == 32:
                    self._emb_scaler = _emb
                else:
                    logger.warning("⚠️ Scaler AML 'emb' absent ou dimension != 32 — non appliqué")
                if _tab is not None and getattr(_tab, 'n_features_in_', None) == 13:
                    self._tab_scaler = _tab
                else:
                    logger.warning("⚠️ Scaler AML 'tab' absent ou dimension != 13 — non appliqué")
                if self._emb_scaler is not None and self._tab_scaler is not None:
                    logger.info(
                        "✅ Scalers AML training restaurés (emb 32D + tab 13D) — "
                        "espace d'entraînement appliqué à l'inférence XGBoost AML"
                    )
        except Exception as e:
            logger.warning(f"⚠️ Scalers AML: {e}")
        try:
            cols_path = os.path.join(base, 'xgboost_aml_cols.json')
            with open(cols_path, 'r') as f:
                self._aml_cols = json.load(f)
            logger.info(f"✅ AML cols chargées: {len(self._aml_cols)} features depuis {cols_path}")
        except FileNotFoundError:
            logger.error(
                "❌ xgboost_aml_cols.json introuvable dans %s. "
                "AMLDetector.predict_xgb retournera 0.30 par défaut. "
                "Régénérez le fichier avec src/training/train_xgboost_aml_leak_safe.py.",
                base,
            )
        except Exception as e:
            logger.error("❌ Erreur chargement xgboost_aml_cols.json: %s", e)

    def _load_expert_sources(self):
        base = str(_PROJECT_ROOT / 'outputs')
        try:
            p1 = os.path.join(base, 'known_launder_sources.json')
            if os.path.exists(p1):
                with open(p1, 'r', encoding='utf-8-sig') as f:
                    obj = json.load(f)
                for x in obj.get('sources', []):
                    name = self._normalize_name(x.get('name', ''))
                    if name:
                        self.known_launder_sources.add(name)
            logger.info(f"✅ Sources blanchiment connues: {len(self.known_launder_sources)}")
        except Exception as e:
            logger.warning(f"⚠️ known_launder_sources: {e}")

        try:
            p2 = os.path.join(base, 'suspect_accounts.json')
            if os.path.exists(p2):
                with open(p2, 'r', encoding='utf-8-sig') as f:
                    obj = json.load(f)
                for x in obj.get('suspect_merchants', []):
                    name = self._normalize_name(x.get('name', ''))
                    if name:
                        self.suspect_merchants.add(name)
                for x in obj.get('suspect_deposit_sources', []):
                    name = self._normalize_name(x.get('name', ''))
                    if name:
                        self.known_launder_sources.add(name)
            logger.info(f"✅ Merchants suspects: {len(self.suspect_merchants)}")
        except Exception as e:
            logger.warning(f"⚠️ suspect_accounts: {e}")

    def _encode_payment_format(self, raw_value) -> int:
        """Encode Payment Format/payment_type selon le LabelEncoder de
        training retrouvé (aml_encoders.pkl['fmt'], voir SPRINT_14_REPORT.md
        §12/§14, SPRINT_15_REPORT.md). Repli sur 'Wire' (comportement
        historique inchangé depuis Sprint 9) pour toute valeur absente ou
        inconnue de l'encodeur — jamais d'index inventé hors du domaine
        [0,6] appris au training.
        """
        value = str(raw_value).strip() if raw_value else 'Wire'
        if self._fmt_encoder is not None:
            try:
                return int(self._fmt_encoder.transform([value])[0])
            except ValueError:
                try:
                    return int(self._fmt_encoder.transform(['Wire'])[0])
                except Exception:
                    pass
        # Repli si l'encodeur n'a pas pu être chargé (fichier absent) :
        # ancien mécanisme hash stable Sprint 9, conservé en dernier recours.
        return _stable_str_hash(value) % 10

    def _extract_features(self, tx: dict) -> np.ndarray:
        """
        Construit le vecteur de features pour XGBoost AML.

        Format attendu par xgboost_aml.json : 45 features dans l'ordre de
        xgboost_aml_cols.json (32 gnn_emb_* + 13 feat_*).
        Les gnn_emb_* sont mis à 0.0 quand non présents dans la transaction
        (cas production sans embedding GNN préalable).

        Si _aml_cols est vide (fichier JSON manquant), retourne un vecteur
        nul 45D et logue une erreur — le modèle XGB retournera alors 0.30
        (score par défaut dans predict()).
        """
        amount = float(tx.get('amount', tx.get('Amount Paid', 0)))

        if not self._aml_cols:
            logger.error(
                "AMLDetector._extract_features: _aml_cols vide — "
                "xgboost_aml_cols.json absent au chargement. "
                "Score XGB fixé à 0.30. Relancez avec le fichier présent."
            )
            return np.zeros((1, 45), dtype=np.float32)

        # gnn_emb_* features are always 0 at inference (no real-time GNN embeddings).
        # When the model relies heavily on these (>50% of features), flag it so
        # callers know the XGB AML score is unreliable and should be downweighted.
        _gnn_emb_cols = sum(1 for c in self._aml_cols if c.startswith('gnn_emb_'))
        if _gnn_emb_cols > len(self._aml_cols) // 2:
            logger.debug(
                "AMLDetector: %d/%d features are gnn_emb_* (set to 0 at inference) — "
                "xgb_score will be unreliable; BCT rules take precedence.",
                _gnn_emb_cols, len(self._aml_cols)
            )

        acc    = str(tx.get('account_number', tx.get('client_id', tx.get('account_from', tx.get('account_id') or 'UNK'))))
        acc_to = str(tx.get('account_to', tx.get('Account_To', 'UNK')))
        recv   = float(tx.get('Amount Received', amount))

        feat_vec = []
        for col in self._aml_cols:
            if col.startswith('gnn_emb_'):
                # 0.0 quand pas d'embedding GNN disponible en temps réel
                feat_vec.append(float(tx.get(col, 0.0)))
            elif col == 'feat_total_paid':
                feat_vec.append(float(np.log1p(amount)))
            elif col == 'feat_n_tx':
                feat_vec.append(float(self.account_tx_count.get(acc, 0)))
            elif col == 'feat_log_paid':
                feat_vec.append(float(np.log1p(amount)))
            elif col == 'feat_is_reinvest':
                feat_vec.append(float(tx.get('is_deposit', 0)))
            elif col == 'feat_cross_currency':
                feat_vec.append(float(
                    tx.get('Receiving Currency', 'X') != tx.get('Payment Currency', 'X')
                ))
            elif col == 'feat_bank_from':
                # Sprint 9 : hash() natif remplacé par _stable_str_hash()
                # (déterministe entre processus) — même domaine [0,1000) conservé.
                feat_vec.append(float(_stable_str_hash(acc) % 1000))
            elif col == 'feat_bank_to':
                feat_vec.append(float(_stable_str_hash(acc_to) % 1000))
            elif col == 'feat_total_received':
                feat_vec.append(float(np.log1p(recv)))
            elif col == 'feat_over_10k':
                feat_vec.append(float(amount > 10_000))
            elif col == 'feat_over_50k':
                feat_vec.append(float(amount > 50_000))
            elif col == 'feat_over_100k':
                feat_vec.append(float(amount > 100_000))
            elif col == 'feat_amt_diff':
                feat_vec.append(float(abs(amount - recv)))
            elif col == 'feat_fmt_enc':
                # Sprint 15 : utilise le LabelEncoder training retrouvé
                # (aml_encoders.pkl['fmt']) au lieu du hash stable Sprint 9,
                # qui produisait un contrat sémantiquement différent du
                # training (Wire->2 en production vs Wire->6 au training,
                # voir SPRINT_14_REPORT.md §14). 'payment_type' est vérifié
                # en plus de 'Payment Format' (nom de champ du schéma
                # interne documenté, voir SPRINT_15_REPORT.md §6) — sans
                # effet sur le trafic réel actuel, les deux étant absents
                # du payload API réel à ce jour.
                _raw_fmt = tx.get('payment_type') or tx.get('Payment Format') or 'Wire'
                feat_vec.append(float(self._encode_payment_format(_raw_fmt)))
            else:
                feat_vec.append(0.0)

        return np.array(feat_vec, dtype=np.float32).reshape(1, -1)

    def _scale_features(self, raw_feat: np.ndarray) -> np.ndarray:
        """Sprint 16 : applique les StandardScaler d'entraînement retrouvés
        (aml_scalers.pkl['emb']/['tab']) au vecteur BRUT de 45 features,
        uniquement au moment de l'appel au modèle XGBoost AML — jamais aux
        valeurs utilisées par les règles BCT ou l'état de compte (celles-ci
        restent brutes, dérivées séparément dans _update_graph()/_bct_rules()
        depuis le dict `tx`, pas depuis ce vecteur). _extract_features()
        continue de retourner des valeurs brutes inchangées (contrat
        préservé pour tout appelant existant, voir tests Sprints 12/14/15).
        Repli sur le vecteur brut inchangé si un des deux scalers n'a pas
        pu être chargé (dimension incorrecte ou fichier absent)."""
        if self._emb_scaler is None or self._tab_scaler is None:
            return raw_feat
        raw_emb = raw_feat[:, :32]
        raw_tab = raw_feat[:, 32:45]
        scaled_emb = self._emb_scaler.transform(raw_emb)
        scaled_tab = self._tab_scaler.transform(raw_tab)
        return np.concatenate([scaled_emb, scaled_tab], axis=1).astype(np.float32)

    def _update_graph(self, tx: dict):
        # Sprint 24 — `account_from` inséré comme repli AVANT `account_id`
        # (voir SPRINT_24_REPORT.md §4/§7 pour la preuve causale complète).
        # `account_number`/`client_id` gardent leur priorité historique
        # (rétrocompatibilité — le simulateur interne les renseigne déjà
        # correctement, voir expert_interface.py). Sans ce repli, TOUTE
        # transaction soumise via l'API REST publique sans `account_id`
        # explicite s'agrégeait dans un compte partagé (chaîne précédente
        # tombait sur `account_id=""`, présent par défaut dans le schéma
        # API, qui court-circuitait `.get(..., 'UNK')` — la clef existait
        # déjà avec une valeur vide, jamais absente). `account_from` est
        # déjà l'identité canonique utilisée par StreamingAMLGraphProcessor,
        # les features GNN (_gnn_feat14 dans kafka_streaming.py), le
        # mécanisme d'empreinte de conflit du Sprint 22 (kafka_streaming.py)
        # et la recherche fraud_network — cette correction aligne
        # AMLDetector sur le reste du système, pas l'inverse.
        account = str(tx.get('account_number', tx.get('client_id', tx.get('account_from', tx.get('account_id') or 'UNK'))))
        acc_to  = str(tx.get('account_to', tx.get('account_id', 'UNK')))
        self.account_tx_count[account] = self.account_tx_count.get(account, 0) + 1
        self.account_tx_dests.setdefault(account, set()).add(acc_to)
        # fan_in et relay : uniquement pour virements bancaires (Wire/ACH),
        # pas pour les paiements retail (Credit Card) qui ont naturellement
        # beaucoup de sources différentes vers les mêmes marchands.
        _ptype = str(tx.get('payment_type', '')).lower()
        if _ptype in ('wire', 'virement', 'sepa'):
            self.to_account_sources.setdefault(acc_to, set()).add(account)
            self.destination_accounts.add(acc_to)
        self.graph_buffer.append(tx)
        if len(self.graph_buffer) > 200:
            old = self.graph_buffer.pop(0)
            old_acc    = str(old.get('account_number', old.get('client_id', old.get('account_from', old.get('account_id') or 'UNK'))))
            old_acc_to = str(old.get('account_to', old.get('account_id', 'UNK')))
            # Décrémenter la vélocité de l'ancien compte
            if self.account_tx_count.get(old_acc, 0) > 0:
                self.account_tx_count[old_acc] -= 1
            # Sprint 19 (fuite mémoire trouvée et corrigée) : contrairement à
            # account_tx_dests (ligne ci-dessous, qui retire déjà la clef
            # quand le set devient vide), account_tx_count ne retirait jamais
            # la clef même à valeur 0 — croissance non bornée du dict au fil
            # du temps (un compte unique jamais revu reste indéfiniment en
            # mémoire). `.get(account, 0)` (ligne ~310) traite déjà une clef
            # absente comme 0 — retirer la clef à 0 ne change AUCUN
            # comportement de lecture, seulement l'empreinte mémoire.
            if self.account_tx_count.get(old_acc, 0) <= 0:
                self.account_tx_count.pop(old_acc, None)
            # Retirer la destination évictée du fan-out récent (évite inflation indéfinie)
            dests = self.account_tx_dests.get(old_acc)
            if dests:
                dests.discard(old_acc_to)
                if not dests:
                    self.account_tx_dests.pop(old_acc, None)

    def _bct_rules(self, tx: dict) -> tuple:
        amount  = float(tx.get('amount', 0))
        account = str(tx.get('account_number', tx.get('client_id', tx.get('account_from', tx.get('account_id') or 'UNK'))))
        reasons, score = [], 0.0

        if amount >= BCT_HIGH:
            score = max(score, 0.95)
            reasons.append(f"🔴 Dépôt critique : {amount:,.0f} TND (> {BCT_HIGH:,})")
        elif amount >= BCT_MEDIUM:
            score = max(score, 0.90)
            reasons.append(f"🔴 Dépôt élevé : {amount:,.0f} TND (> {BCT_MEDIUM:,})")
        elif amount >= BCT_LOW:
            score = max(score, 0.75)
            reasons.append(f"⚠️ Dépôt suspect : {amount:,.0f} TND (> {BCT_LOW:,})")
        # Structuration : montants juste sous seuils BCT (évitement de déclaration)
        elif amount >= BCT_HIGH * 0.95:   # 47 500 – 49 999
            score = max(score, 0.80)
            reasons.append(f"⚠️ Structuration BCT-50K : {amount:,.0f} TND (seuil {BCT_HIGH:,})")
        elif amount >= BCT_MEDIUM * 0.95: # 28 500 – 29 999
            score = max(score, 0.72)
            reasons.append(f"⚠️ Structuration BCT-30K : {amount:,.0f} TND (seuil {BCT_MEDIUM:,})")
        elif amount >= BCT_LOW * 0.92:    # 7 360 – 7 999
            score = max(score, 0.60)
            reasons.append(f"⚠️ Structuration BCT-8K : {amount:,.0f} TND (seuil {BCT_LOW:,})")

        acc_to  = str(tx.get('account_to', tx.get('account_id', 'UNK')))
        fan_out = len(self.account_tx_dests.get(account, set()))
        fan_in  = len(self.to_account_sources.get(acc_to, set()))

        if fan_out >= 5:
            score = max(score, 0.85)
            reasons.append(f"🔴 Fan-out : {fan_out} destinations")
        elif fan_out >= 3:
            score = max(score, 0.70)
            reasons.append(f"⚠️ Dispersion : {fan_out} destinations")

        # Fan-in : plusieurs sources convergent vers la même destination (HUB)
        if fan_in >= 10:
            score = max(score, 0.90)
            reasons.append(f"🔴 Fan-in critique : {fan_in} sources -> {acc_to}")
        elif fan_in >= 5:
            score = max(score, 0.75)
            reasons.append(f"⚠️ Fan-in élevé : {fan_in} sources -> {acc_to}")
        elif fan_in >= 3:
            score = max(score, 0.55)
            reasons.append(f"⚠️ Fan-in modéré : {fan_in} sources -> {acc_to}")

        # Compte relais : reçoit ET envoie (HUB bi-directionnel)
        is_relay = (account in self.destination_accounts and fan_out >= 3)
        if is_relay:
            score = max(score, 0.72)
            reasons.append(f"🔴 Compte relais : reçoit + envoie ({fan_out} dest)")

        tx_count = self.account_tx_count.get(account, 0)
        if tx_count >= 10:
            score = max(score, 0.80)
            reasons.append(f"⚠️ Vélocité : {tx_count} TX ce compte")
        elif tx_count >= 5:
            score = max(score, 0.65)
            reasons.append(f"⚠️ Vélocité modérée : {tx_count} TX")

        if amount >= BCT_LOW and amount % 1000 == 0:
            score = max(score, 0.72)
            reasons.append(f"⚠️ Structuration (montant rond) : {amount:,.0f} TND")

        return score, reasons


    def _build_network_view(self, tx: dict) -> list:
        """
        Vue lisible du réseau autour de la transaction courante.
        Affiche les comptes liés + type de relation.
        """
        view = []

        cur_account = str(
            tx.get("account_id")
            or tx.get("account_number")
            or tx.get("client_id")
            or tx.get("Account_From")
            or "UNK"
        )

        cur_to = str(
            tx.get("account_to")
            or tx.get("Account_To")
            or tx.get("merchant")
            or "UNK"
        )

        cur_is_dep = bool(tx.get("is_deposit", False))

        if cur_is_dep:
            cur_from = str(tx.get("deposit_source_account", cur_to))
            cur_dest = cur_account
            cur_rel = "DEPOT_IN"
        else:
            cur_from = cur_account
            cur_dest = cur_to
            cur_rel = "PAYMENT_OUT"

        view.append({
            "tx_id": tx.get("tx_id", ""),
            "from": cur_from,
            "to": cur_dest,
            "relation_type": cur_rel,
            "amount": float(tx.get("amount", tx.get("TransactionAmt", 0)) or 0),
            "is_current": True
        })

        for old in getattr(self, "graph_buffer", [])[-200:]:
            old_src = str(
                old.get("account_id")
                or old.get("account_number")
                or old.get("client_id")
                or old.get("Account_From")
                or "UNK"
            )

            old_dst = str(
                old.get("account_to")
                or old.get("Account_To")
                or old.get("merchant")
                or "UNK"
            )

            old_is_dep = bool(old.get("is_deposit", False))

            if old_is_dep:
                old_from = str(old.get("deposit_source_account", old_dst))
                old_to = old_src
            else:
                old_from = old_src
                old_to = old_dst

            if cur_account in [old_from, old_to] or cur_to in [old_from, old_to]:
                if old_is_dep:
                    rel = "DEPOT_IN"
                elif old_from == cur_account:
                    rel = "PAYMENT_OUT"
                elif old_to == cur_account:
                    rel = "PAYMENT_IN"
                else:
                    rel = "RELATED"

                view.append({
                    "tx_id": old.get("tx_id", ""),
                    "from": old_from,
                    "to": old_to,
                    "relation_type": rel,
                    "amount": float(old.get("amount", old.get("TransactionAmt", 0)) or 0),
                    "is_current": False
                })

        seen = set()
        clean = []
        for r in view:
            key = (r.get("tx_id"), r.get("from"), r.get("to"), r.get("relation_type"))
            if key not in seen:
                clean.append(r)
                seen.add(key)

        return clean[:30]


    def predict(self, tx: dict) -> dict:
        self._update_graph(tx)
        amount = float(tx.get('amount', 0))

        # XGBoost score
        score_xgb = 0.30
        if self.xgb_model is not None:
            try:
                # Sprint 16 : le modèle attend l'espace standardisé (preuve
                # Sprint 15 §18-20) — _scale_features() applique les
                # scalers training juste avant l'inférence, sans jamais
                # modifier les valeurs brutes retournées par
                # _extract_features() elle-même.
                score_xgb = float(self.xgb_model.predict_proba(
                    self._scale_features(self._extract_features(tx))
                )[0][1])
            except Exception as e:
                # Sprint 19 : niveau relevé de debug à warning — une panne du
                # scoring XGBoost AML (repli sur score_xgb=0.30 constant,
                # ci-dessus) est un événement de dégradation réel, pas un
                # simple détail de diagnostic ; au niveau debug (souvent
                # désactivé en production), elle passait inaperçue.
                logger.warning(f"XGB AML error (repli score_xgb=0.30) : {e}")
            if not np.isfinite(score_xgb):
                # Sprint 19 (BLOCKER trouvé et corrigé) : un score_xgb NaN
                # n'est pas une exception Python — il traverse le fallback
                # ci-dessus sans être intercepté. Combiné à `min(1.0, ...)`
                # plus bas (§predict), un NaN produisait silencieusement
                # aml_score=1.0 (comparaisons NaN toujours False en Python
                # => min() renvoie la borne 1.0), classant potentiellement
                # une transaction légitime en fraude à tort, sans aucune
                # trace. Traité comme une panne modèle : même repli sûr que
                # l'exception (0.30), désormais journalisé au même niveau.
                logger.warning(
                    "XGB AML a produit une valeur non finie (NaN/inf) — "
                    "repli sur score_xgb=0.30"
                )
                score_xgb = 0.30

        # Règles BCT + patterns graphe
        score_rules, reasons = self._bct_rules(tx)

        # Score réseau simple
        account = str(tx.get('account_number', tx.get('client_id', tx.get('account_from', tx.get('account_id') or 'UNK'))))
        tx_count = self.account_tx_count.get(account, 0)
        fan_out = len(self.account_tx_dests.get(account, set()))

        recent_hits = 0
        for _t in self.graph_buffer[-50:]:
            acc_recent = str(_t.get('account_number', _t.get('client_id', _t.get('account_from', _t.get('account_id') or 'UNK'))))
            if acc_recent == account:
                recent_hits += 1

        network_score = min(
            1.0,
            0.04 * min(tx_count, 10) +
            0.06 * min(fan_out, 10) +
            0.03 * min(recent_hits, 10)
        )

        merchant = self._normalize_name(tx.get('merchant', ''))
        expert_boost = 0.0

        merchant_is_known_launder = (
            merchant in self.known_launder_sources
            or any(merchant and (merchant in s or s in merchant) for s in self.known_launder_sources)
        )
        merchant_is_suspect = (
            merchant in self.suspect_merchants
            or any(merchant and (merchant in s or s in merchant) for s in self.suspect_merchants)
        )

        if merchant_is_known_launder:
            expert_boost = max(expert_boost, 0.30)
            reasons.append(f"🧠 Source blanchiment connue : {merchant}")
        elif merchant_is_suspect:
            expert_boost = max(expert_boost, 0.18)
            reasons.append(f"🧠 Merchant suspect connu : {merchant}")

        if network_score >= 0.45:
            reasons.append(f"🕸️ Réseau fort : score={network_score:.2f} | tx_count={tx_count} | fan_out={fan_out}")
        elif network_score >= 0.25:
            reasons.append(f"🕸️ Réseau modéré : score={network_score:.2f} | tx_count={tx_count} | fan_out={fan_out}")

        # Fusion : 30% XGBoost + 40% Règles + 20% Réseau + 10% Expert
        if score_rules > 0:
            score_final = 0.30 * score_xgb + 0.40 * score_rules + 0.20 * network_score + 0.10 * expert_boost
        else:
            score_final = 0.75 * score_xgb + 0.15 * network_score + 0.10 * expert_boost

        score_final = min(1.0, score_final)

        # Seuil adaptatif selon montant
        thr = self.threshold
        if   amount >= BCT_MEDIUM: thr = min(thr, 0.50)
        elif amount >= BCT_LOW:    thr = min(thr, 0.65)

        is_laundering = score_final >= thr or score_rules >= 0.75

        account = str(tx.get('account_number', tx.get('client_id', tx.get('account_from', tx.get('account_id') or 'UNK'))))
        aml_total_score = min(1.0, score_final)

        return {
            'score':           round(score_final, 4),
            'score_xgb':       round(score_xgb,   4),
            'score_rules':     round(score_rules,  4),
            'network_score':   round(network_score, 4),
            'expert_boost':    round(expert_boost, 4),
            'aml_total_score': round(aml_total_score, 4),
            'is_laundering':   is_laundering,
            'reasons':       reasons,
            'threshold':     round(thr, 4),
            'fan_out':       len(self.account_tx_dests.get(account, set())),
            'network_view':  self._build_network_view(tx),
            'tx_count':      self.account_tx_count.get(account, 0),
        }

def get_aml_detector() -> AMLDetector:
    global _instance
    if _instance is None:
        _instance = AMLDetector()
    return _instance
