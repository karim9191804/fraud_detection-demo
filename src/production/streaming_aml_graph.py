import json
import logging
import os
from collections import defaultdict, deque

logger = logging.getLogger(__name__)

_instance = None


class StreamingAMLGraphProcessor:
    def __init__(self, max_buffer=500):
        self.max_buffer = max_buffer
        self.events = deque(maxlen=max_buffer)

        self.account_to_accounts_to = defaultdict(set)
        self.destination_to_sources = defaultdict(set)
        self.email_to_accounts = defaultdict(set)
        self.device_to_accounts = defaultdict(set)
        self.merchant_to_accounts = defaultdict(set)

        self.triplet_count = defaultdict(int)
        self.account_count = defaultdict(int)
        self.email_count = defaultdict(int)
        self.device_count = defaultdict(int)
        self.merchant_count = defaultdict(int)

    def _norm(self, v, default="UNK"):
        v = str(v or "").strip()
        return v if v else default

    def _find_cycle(self, src: str, dst: str, max_depth: int = 4) -> list:
        """
        BFS from dst through account_to_accounts_to edges, looking for src.
        Returns [dst, ..., src] if a path back to src exists (= cycle confirmed).
        Empty list means no cycle found within max_depth hops.
        Only inspects committed edges (before update() adds the current TX).
        """
        if src == "UNK" or dst == "UNK" or src == dst:
            return []
        queue = deque([(dst, [dst])])
        visited = {dst}
        while queue:
            node, path = queue.popleft()
            if len(path) >= max_depth:
                continue
            for neighbor in self.account_to_accounts_to.get(node, set()):
                if neighbor == src:
                    return path + [src]   # cycle: path from dst back to src
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append((neighbor, path + [neighbor]))
        return []

    # Sprint 22 — plafond de saturation, identique à la constante `10` déjà
    # utilisée dans TOUS les termes `min(x, 10)` de score() ci-dessous.
    # Preuve d'équivalence (SPRINT_22_REPORT.md §7) : pour tout x réel,
    # min(saturating_count, 10) == min(x, 10) — puisque saturating_count
    # == x tant que x <= 10, et == 10 dès que x >= 10, exactement comme
    # min(x, 10) lui-même. Vérifié empiriquement à 1/5/9/10/11/20/100/1000
    # occurrences (score() strictement identique à chaque point).
    _SCORE_SATURATION_CAP = 10

    def update(self, tx: dict):
        account = self._norm(tx.get("account_from", tx.get("account_id", tx.get("client_id", tx.get("account_number")))))
        account_to = self._norm(tx.get("account_to", tx.get("Account_To")))
        email = self._norm(tx.get("client_email"))
        device = self._norm(tx.get("device"))
        merchant = self._norm(tx.get("merchant"))

        event = {
            "account": account,
            "account_to": account_to,
            "email": email,
            "device": device,
            "merchant": merchant,
        }
        self.events.append(event)

        # Sprint 22 — compteurs saturants (bornés à _SCORE_SATURATION_CAP)
        # au lieu d'une croissance entière non bornée. score() n'a jamais
        # consommé ces compteurs qu'à travers min(x, 10) — voir preuve
        # d'équivalence ci-dessus. Les champs bruts account_hits/email_hits/
        # device_hits/merchant_hits (retournés par score() pour du diagnostic)
        # reflètent donc désormais la valeur saturée, jamais lue en dehors de
        # ce fichier (aucun consommateur externe trouvé, voir rapport §6).
        cap = self._SCORE_SATURATION_CAP
        self.account_count[account] = min(self.account_count[account] + 1, cap)
        self.email_count[email] = min(self.email_count[email] + 1, cap)
        self.device_count[device] = min(self.device_count[device] + 1, cap)
        self.merchant_count[merchant] = min(self.merchant_count[merchant] + 1, cap)

        # Structures à TOPOLOGIE requise pour la détection de cycle (BFS) —
        # INCHANGÉES, volontairement non bornées. Voir SPRINT_21_REPORT.md
        # §18-19 : une éviction naïve détruit la détection de cycle différé.
        self.account_to_accounts_to[account].add(account_to)
        self.destination_to_sources[account_to].add(account)

        # Sprint 22 — ensembles à cardinalité plafonnée (_SCORE_SATURATION_CAP
        # membres distincts maximum par clef) : score() ne consomme ces
        # ensembles que via len(...), lui-même toujours plafonné à
        # min(len, 10) — voir preuve d'équivalence ci-dessus. Une fois le
        # plafond atteint, un nouveau membre distinct n'est simplement plus
        # ajouté (mais un membre déjà présent reste un no-op idempotent,
        # comme pour un set() classique).
        for _d, _key, _member in (
            (self.email_to_accounts, email, account),
            (self.device_to_accounts, device, account),
            (self.merchant_to_accounts, merchant, account),
        ):
            _s = _d[_key]
            if len(_s) < cap or _member in _s:
                _s.add(_member)

        triplet = (account, email, device)
        self.triplet_count[triplet] = min(self.triplet_count[triplet] + 1, cap)

    def score(self, tx: dict) -> dict:
        account = self._norm(tx.get("account_from", tx.get("account_id", tx.get("client_id", tx.get("account_number")))))
        account_to = self._norm(tx.get("account_to", tx.get("Account_To")))
        email = self._norm(tx.get("client_email"))
        device = self._norm(tx.get("device"))
        merchant = self._norm(tx.get("merchant"))

        reasons = []

        account_hits = self.account_count.get(account, 0)
        email_hits = self.email_count.get(email, 0)
        device_hits = self.device_count.get(device, 0)
        merchant_hits = self.merchant_count.get(merchant, 0)

        # Compter aussi la destination courante avant update()
        source_target_set = set(self.account_to_accounts_to.get(account, set()))
        if account != "UNK" and account_to != "UNK":
            source_target_set.add(account_to)
        distinct_dests = len(source_target_set)
        email_shared = len(self.email_to_accounts.get(email, set()))
        device_shared = len(self.device_to_accounts.get(device, set()))
        merchant_shared = len(self.merchant_to_accounts.get(merchant, set()))

        # Compter aussi la transaction courante avant update()
        hub_source_set = set(self.destination_to_sources.get(account_to, set()))
        if account != "UNK" and account_to != "UNK":
            hub_source_set.add(account)
        hub_sources = len(hub_source_set)

        triplet = (account, email, device)
        triplet_hits = self.triplet_count.get(triplet, 0)

        # Cycle detection — BFS on committed edges (before update() adds this TX)
        _cycle_raw    = self._find_cycle(account, account_to, max_depth=4)
        cycle_detected = len(_cycle_raw) > 0
        cycle_path_str = ""
        if cycle_detected:
            full_cycle    = [account] + _cycle_raw   # [A, B, ..., A]
            cycle_path_str = " → ".join(full_cycle)

        score = min(
            1.0,
            0.03 * min(account_hits, 10)
            + 0.03 * min(email_hits, 10)
            + 0.03 * min(device_hits, 10)
            + 0.02 * min(merchant_hits, 10)
            + 0.05 * min(distinct_dests, 10)
            + 0.06 * min(email_shared, 10)
            + 0.07 * min(device_shared, 10)
            + 0.10 * min(triplet_hits, 10)
            + 0.12 * min(hub_sources, 10)
            + (0.35 if cycle_detected else 0.0)   # cycle is a strong AML signal
        )

        if distinct_dests >= 3:
            reasons.append(f"🕸️ Fan-out live: {distinct_dests} destinations")
        if hub_sources >= 3:
            reasons.append(f"🎯 Hub suspect: {hub_sources} sources vers {account_to}")
        if email_shared >= 2:
            reasons.append(f"📧 Email partagé: {email_shared} comptes")
        if device_shared >= 2:
            reasons.append(f"📱 Device partagé: {device_shared} comptes")
        if triplet_hits >= 2:
            reasons.append(f"🔁 Triplet récurrent: {triplet_hits} occurrences")
        if merchant_shared >= 3:
            reasons.append(f"🏪 Merchant relié à {merchant_shared} comptes")
        if cycle_detected:
            reasons.append(f"🔄 Cycle blanchiment: {cycle_path_str}")

        return {
            "aml_graph_score": round(score, 4),
            "aml_graph_reasons": reasons,
            "account_hits": account_hits,
            "email_hits": email_hits,
            "device_hits": device_hits,
            "merchant_hits": merchant_hits,
            "distinct_dests": distinct_dests,
            "aml_graph_source_fanout": distinct_dests,
            "laundering_source_account": account,
            "affected_accounts": list(source_target_set)[:20],
            "email_shared_accounts": email_shared,
            "device_shared_accounts": device_shared,
            "merchant_shared_accounts": merchant_shared,
            "hub_sources": hub_sources,
            "hub_target_account": account_to,
            "affected_sources": list(hub_source_set)[:20],
            "triplet_hits": triplet_hits,
            "account_to": account_to,
            "cycle_detected": cycle_detected,
            "cycle_path": cycle_path_str,
        }

    _SNAPSHOT_PATH = "outputs/runtime/streaming_aml_graph_snapshot.json"

    def save_snapshot(self, path: str = None):
        path = path or self._SNAPSHOT_PATH
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            data = {
                "events": list(self.events),
                "account_to_accounts_to": {k: list(v) for k, v in self.account_to_accounts_to.items()},
                "destination_to_sources": {k: list(v) for k, v in self.destination_to_sources.items()},
                "email_to_accounts": {k: list(v) for k, v in self.email_to_accounts.items()},
                "device_to_accounts": {k: list(v) for k, v in self.device_to_accounts.items()},
                "merchant_to_accounts": {k: list(v) for k, v in self.merchant_to_accounts.items()},
                "triplet_count": {"|".join(k): v for k, v in self.triplet_count.items()},
                "account_count": dict(self.account_count),
                "email_count": dict(self.email_count),
                "device_count": dict(self.device_count),
                "merchant_count": dict(self.merchant_count),
            }
            with open(path, "w", encoding="utf-8") as f:
                json.dump(data, f)
            logger.info("StreamingAMLGraph snapshot saved (%d events) -> %s", len(self.events), path)
        except Exception as e:
            logger.warning(f"StreamingAMLGraph save_snapshot failed: {e}")

    def load_snapshot(self, path: str = None):
        path = path or self._SNAPSHOT_PATH
        try:
            if not os.path.exists(path):
                logger.info("StreamingAMLGraph: no snapshot found, starting fresh")
                return
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            self.events = deque(data.get("events", []), maxlen=self.max_buffer)
            self.account_to_accounts_to = defaultdict(set, {k: set(v) for k, v in data.get("account_to_accounts_to", {}).items()})
            self.destination_to_sources = defaultdict(set, {k: set(v) for k, v in data.get("destination_to_sources", {}).items()})
            self.email_to_accounts = defaultdict(set, {k: set(v) for k, v in data.get("email_to_accounts", {}).items()})
            self.device_to_accounts = defaultdict(set, {k: set(v) for k, v in data.get("device_to_accounts", {}).items()})
            self.merchant_to_accounts = defaultdict(set, {k: set(v) for k, v in data.get("merchant_to_accounts", {}).items()})
            self.triplet_count = defaultdict(int, {tuple(k.split("|")): v for k, v in data.get("triplet_count", {}).items()})
            self.account_count = defaultdict(int, data.get("account_count", {}))
            self.email_count = defaultdict(int, data.get("email_count", {}))
            self.device_count = defaultdict(int, data.get("device_count", {}))
            self.merchant_count = defaultdict(int, data.get("merchant_count", {}))
            logger.info("StreamingAMLGraph snapshot loaded (%d events) <- %s", len(self.events), path)
        except Exception as e:
            logger.warning(f"StreamingAMLGraph load_snapshot failed: {e}")


def get_streaming_aml_graph() -> StreamingAMLGraphProcessor:
    global _instance
    if _instance is None:
        _instance = StreamingAMLGraphProcessor()
        _instance.load_snapshot()
        logger.info("✅ Streaming AML Graph initialisé")
    return _instance
