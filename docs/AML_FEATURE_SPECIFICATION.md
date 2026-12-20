# Generic AML indicator inventory

These are candidate **indicators**, not detection rules or findings. An indicator may inform an alert; an alert may lead to an investigation; only an independently confirmed outcome can become an evaluation label. No threshold, sanctions screening, automated report or regulatory compliance claim is implemented.

| Indicator | Required inputs | Temporal constraint | Current limitation |
| --- | --- | --- | --- |
| Rapid incoming to outgoing movement | Both posted flow directions, currency, economic linkage | Incoming funds must be available before subsequent outgoing decision | Attribution of funds and FX policy unverified |
| Repeated transfers | Stable transfer and counterparty IDs | Count only prior available posted transfers | Source linkage and correction ordering unverified |
| Fragmentation | Exact same-currency amounts and verified economic events | Compare only prior windows; exclude equal-time events | No approved size threshold or business rationale |
| Counterparty concentration | Complete in/out feeds and stable counterparty IDs | Compute from an as-of certified window | Missing external counterparties bias shares |
| Circular relationships | Tenant-scoped linked graph edges | Every edge and node available at historical snapshot cutoff | Cross-bank graph and ownership semantics absent |
| Unusual flow change | Certified disjoint baseline and recent windows | Both windows known by decision cutoff | Customer seasonality and policy unapproved |
| Multi-account activity | Authorized versioned customer-account relationships | Relationships observed before decision | No approved customer identity or ownership feed |
| Cross-border and currency behavior | Verified jurisdictions and currency/FX history | Geography and rates available as-of decision | Currency alone cannot establish border crossing |

Every indicator needs bank source approval, tested late-arrival and correction policy, tenant isolation, Cold Start handling and analyst workflow definition before implementation. The seven executable Increment 5 features are primitive account posting summaries, not AML indicators or final alerts.
