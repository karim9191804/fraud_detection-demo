# Cold Start and feature availability profiles

`candidate_input_profiles` reports transaction-only, history-enriched and graph-enriched candidate eligibility with explicit unavailable reasons. It also reports unseen account, customer and counterparty plus missing KYC and payment context. These context reasons do not automatically ban transaction-only inputs; a future approved model manifest must state its required fields. Graph enrichment requires a validated graph snapshot. No graph feature is computed in Increment 5.

| Scenario | Transaction-only | History-enriched | Graph-enriched |
| --- | --- | --- | --- |
| Known account with certified complete history and graph | Candidate eligible | Candidate eligible | Candidate eligible if graph is validated |
| Unseen customer or account | Candidate eligible from available posting | Only if coverage is certified | Only if snapshot supports inductive nodes |
| Unseen counterparty | Candidate eligible | History eligibility unchanged; counterparty feature may be missing | Requires graph Cold Start protocol |
| Partial or conflicting history | Candidate eligible | Unavailable with reason | Unavailable with reason |
| Missing history | Candidate eligible | Unavailable with reason | Unavailable with reason |
| Certified empty history | Candidate eligible | Genuine zero counts under certified coverage | Requires an eligible graph snapshot |
| Missing KYC or payment context | Candidate eligible if not required by manifest | Context features unavailable | Context features unavailable |
| Missing graph | Candidate eligible | Depends on history | Unavailable with `GRAPH_UNAVAILABLE` |

The feature engine returns `HISTORY_UNAVAILABLE`, `INSUFFICIENT_HISTORY` or `MISSING_INPUT` instead of inventing values. `CERTIFIED_EMPTY` requires a caller-supplied independently verified zero observed count in the coverage resolver; the reference engine only relies on a source-certified complete interval and its visible postings. Bank onboarding must verify this claim before treating zero as a production fact.
