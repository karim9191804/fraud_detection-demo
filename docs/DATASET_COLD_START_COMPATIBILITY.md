# Cold Start compatibility

“Unseen in training” is measurable from a chronological split. “New to a financial institution” requires institution-wide, certified prehistory and is **unverified for every public candidate**.

| Dataset | Account/customer/counterparty novelty | Historical observation | Graph induction |
| --- | --- | --- | --- |
| PaySim | `nameOrig`/`nameDest` can identify simulator participants; customer versus account is not certified. | Relative steps only; no completeness certification. | New simulator nodes/edges can be studied by step after source verification. |
| IBM AML HI-Small | Bank+account pairs can define tenant-scoped synthetic account novelty. No customer relationship supplied in the transaction CSV. | Missing trusted availability and certified full-feed windows. | Synthetic multi-account flows promising; edge as-of provenance must be measured. |
| ULB | No account, customer or counterparty ID. | No account history. | No graph. |
| IEEE-CIS | Proxy card/device attributes are incomplete and must not be asserted to be customer/account IDs. | Source identity joins missing for some rows. | No verified account graph. |
| BAF | Application attributes do not establish payment account history. | Month buckets do not certify bank history. | No transfer graph. |
| Elliptic | Transaction-node novelty can be studied; it is not bank account novelty. | Time-step ordering, no trusted edge availability. | Inductive and transductive benchmarks must be separated; future neighbor features excluded. |
| AMLSim mirror | Unverified. | Unverified. | Unverified. |

Synthetic schema-2 evaluation maps `impacted_account_token` to account novelty. It explicitly emits `MISSING_CUSTOMER_IDENTIFIER` because `BankingPostingV2` has no customer ID, and `BENEFICIARY_HISTORY_UNKNOWN` for a known counterparty without certified beneficiary history. It never creates a customer ID from the account. All novelty queries are restricted to training samples available by the training cutoff.

Schema-2 history cohorts preserve the resolved coverage state: `PARTIAL` maps to `LIMITED_HISTORICAL_COVERAGE`, `MISSING` to `MISSING_HISTORICAL_COVERAGE`, `CONFLICTING` and `UNCERTIFIED` to separate explicit cohorts, and clean `CERTIFIED_COMPLETE` to `CERTIFIED_COMPLETE_HISTORY_30D`. `CERTIFIED_EMPTY` requires available zero incoming and outgoing counts before assigning `CERTIFIED_EMPTY_HISTORY_30D`; inconsistent counts are treated as conflicting. Additional unavailability reasons prevent a complete or empty assertion from becoming a certified-history cohort. Schema-1 cohort assignment remains unchanged.
