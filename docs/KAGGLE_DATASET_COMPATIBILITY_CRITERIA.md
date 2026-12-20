# Future dataset compatibility assessment for Increment 6

No dataset is selected, downloaded or treated as Swiss bank data in Increment 5. Assess each candidate with documented evidence before use.

| Criterion | Evidence to collect | Failure mode |
| --- | --- | --- |
| Schema | Row grain, transaction types, signed amount, currency, account IDs | Posting and economic events confused |
| Direction | Incoming and outgoing flows with stable impacted account | One-sided history masquerades as net flow |
| Time | Event, observation and trusted availability timestamps with resolution | Retrospective leakage |
| Outcomes | Fraud or AML target definition, confirmation and correction history | Alerts treated as labels |
| Coverage | Certified feed inventory, account windows and late arrival policy | Missing rows interpreted as zero |
| Graph | Stable in-tenant node and economic edge identifiers | Fabricated or duplicate relationships |
| Cold Start | New-account and counterparty chronology | Random split hides deployment behavior |
| Imbalance | Class frequency and viable temporal support | Unstable estimates |
| Provenance and license | Source, synthetic or real status, usage rights and restrictions | Unauthorized reuse |
| Domain fit | Geography, payment rails, account population and currency mix | Unsupported Swiss bank equivalence |

For each feature use `DATASET_FEATURE_MAPPING_TEMPLATE.csv` and classify `DIRECT`, `DERIVABLE`, `PARTIALLY_SUPPORTED`, `UNAVAILABLE` or `UNVERIFIED`. A derivation must state its source fields, time availability and leakage controls. The blank template deliberately leaves all mappings `UNVERIFIED`.
