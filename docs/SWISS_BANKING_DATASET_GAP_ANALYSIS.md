# Swiss banking representativeness gaps

The comparison below is against `SWISS_BANKING_FIELD_MAPPING.csv`, `SWISS_FEATURE_AVAILABILITY_MATRIX.csv` and the candidate feature registry. No public dataset is certified as a Swiss bank sample.

| Requirement | PaySim | IBM AML HI-Small | Elliptic | Other candidates |
| --- | --- | --- | --- | --- |
| Account-to-account incoming and outgoing flow | Synthetic sender/receiver transfer; posting legs not observed | Synthetic economic transfers with two amount/currency sides; postings not observed | Bitcoin transaction graph, not bank accounts | ULB/IEEE lack stable verified account endpoints; BAF is applications |
| CHF and multi-currency original amounts | No per-row currency | Multi-currency names documented; CHF and ISO mapping not verified locally | Bitcoin semantics | Per-row currency generally absent/unverified |
| Domestic/cross-border classification | Not provided | Bank IDs are not countries; cannot infer border | Not bank geography | Unverified |
| Customer-account relationship and KYC | Not certified | Transaction CSV lacks versioned relationship/KYC | No bank customer | BAF applicant fields are a different task |
| Posting lifecycle, trusted arrival, labels-as-of | Absent | Absent | Absent | Absent or unverified |
| Certified account/feed completeness | Absent | Absent | Absent | Absent |
| Payment rail, standing/instant and merchant context | Synthetic `type` only | `Payment Format` documented; Swiss rail equivalence unverified | Not applicable | IEEE e-commerce product fields do not establish rail |
| AML patterns and directed graph | No confirmed AML target | Synthetic laundering patterns and account flows | Illicit Bitcoin graph | No comparable bank AML graph |

Operational volumes, institution population, cross-border mix, fraud rates, customer segmentation and any regulatory suitability cannot be inferred from these public datasets. A Swiss bank would need independent source mapping, legal authorization, as-of coverage/label certification and representativeness review before production claims.
