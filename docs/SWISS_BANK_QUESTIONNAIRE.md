# Bank partner requirements questionnaire

Responses should identify a source owner, sample schema, retention period, allowed purpose and approval contact. **Blocking** questions must be resolved before a production mapping or historical training claim. Optional questions support later enhancement.

| Priority | Topic | Questions and evidence requested |
| --- | --- | --- |
| Blocking | Source feeds | Which posting and payment feeds exist? What are their schemas, primary keys, extraction snapshots and source owners? |
| Blocking | Payment categories | Which transfer, card, cash, refund and reversal categories are present? Are instant and standing orders explicit or absent? |
| Blocking | Account semantics | Does each row represent a balance impact? Are debit and credit signs stable? How are internal reciprocal legs and external counterparties identified? |
| Blocking | Tenant and tokens | What tenant scope and stable pseudonymization apply to transaction, account, counterparty and economic-transfer IDs? |
| Blocking | Lifecycle | Which statuses exist and what do posted, rejected, reversed and corrected mean? Supply status observation, effective, ingestion, availability and revision ordering rules. |
| Blocking | Coverage | Which feeds, event types, accounts and periods have independently certified completeness? What are watermarks, late-arrival guarantees and retention limits? |
| Blocking | Outcomes | What is a confirmed fraud or AML outcome versus alert or investigation? What are label observation, confirmation, availability, correction and retraction rules? |
| Blocking | Privacy | What data classes, purposes, access rights, tokenization, retention, deletion and cross-border restrictions apply? |
| Blocking | Integration | What are source API or batch contracts, trusted clocks, expected latency, replay support and failure handling? |
| Blocking | Decisions | What decision actions and analyst workflows are intended? Which human review, feedback and audit records are required? |
| Blocking | Deployment | What infrastructure, network, key management, monitoring and residency constraints apply? |
| Optional | Customer context | Are customer pseudonyms, account type/opening date, segment, risk band and versioned KYC available and authorized for this purpose? |
| Optional | Geography and currency | Are verified jurisdiction and currency conversion histories available? Who approves FX as-of policy? |
| Optional | Graph context | Can counterparties be represented as stable in-tenant nodes? Are third-party and external-bank edges distinguishable? |

No response is assumed by this reference project. A bank owner must approve mappings, thresholds and intended actions separately.
