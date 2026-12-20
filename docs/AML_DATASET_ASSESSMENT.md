# AML dataset assessment

IBM [AML-Data](https://github.com/IBM-Labs/AML-Data) is the principal AML research candidate. IBM describes a virtual-world generator producing transfers, purchases and other transactions, with `Is Laundering` tagging **simulated laundering activity**. The [IBM paper](https://research.ibm.com/publications/realistic-synthetic-financial-transactions-for-anti-money-laundering-models) documents synthetic typologies and transaction networks. This is not a confirmed real-world suspicious activity report, investigator outcome, alert disposition or legal finding. A source row's `Is Laundering=0` is a simulator negative, not proof that a real bank account is clean.

The 11 declared HI-Small columns can describe bank/account endpoints, paid and received amounts/currencies, payment format, minute time and the pattern flag. They do not establish status revisions, trusted arrival, alert/case history or certified account feed coverage. The duplicate `Account` headers require positional verification before parsing. Multi-account flow and temporal transfer sequences are **candidate graph inputs**; no point-in-time production graph is approved.

[IBM AMLSim](https://github.com/IBM-Labs/AMLSim) is a different simulator focused on synthetic laundering patterns and graph algorithms. The third-party Kaggle example mirror has unresolved license and schema; it is not interchangeable with AML-Data HI-Small. Elliptic's illicit Bitcoin node class is another AML research signal, not a bank transaction laundering label.

Future AML candidates such as rapid pass-through, fragmentation and repeated relationships remain blocked where link provenance, coverage, currency reconciliation and status availability are missing. No final AML rule or threshold is implemented.
