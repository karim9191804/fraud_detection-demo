# Cold Start feature requirements

Feature values and availability are separate. `AVAILABLE` can contain a genuine zero or false. `MISSING_INPUT` means a required optional raw field, such as a device token or beneficiary token, was not supplied. `HISTORY_UNAVAILABLE` means no relevant coverage assertion was known at the cutoff. `INSUFFICIENT_HISTORY` means coverage is partial or the statistic needs more eligible events. `NOT_APPLICABLE` is used for beneficiary comparisons on a non-transfer target. Unavailable entries serialize with a null value and explicit missing-input names where relevant.

A fully certified empty window permits available zero transaction, outgoing-transfer, and distinct-beneficiary counts. It does not fabricate a mean, dispersion, deviation, or recency. A missing beneficiary token is never interpreted as a new beneficiary. A beneficiary not observed in a complete 30-day window yields false **within that window only**; it does not prove account or beneficiary creation. An unseen account token without certified history remains `HISTORY_UNAVAILABLE`, not a new-account flag.

No Cold Start model, fallback risk rule, score, or final route is implemented. The Swiss bank must confirm history depth, posting status semantics, identifier persistence, coverage certification, and authorized optional fields before these reference features become candidate model inputs.
