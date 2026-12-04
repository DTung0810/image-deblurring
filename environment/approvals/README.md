# Formal approval records

`diconat doctor --approve --gate-index PATH --machine MACHINE` verifies G0–G7, metric and preflight evidence, and writes the G8 approval to `HOST_ID/EXECUTION_FINGERPRINT/environment_approval.json`. The report paths are relative to the machine output root. The repository stores generated approvals on the machine and the run retains immutable copies under provenance and the relevant attempt.

See §10.5 and §14.5 of the specification for fingerprint fields, evidence and verification.
