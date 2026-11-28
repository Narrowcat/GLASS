# R21 data SHA disabled by default

User decision, 2026-11-12: processing does not need data SHA. This supersedes
the previous benchmark policy that scanned every input before execution.

`options.hash_inputs` now defaults to false. In the global pipeline this avoids
raw/external/reference payload scans, explicit Master digest reads, calibrated
producer-array digest reads, and inline payload SHA during NPY persistence.
Normal decoding and writes are unchanged. A ctime-only hardlink update does not
trigger a fallback payload scan when hashing is disabled.

Small JSON/code fingerprints used by the existing protocols remain metadata;
they do not read image payloads. Enabling data hashing remains an explicit
optional mode and is covered by the existing opt-in tests.

All old scientific equality evidence remains historical evidence for d382479c.
Its timings include SHA work and must not be advertised as measurements of this
new execution policy. No new GPU timing is inferred by subtracting old numbers.
Production is not switched and the final campaign is not submitted.
