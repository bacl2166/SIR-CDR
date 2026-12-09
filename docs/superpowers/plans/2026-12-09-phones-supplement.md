# Phones→Electronics supplement plan

Goal: Execute the user's authorized missing training/validation on idle GPUs4--7,
preserving active Food HPO and all complete scientific outputs.

Design: Separate controller loads unchanged original a887bd3 engine, validates
the old model/runtime/readiness/smoke gates and delegates to original scheduler
and run_commands. Existing affine UUIDs are preserved, new jobs get empty cards,
completed training is never submitted for training again. No formal test release.

- [x] RED unit tests: stage skip, protected test access, empty-card/affinity logic.
- [x] Original a887 fresh-child import and model-config checks.
- [x] Original queue integration and idempotent missing-stage execution.
- [x] Independent review, regression tests and pinned GitHub deployment.

Verification: five focused tests passed, including real original a887 import,
original queue integration and idempotent rerun. Full regression405 tests passed,
two existing checks skipped. Independent review found the old-root missing-helper
dependency and confirmed its replacement with local read-only /proc inspection.
Real GPU execution remains to be confirmed on the remote server after deployment.

Production root a887 lacks newer extend_gencdr_run helper; use own read-only
/proc inventory. Never signal any process. Compatible original recovery worker
locks remain authoritative. A fixed coordinator OS lock prevents duplicate
supplement entrypoints. Scientific model code is untouched.
