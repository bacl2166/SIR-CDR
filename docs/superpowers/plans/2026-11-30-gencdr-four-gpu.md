# GenCDR four-GPU continuation

Goal: Resume the stopped home-output baseline on GPUs 0--3 only, at most four
workers, preserving the original request, model/data identities and checkpoints.

Design: A separate resource continuation tool loads the pinned, clean original
checkout (8a97702). It invokes the original train/freeze/test pipeline. A separate
immutable resource receipt records four fixed GPU UUIDs and original runtime
records/checkpoint hashes. Runtime migration is allowed only between identical
GPU models and identical torch/CUDA/config records; original runtime files remain
unchanged. This is an audited resource-policy amendment, not an exact-bitwise
continuation claim. Checkpoints resume at the last atomically saved epoch.

The original controller lock and per-job locks remain authoritative. Refuse
existing baseline workers before continuation. Never signal a process. Never
admit cards outside the four-UUID whitelist or share a card with other jobs.

- [x] Tests first: fixed whitelist, concurrency, completed-job skip, runtime
  migration guards and preservation, original request preservation.
- [x] Add `experiments/resume_gencdr_four_gpu.py`, preserving original model code.
- [x] Run focused tests and full required checks; independent code review.
- [ ] Commit and push; provide pinned deployment and read-only progress commands.

Validation: full regression 389 tests passed, 2 skipped. After adding a fresh-process
local Git clone/import provenance smoke test, all 7 continuation tests passed.
Independent reviewer found no P1/P2 issues. Real GPU execution remains to be
verified on the remote server; this host has CPU-only PyTorch.
