# Food to Kitchen validation-only tuning and frozen evaluation

> Implementation: use superpowers:executing-plans; independent review before publication.

Goal: Improve Food→Kitchen within a bounded, auditable search, retaining data,
semantic IDs, architecture and native scoring. Do not promise superiority.

Design: A separate runner loads the pinned original SIR tool at bdc5616. c00 is
the three existing native-scored control checkpoints, reused read-only. Seven
new configurations are screened on seed42. The two best new configurations are
confirmed on seeds43/44, for at most eleven new training jobs. Early stopping,
batch size, original candidate pool and scoring weights remain fixed.

Configurations relative to c00: c01 lr5e-5; c02 lr2e-4; c03 temperature.05;
c04 temperature.2; c05 generation loss.5; c06 CPF.03; c07 combines c01/c03/c05/c06.
Within training: original mean NDCG5/10 policy and earlier exact ties.
Across configurations: prefer all-four-metric nondegradation versus c00, then
mean NDCG5/10, mean HR5/10, NDCG10, and fixed candidate-ID tie. Final selection
uses all three seeds; retain c00 if no eligible improvement. Report every attempt.
No baseline test metric enters candidate selection. Freeze before evaluating only
the selected three checkpoints on test; evaluate native scoring without writing
any original SIR report. Compare matched seeds, never stitch maxima.

Resource decision explicitly confirmed by user: keep four-card total cap. Run no
GPU job until the GenCDR baseline has all twelve verified test receipts/results
and no own baseline processes. Afterwards admit only empty GPU0--3, >=12GiB free,
utilization<=5%, 24GiB host/job, existing host pressure checks and24GiB output disk.
At most four HPO jobs by default. Output on home filesystem; no process signals.

Provenance: original SIR experiments/test reports already exist and their outcomes
may have been inspected. Mark this a post-hoc tuning study; never claim an unseen
test. Do not extend the budget until success. GenCDR here is reconstruction on
common assets; SIR receives extra tuning budget, disclose that asymmetry. Training
and validation records immutable, per-job and controller OS locks, stable runtime
GPU affinity for checkpoint continuation. Existing tests/checkpoints unchanged.

- [x] RED tests: bounded candidates, objective/nondegradation, wait gate, no early
  test access, control reuse and preservation, native scoring and final freeze.
- [x] Implement separate policy and runner using original train/evaluate code.
- [x] Test real tiny-model training/evaluation plus scheduler/resource behavior.
- [x] Independent review, regression, docs and pinned GitHub deployment.

Verification: 10 focused tests including actual tiny-model training, frozen native
evaluation, old report preservation, real pinned-source child import, complete
11-training/3-test scheduler flow and idempotence. Full regression: 400 tests,
OK, 2 existing Linux-only checks skipped on Windows. Two full-suite Git clone
checks initially exposed inherited empty Windows Git credential-config variables;
local-only child Git environments now exclude those injected entries. No runtime
server configuration was changed. Independent review found no P1/P2 blocker and
its physical-GPU UUID binding recommendation was implemented and re-reviewed.
Real server GPU execution remains to be verified after deployment.
