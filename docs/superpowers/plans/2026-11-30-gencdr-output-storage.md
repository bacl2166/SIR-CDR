# GenCDR output filesystem plan

> Use superpowers:executing-plans; retain the existing clean checkout.

Goal: Keep all frozen inputs on /Data while writing new baseline artifacts to a separate user-owned filesystem with adequate space.

Design: Add optional --output-root (parent containing batch directories). Bind the resolved output path in the immutable request, propagate it to workers, status and disk admission. No training/model/split changes. Keep the 24 GiB reserve as an explicitly engineering policy, not a measured minimum. Start an independent new baseline namespace; preserve the unstarted old declaration.

Tasks:
- Test output layout, protected input locations, child argument propagation and disk admission on the output filesystem.
- Implement optional output-root without changing the default layout.
- Add a pidfd-based helper retiring only the old idle baseline controller, refusing any workers or job artifacts after stopping new admission and settling fork/exec children.
- Verify relevant tests, obtain fresh review, commit/push and provide staged server commands.

Constraints: no raw downloads, preprocessing, deleting/moving inputs or existing results; no signals to training workers; no overriding immutable old requests; retain SIR-completion gate and all three seeds.

Verification: final regression 383 tests OK, 2 Linux-only integrations skipped on Windows. Fresh review found one idle-proof gap; fixed by refusing prior artifacts in jobs/status/logs, covered by tests and re-reviewed with no remaining important issues. Actual remote deployment and Linux retirement are not performed locally.
