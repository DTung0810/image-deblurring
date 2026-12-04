# Stop, resume and transfer

Request an orderly stop and wait for a published checkpoint.

~~~sh
uv run --locked diconat stop --run /persistent/experiments/diconat/formal/baseline/RUN_ID --wait --timeout 120
uv run --locked diconat status --run /persistent/experiments/diconat/formal/baseline/RUN_ID
~~~

Ctrl+C and SIGTERM set the same stop condition. An in-progress optimizer update finishes before its state is saved. If an evaluation is interrupted, resume repeats it from the designated checkpoint. If power is lost, the committed lineage excludes the uncommitted journal suffix.

Use `resume --run RUN_DIR --machine MACHINE --checkpoint latest --compatibility strict` on the proven identical execution environment. The latest checkpoint contains optimizer, scheduler, RNG, sample permutation/cursor, phase and committed-history references. A corrupt payload can recover from a verified retained ancestor.

On another approved target, stop the source, run `transfer export --run RUN_DIR`, and copy the emitted `run_bundle.tar` and adjacent `SHA256SUMS`. Then run `transfer import --bundle /path/to/run_bundle.tar --machine MACHINE` and resume the imported directory with `--compatibility migrated`. Use the same manifests and recipe. Transfer keeps the prior attempt, committed history, best and necessary pending checkpoint. GPU parity across distinct fingerprints is established through the migration test.
