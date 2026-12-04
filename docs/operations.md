# Run and acceptance operations

Run commands from the repository root in Ubuntu or WSL2. Examples below use one machine profile.

~~~sh
MACHINE=configs/machines/ubuntu_server.local.yaml
uv run --locked diconat train --experiment baseline --mode smoke --machine "$MACHINE"
uv run --locked diconat train --experiment baseline --mode pilot --machine "$MACHINE"
uv run --locked diconat benchmark --experiment baseline --machine "$MACHINE"
~~~

Repeat the benchmark for each of the other five experiments. It records G2–G4 in the benchmark directory. `doctor` records G0. The GPU tests record the operator, metric, full-epoch replay, checkpoint, cross-host and pilot evidence when explicitly run against a machine. For migration evidence, export a stopped pilot from one target, import it on the other, and resume with `--compatibility migrated`. The baseline pilot passed to preflight must have two valid scheduled evaluations on the current fingerprint.

~~~sh
uv run --locked pytest -m 'not gpu' --gate-evidence
PYTHONHASHSEED=100 CUBLAS_WORKSPACE_CONFIG=:4096:8 uv run --locked pytest -m gpu -s \
  --machine-config "$MACHINE" --gate-evidence \
  --pilot-run /persistent/experiments/diconat/pilot/PILOT_ID \
  --migration-run /persistent/experiments/diconat/pilot/MIGRATED_PILOT_ID
uv run --locked ruff check .
uv run --locked ruff format --check .
~~~

If MATLAB or Octave with the image package is available, pass `--vif-reference /path/to/vifp_mscale.m` to include the checksum-verified authors' VIF implementation in the metric acceptance check.

Create the gate index from the report paths emitted by the commands and tests for the same source revision and target fingerprint. It is a JSON object whose keys are `G0`–`G7`, `metric_reports`, and `preflight_reports`. Each value is an array of objects with `report_path` relative to the machine output root and `report_sha256` calculated from the actual file bytes. Include the per-experiment G2–G4 reports for all six experiments. G8 verifies the inputs and writes the target approval.

~~~sh
uv run --locked diconat doctor --approve --gate-index /path/to/gate_index.json --machine "$MACHINE"
uv run --locked diconat train --experiment baseline --mode formal --machine "$MACHINE"
~~~

Use tmux for long sessions. Detach to leave training running. View live attempts by running TensorBoard against the run's `attempts/` directory and binding to localhost, then use an SSH tunnel for remote access. Use `stop --wait` before relinquishing the GPU or copying a run. See §13 of the specification for CLI examples and [resume](resume.md) for recovery and migration.
