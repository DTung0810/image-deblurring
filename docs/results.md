# Evaluation and reporting

Reference scores live in `references/paper_results.csv`. Generated results are stored under the configured output root. A run's final table and report are written to `reports/`; immutable evaluation directories contain per-image scores and metadata. Plots and CSVs are regenerated from committed history using `diconat plot --run RUN_DIR`. Live TensorBoard events can include work that has yet to be committed.

For `diconat compare --selection selection.json`, supply a JSON object with a `runs` array. Each entry identifies the formal `experiment`, `run` path, `run_id`, GoPro `checkpoint_id` and `evaluation_id`. Include `hide_evaluation_id` for the baseline when its HIDE evaluation exists. Relative run paths resolve from the selection file's directory. The comparison contains measured values, signed deltas, six-run convergence overlays and the source history identities.

Use `diconat evaluate` for a separate inspection of a checkpoint and `diconat export` for inference weights. The project reports the actual observations and the paper's 32.86 dB GoPro and 30.66 dB HIDE reference values. The training artifacts include reproducibility metadata and evidence for any strict-resume claim.
