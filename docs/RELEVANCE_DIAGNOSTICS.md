# Relevance diagnostics (diagnostics-only; Protocol 2.2 unchanged)

Added after the five-seed pilot showed relevance inactive in about 96% of rounds. **Nothing here changes learning**: `rho_sem`, `rho_svc`, `M`, the S3A formula, eps_M, aggregation weights, clipping, update cadence, maturity thresholds, attribution, settlement, communication and configuration are untouched (config hash / manifest unchanged).

## What is measured
**Relevance status per client update** — `federated/relevance.py::relevance_status(stats)`; logged in every aggregation round as `server.history[i]["relevance_status"]` (aligned with `clients`, `relevance`, `rho_sem`, `rho_svc`). Fields: `sem`, `svc`, `attribution_mode` (`semantic_utility` | `unit_based`), `rho_sem_defined`, `rho_svc_defined`, `svc_zero_with_evidence`, `coll_mbit`, `owned_loss_mbit`, `n_mature_batches`, `n_immature_batches`.

| `sem` | meaning |
|---|---|
| `mature_attribution_evidence` | rho_sem defined (mature batches with positive value in this claim). Neutral label: with `use_semantics=True` it is semantic-utility attribution (U_mature/V_mature); in the semantics-off ablation it is unit-based (units_del_mature/units_coll_mature) and carries no semantic information — see `attribution_mode` |
| `collection_no_mature_evidence` | rho_sem undefined; data collected in the window, or collected batches still open (waiting for delivery/maturity — not a failure) |
| `no_collection` | rho_sem undefined; nothing collected and no open batches |

| `svc` | meaning |
|---|---|
| `service_evidence` | rho_svc defined (C + L_own > 0); the value may be 0 (`svc_zero_with_evidence`) |
| `no_owned_service_flow` | rho_svc undefined (C + L_own = 0) |

Undefined is never reported as zero relevance. (As before, `M` itself is 0 when both components are undefined; the status shows which case it was.) `n_immature_batches` is the client's open-batch count at claim time and includes batches from earlier windows; stats without the key count as 0.

**Round summary** — `validation/aggregation_diagnostics.py::summarize_relevance_status`, included as `aggregation_diagnostics["relevance_status_summary"]` in each run's `evaluation.json`: status counts, joint counts, zero-with-evidence count, and multi-client rounds with every relevance zero / no component evidence / distinct relevance, plus `counts_consistent`. Runs from older code report `available: false`; so do rounds whose `clients` / `relevance` / `relevance_status` lengths differ (`reason: inconsistent_records`, with the offending round indices) — the summary never truncates or partially counts such records.

**Episode boundaries** — `MultiAUVIoUTEnv.episode_boundary_diagnostics()` (also saved as `episode_boundary_diagnostics` in `evaluation.json`): per reset, the partial window statistics that are discarded (`partial_window_discarded`, per-AUV collected / owned-loss Mbit) and the unclaimed batches that are censored (entries, V, units, delivered U so far); totals `dropped_partial_window`, `censored_V_total`; and the finite statistics refused because their episode ended (`stats_refused_episode_count`, `stats_refused_episode_mass`). This only records what the existing reset already discards.

**Mass balance** — `_ACC_KEYS` (communication protocol) now also tracks `units_del_mature`, `units_coll_mature`, `n_mature_batches`. They are additive window keys returned/merged exactly like the existing four; conservation (created = consumed + returned + discarded) is tested for rejected, expired and aggregated updates and for old-episode statistics. `steps` is not tracked.

## What this does NOT establish
- It does not make relevance active, informative or beneficial, and does not show that a changing weight improves learning.
- It does not diagnose *why* a policy collected nothing, nor whether trained policies (500-episode protocol) behave differently from the 5-episode pilot; that needs a later-checkpoint probe (not run).
- Discarded partial windows and censored batches are reported, not recovered or re-attributed. Late deliveries after claim-by-age remain unattributed (existing design limitation).
- The reference-policy measurements in `docs/final_validation_report.json` remain descriptive and were not regenerated.

## Update-window diagnostics for the relevance-evidence run (observational only)
Added to measure *why* relevance evidence is rarely available during training. Every field is observational: none is read by the environment dynamics, rewards, policies, `rho_sem`, `rho_svc`, `M`, `Z`, clipping, normalisation or aggregation. Exploration scheduling, hyper-parameters, workload, the Protocol 2.2 manifest and configuration are untouched. Counters live in `environment/window_diagnostics.py` (plain per-AUV numpy counters, one increment per event).

**Where it is recorded.** Per created update: `proto.created_log` (one row per CREATED update, including ones that never resolve) → `update_diagnostics_<tag>.json` next to the aggregation history (`{"created": [...], "settled": [...]}`; join on `uid`). Per aggregated update: `aggregation_history_<tag>.json[i]["window_diag"]` (same dict, aligned with `clients`/`updates`/`relevance_status`). Existing fields kept unchanged: `relevance_status`, `cf_rel_tv`, `cf_rel_effect`, `episode_boundary_diagnostics` (now also `partial_window_diag_discarded` per reset).

| field (in `diag`) | meaning |
|---|---|
| `noise_std` | exploration-noise std in force in the training episode that created the update (`NoiseSchedule.std(episode)`; taken from the trainer, not recomputed) |
| `train_episode` | trainer episode index (0-based) at creation |
| `env_episode_id` | environment episode id (equals `UpdatePacket.episode_id`; increments on every reset) |
| `episode_step` | environment step within that episode when the window was closed/update created |
| `t_created` | global simulated time of creation (s) |
| `fresh_steps` | environment steps in the window (since this AUV's previous update in the same episode, or since the episode start) |
| `fresh_coll_mbit` | Mbit this AUV collected in the window |
| `collect_events` | hover steps in which the AUV actually took data (units > 0) |
| `hover_steps` | hover/service steps of the AUV (with or without data) |
| `visits_started` | times the AUV entered r_dc of its target and began hovering (agrees in total with the per-sensor `visits`) |
| `fresh_owned_overflow_mbit` | overflow Mbit at sensors this AUV owned in the window |
| `total_overflow_mbit` | overflow Mbit over ALL sensors (owned or not) accumulated over THIS AUV's own window. Because AUV windows close asynchronously, `total_overflow_mbit` values are directly comparable across AUVs only when their windows cover the same simulation interval. Equal `fresh_steps` alone is insufficient if the windows start at different times. The network total over an interval is not the sum over AUVs |
| `oldest_open_age_before_claim_s` / `..._after_claim_s` | age (s since collection) of this AUV's oldest unclaimed batch just before / after the mature batches were claimed; `null` if none |

`fresh_*` counters describe only the time since the AUV's previous update was created. Statistics handed back by a rejected/expired update are part of `stats` (and `coll_mbit`/`owned_loss_mbit`) but are not added to the fresh counters; so `fresh_coll_mbit <= stats["coll_mbit"]`, with equality when nothing was returned. `fresh_coll_mbit` and `fresh_owned_overflow_mbit` are therefore deliberate re-counts of existing statistics under "fresh" semantics (needed to reconcile with network totals), not duplicates. Reset lifecycle (`MultiAUVIoUTEnv.reset`): the old episode's partial counters are captured and logged in `episode_boundary_diagnostics` first (one record per reset), then `WindowDiagnostics.reset()` zeroes every per-AUV counter and `_last_diag` is cleared before the new episode's first step.

**Not established:** these counters measure what happened; they do not say why a policy behaved as it did, do not show that relevance helps learning, and one seed cannot support any statistical claim.

### Suggested bounded diagnostic run (not launched)
```bash
python scripts/train_federated.py --method s3a_fedmatd3 --seeds 0 --episodes 200 \
    --out results/diag_protocol22_s3a_seed0_200ep
```
Default Protocol 2.2 configuration (no overrides). Estimated ~12 s/episode measured for this method, i.e. about 40 minutes plus periodic evaluation (every 50 episodes) and checkpoints (every 25 episodes, each also writing the diagnostics files). Read-out: per noise phase (episodes 0–49, 50–99, 100–149, 150–199) the fractions of updates by `relevance_status`, `fresh_coll_mbit == 0` updates, `collect_events`, `visits_started`, oldest-open-batch ages, owned versus total overflow, and `cf_rel_tv`.
