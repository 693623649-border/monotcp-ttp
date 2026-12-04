# Gate 2 Pre-Experiment Design Audit — Paper 4 (`MonoTCP-TTP v2`)

- **Reviewer**: Antigravity Gemini 4 Hydrogen Extra High
- **Date**: 2026-11-30 (Re-verification after Blocking Repairs)
- **Audited Files (Exclusive Scope)**:
  1. [`RESEARCH_PROPOSAL.md`](file:///Users/dddkazusa/Deeplearning/论文/论文4/planning/RESEARCH_PROPOSAL.md)
  2. [`EXPERIMENT_PLAN.md`](file:///Users/dddkazusa/Deeplearning/论文/论文4/planning/EXPERIMENT_PLAN.md)
  3. [`PREREG.json`](file:///Users/dddkazusa/Deeplearning/论文/论文4/planning/PREREG.json)
  4. [`split_lock.json`](file:///Users/dddkazusa/Deeplearning/论文/论文4/configs/split_lock.json)
  5. [`THEORY_AUDIT.md`](file:///Users/dddkazusa/Deeplearning/论文/论文4/planning/THEORY_AUDIT.md) (untouched; `PROVED`, plus Codex independent theory audit `PASS`)

---

## Executive Summary

All three blocking defects flagged in the initial Gate 2 audit (`BLK-1`, `BLK-2`, `BLK-3`) have been cleanly repaired and verified line-by-line across [`split_lock.json`](file:///Users/dddkazusa/Deeplearning/论文/论文4/configs/split_lock.json), [`RESEARCH_PROPOSAL.md`](file:///Users/dddkazusa/Deeplearning/论文/论文4/planning/RESEARCH_PROPOSAL.md), [`EXPERIMENT_PLAN.md`](file:///Users/dddkazusa/Deeplearning/论文/论文4/planning/EXPERIMENT_PLAN.md), and [`PREREG.json`](file:///Users/dddkazusa/Deeplearning/论文/论文4/planning/PREREG.json), with full consistency against [`THEORY_AUDIT.md`](file:///Users/dddkazusa/Deeplearning/论文/论文4/planning/THEORY_AUDIT.md). **No blocking flaws remain.** Paper 4 clears Gate 2 (`PASS`) to proceed to Stage 3 implementation.

---

## Verification of Gate 2 Criteria & Repaired Items

### 1. Data, Schema & Causal Leakage — **PASS**
- **`BLK-1` Resolved (1-to-1 Schema & Theorem 1 Alignment)**:
  - [`split_lock.json`](file:///Users/dddkazusa/Deeplearning/论文/论文4/configs/split_lock.json#L18-L51) and [`RESEARCH_PROPOSAL.md`](file:///Users/dddkazusa/Deeplearning/论文/论文4/planning/RESEARCH_PROPOSAL.md#L34) now match identically: context $h$ includes `lagged_tau_1`, `lagged_size_1`, `lagged_size_over_dr`, `lagged_size_over_cwnd_mss`, and `lagged_valid` (`0/1`), `MSS` uses logged `snd_mss` on `2024–2026` with fixed `1460` B fallback on `2019`, denominators clamp via `max(delivery_rate, 1e-6)` and `max(cwnd * MSS, 1e-6)`, candidate `size_over_cwnd_mss` mixing is removed, and candidate chunk size $s$ enters **solely** via normalized scalar $\tilde{s} = \log(1 + s/s_0)$ into `(3a)`/`(3b)` matching [`THEORY_AUDIT.md`](file:///Users/dddkazusa/Deeplearning/论文/论文4/planning/THEORY_AUDIT.md#L49-L62).
- **`BLK-3a` & `BLK-3b` Resolved (Complete Split Locks & Causal Guard)**:
  - [`split_lock.json`](file:///Users/dddkazusa/Deeplearning/论文/论文4/configs/split_lock.json#L49-L103) and [`EXPERIMENT_PLAN.md`](file:///Users/dddkazusa/Deeplearning/论文/论文4/planning/EXPERIMENT_PLAN.md#L10-L21) enforce `ack_time_ns(prev) <= sent_time_ns(curr)` and `tau_prev > 0` within `(session_id, channel)` (resetting with `lagged_valid = 0` and zero imputation on cold start, un-acked previous chunks, or `video_ts` channel switches).
  - `all_cohort_disjointness_rule` enforces zero pairwise `session_id` overlap across every pair in `(train, val, blind_test, ips_eval)`, alongside explicit `R1` `congestion_control_filter: "bbr"`, `R3` `2019->2026` `train_days_shared` / `val_days_shared` (`2019-03-01..07` / `08..09`) + CC filters (`bbr` non-IPS for `2024->25/26`; `bbr` primary / `bbr+cubic` sensitivity for `2019->26`), and explicit `L2` `checkpoint_pairing` (`2024-11-10_to_12 -> R3_2024_11_full_schema_non_ips_checkpoint`, `2025-06-17_to_20 -> R1_2025_06_full_schema_non_ips_checkpoint`) with `session_overlap_allowed_with_train_val: false`.
- **Core Puffer Safeguards Verified**:
  - `11:00 UTC` day boundary (`<YYYY-MM-DD>T11_<YYYY-MM-(D+1)>T11`), 5-tuple ACK matching `["session_id", "index", "expt_id", "channel", "video_ts"]` with spillover `tau > 0`, permanent retirement of `YouTube_Android_QUIC` (`Zenodo 14724247`), strict exclusion of candidate `ssim_index` from $h$, `2019 <-> 2026` omission of `buffer`/`cum_rebuf`, physical floor $L(h) = \max(0, \mathrm{min\_rtt}(h))$, and honest un-acked accounting (`0.25%–0.38%`, never survival right-censoring).

### 2. Protocol, Theory & Comparator Consistency — **PASS**
- **`BLK-2` Resolved (Identifiable Real-Data Metrics vs. Known-Law Oracle Audit)**:
  - [`EXPERIMENT_PLAN.md`](file:///Users/dddkazusa/Deeplearning/论文/论文4/planning/EXPERIMENT_PLAN.md#L29-L31) and [`PREREG.json`](file:///Users/dddkazusa/Deeplearning/论文/论文4/planning/PREREG.json#L9-L16) now restrict Table 1 & `H2` real single-draw Puffer `R1`–`R4` metrics strictly to identifiable **`CRPS`**, pairwise **excess CRPS ($\Delta\mathrm{CRPS} = \Delta D_{\mathrm{CDF},\mu}^2$ vs. baseline)**, tail pinball (`q90`, `q95`, `q99`), size-order FSD inversion %, quantile crossing %, and `min_rtt` floor violation %, while scoping exact oracle conditional-law $D_{\mathrm{CDF},\mu}^2(F, F_z)$ and $W_2^2(\nu_g, \nu_z)$ strictly to Table 2's known-law synthetic/semi-synthetic verification.
- **`BLK-3c` Resolved (Clean Notation & Three-Layer Separation)**:
  - [`EXPERIMENT_PLAN.md`](file:///Users/dddkazusa/Deeplearning/论文/论文4/planning/EXPERIMENT_PLAN.md#L18-L34), [`PREREG.json`](file:///Users/dddkazusa/Deeplearning/论文/论文4/planning/PREREG.json#L10), and [`split_lock.json`](file:///Users/dddkazusa/Deeplearning/论文/论文4/configs/split_lock.json#L102) now use Theorem 3's $\mathcal{A}_{\mathrm{adm}}(h; b, \alpha_{\mathrm{stall}}) = \{m \in \mathcal{A}(h): P_\theta(\tau > b \mid h, s_m) \le \alpha_{\mathrm{stall}}\}$ with fallback $\arg\min_{m \in \mathcal{A}(h)} s_m$ when $\mathcal{A}_{\mathrm{adm}} = \varnothing$ (eliminating the `F_ref(h)` collision), and separate single-action `L2` IPS positivity ($p \ge 0.001$ over all 10 formats) from pairwise ladder projection constraints $E_{i,j}$.
- **Comparators, Ablations & Paradox Definition Verified**:
  - All 20 locked baselines (preserving raw-$s$ `MCQRNN-Convex` vs. matched-$\tilde{s}$ `Convex-ReLU-Mono`, `Xatu-TTFB-Style` missing native TTFB disclosure, and `Ladder-Isotonic-Projection` Quantile/CDF explicit $\mu_{\mathrm{lad}}(dh, ds)$, all active distinct-size pairs $E_{i,j}$, feasible $F_{\mathrm{ref}}$, and input-forecast vs. true-law distinction) + 4 ablations + `Bitrate-Safety Paradox = 0%` over strictly byte-ordered pairs $\mathcal{P}_{\mathrm{byte}}(h) = \{(m_1, m_2): s_{m_1} < s_{m_2}\}$ (`N/A` iff empty) match verbatim across [`RESEARCH_PROPOSAL.md`](file:///Users/dddkazusa/Deeplearning/论文/论文4/planning/RESEARCH_PROPOSAL.md), [`EXPERIMENT_PLAN.md`](file:///Users/dddkazusa/Deeplearning/论文/论文4/planning/EXPERIMENT_PLAN.md), [`PREREG.json`](file:///Users/dddkazusa/Deeplearning/论文/论文4/planning/PREREG.json), and [`THEORY_AUDIT.md`](file:///Users/dddkazusa/Deeplearning/论文/论文4/planning/THEORY_AUDIT.md).

### 3. Power, Statistical Rigor & Compute — **PASS**
- 5 random seeds (`42..46`), session-cluster bootstrap (`B=2000`), Holm-Bonferroni correction across paired contrasts, pre-registered `NO-GO`/`PIVOT` gates (`tau < min_rtt` `< 0.05%` target vs `> 1.0%` stop; `10-format batch p95` `< 1.0 ms` target vs `> 2.0 ms` stop; `DIAGNOSTIC PIVOT` vs `Convex-ReLU-Mono`), and Colab A100/G4 + GCS + W&B (`693623649-/paper4-monotcp-ttp`) separation (`ZERO` GB on Mac) are cleanly locked.
- *(Non-Blocking Stage 3 Engineering Config Notes)*: When writing Stage 3 training/eval configs in code, explicitly record in W&B config: (i) primary `(3a)` CMNN vs `(3b)` monotone $s$-spline variant + hyperparameters/training loss, (ii) unconstrained base model feeding `Ladder-Isotonic-Projection`, (iii) L2/L3 deadline $b(h)$, $\alpha_{\mathrm{stall}}$, and L3 counterfactual trace replay rule (plus HT/SNIPS & un-acked sensitivity), and (iv) exact latency evaluation device (`CPU` vs `GPU` batch loop) for the `1.0 / 2.0 ms` gate.

```json
{
  "paper": "paper4",
  "gate": "Gate 2 Design Audit",
  "reviewer": "Antigravity Gemini 4 Hydrogen Extra High",
  "blocking_issues": [],
  "verdict": "PASS"
}
```
