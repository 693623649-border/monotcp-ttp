# Experiment Plan: `MonoTCP-TTP v2` (Paper 4)

> **Domain**: Communications × AI · **W&B Project**: `693623649-/paper4-monotcp-ttp`  
> **Primary Proposal**: [`RESEARCH_PROPOSAL.md`](file:///Users/dddkazusa/Deeplearning/论文/论文4/planning/RESEARCH_PROPOSAL.md) · **Split Lock**: [`configs/split_lock.json`](file:///Users/dddkazusa/Deeplearning/论文/论文4/configs/split_lock.json) · **Pre-Registration**: [`PREREG.json`](file:///Users/dddkazusa/Deeplearning/论文/论文4/planning/PREREG.json)

---

## 1. Multi-Day `Stanford Puffer` Corpus Audit & Strict Isolation Rules

All raw logs stream directly in Google Cloud / Colab from `gs://puffer-data-release/<YYYY-MM-DD>T11_<YYYY-MM-(D+1)>T11/` (`ZERO` GB data stored on Mac). Every dataset batch passes a Stage 3 entry audit recording exact row counts, matched `(session_id, index, expt_id, channel, video_ts)` ACK fractions, un-acked rates, `video_ts` resets across channel switches, **strict lagged causal availability (`ack_time_ns(prev) <= sent_time_ns(curr)` and `tau_prev > 0` within `(session_id, channel)`, else `lagged_valid = 0` & zero imputation)**, **Option A pre-blind feature scaling (`lagged_size_over_cwnd = lagged_size_1 / max(cwnd, 1e-6)` in bytes/segment, matching across training and L3 closed-loop replay because all 53 public Puffer days lack `snd_mss`, so actual path MSS and byte-level `cwnd` occupancy remain unobserved, with nonlinear `log1p()` non-equivalence to 1460 B scaling explicitly disclosed)**, slow-path (`< 750 KB/s`) sizes, and exact `tau < min_rtt` vs. `tau < min_rtt + size/delivery_rate` violation rates across all years:

| Evaluation Block | Training / Validation Window | Blind Test Window | Policy / Era Scope | Feature Schema |
|---|---|---|---|---|
| **R1 · Unseen ABR Transfer** | `2025-06-01..07` train / `08..09` val (`bbr`; `puffer_ttp_20190202`, `fugu_variant_cl3/4`, `maguro`) | `2025-06-10..16` (`bbr`; `linear_bba`, `bola_causalsim`, `unagi`) | Held-out ABR policies, `bbr`, disjoint `session_id` + full days | Pre-send 2024–2026 $h$ (`lagged_size_1`, `lagged_size_over_cwnd` bytes/seg, excl. `ssim_index`) + $\tilde{s}=\log(1+s/s_0)$ |
| **R2 · Bidirectional Cross-CC** | `2019-03-01..07` train / `08..09` val | `2019-03-10..14` | Paired `BBR -> CUBIC` and `CUBIC -> BBR` (`linear_bba`, `mpc`, `pensieve`, `puffer_ttp_cl`, `robust_mpc`) | Strict shared `2019` $h$ (no `buffer`/`cum_rebuf`, excl. `ssim_index`) + $\tilde{s}=\log(1+s/s_0)$ |
| **R3 · Cross-Year Extrapolation** | `2024-11-01..07` train / `08..09` val (`bbr`, non-IPS); `2019-03-01..07` train / `08..09` val (`bbr` primary, `bbr+cubic` sensitivity for `2019->2026`) | `2025-06-10..14` & `2026-01-01..07` | Temporal hardware/internet path drift across 1–7 years | Full pre-send (`2024->2025/2026`) + shared (`2019->2026`) |
| **R4 · Slow-Path Stratification** | Same causal models as R1/R3 | Slices with `delivery_rate < 750 KB/s` (`< 6 Mbps`) | Tail congestion stratification (not causal intervention) | Matches R1/R3 |
| **L2 · Commit-Exact 1-Step IPS** | `2024-11-10..12` <- `R3 2024-11` non-IPS checkpoint; `2025-06-17..20` <- `R1 2025-06` non-IPS checkpoint | `epsilon_greedy_bba` (`bbr`, `epsilon=0.01`, `ts`-seeded, `2024-11-10..12`, `2025-06-17..20`) | Exact propensity-weighted off-policy stall evaluation across propensity-positive ($p \ge 0.001$) 10-format ladders via `video_size_*.csv` | Pre-send 2024–2026 schema |
| **L3 · Labeled Emulated MPC** | Pre-trained models | Trace-driven closed-loop MPC over real `video_size` + `ssim` ladders | Risk-gated MPC choosing $\arg\max_{m \in \mathcal{A}_{\mathrm{adm}}(h; b, \alpha_{\mathrm{stall}})} \mathrm{Qual}(m)$ where $\mathcal{A}_{\mathrm{adm}}(h; b, \alpha_{\mathrm{stall}}) = \{m \in \mathcal{A}(h): P_\theta(\tau > b \mid h, s_m) \le \alpha_{\mathrm{stall}}\}$, or smallest-byte fallback $\arg\min_{m \in \mathcal{A}(h)} s_m$ when $\mathcal{A}_{\mathrm{adm}} = \varnothing$; separated cleanly from L1/L2 | Matches simulator trace |

*Zero-Overlap Guarantee*: `session_id`s spanning UTC day boundaries (cross-11:00-UTC channel/stream continuity) are deterministically assigned to a single cohort, enforcing zero pairwise `session_id` overlap across **every** pair in `(train, val, blind_test, ips_eval)` (`assert len(s_a & s_b) == 0`), excluding target chunk `ssim_index` from network feature state $h$, routing candidate size $s$ strictly through $\tilde{s}=\log(1+s/s_0)$, and clamping causal RTT floor to `L(h) = max(0, min_rtt(h))`. Un-acked sends are audited cleanly per day/cohort without survival right-censoring claims. `YouTube_Android_QUIC` (`Zenodo 14724247`) is permanently excluded.

---

## 2. Three-Layer Evaluation Separation & Comparator Benchmark Matrix (5 Seeds: `42..46`)

1. **Table 1 — Zero-Simulation Distributional & Physical Accuracy (Regimes R1–R4)**:
   - Compare `MonoTCP-TTP` against all 20 locked baselines (`Fugu-21bin-MLP`, `T3P-Transformer`, `T3P-Quantile`, `AAR-Style Conditional Flow`, `Xatu-TTFB-Style` [with pre-send `min_rtt`, `rtt`, lagged throughput & disclosed missing server TTFB], `Simple-Physical`, `CausalSim-Style`, `Veritas-HMM-Style`, `Kairos-Percentile-MPC`, `Memento + Fugu`, `NQ-Quantile-Only`, `SCQRNN-Sorted`, `DeepQuantile-Unconstrained`, `LightGBM-Quantile`, `MCQRNN-Convex`, `DeepLattice-BiMono-CDF`, `PostHoc-IDR`, `Smooth-IDR`, `Ladder-Isotonic-Projection (Quantile)`, and `Ladder-Isotonic-Projection (CDF)` anchored on `arXiv:2505.09075`).
   - Metrics (strictly identifiable on real single-draw logs): **`CRPS`**, pairwise **excess CRPS ($\Delta\mathrm{CRPS} = \Delta D_{\mathrm{CDF},\mu}^2$ vs. baseline)**, tail pinball (`q90`, `q95`, `q99`), size-order FSD inversion %, quantile crossing %, and `min_rtt` floor violation %. (True conditional-law metrics $D_{\mathrm{CDF},\mu}^2(F, F_z)$ and $W_2^2(\nu_g, \nu_z) = \|g - z\|_{L^2(\mu\times du)}^2$ require access to the unobserved conditional law $F_z$ / $z$ and are reported exclusively in Table 2's known-law evaluation.)
2. **Table 2 — Empirical Theory Verification & Structural Ablations (Theorem 2 & 4 Ablations)**:
   - Verify exact known-law $D_{\mathrm{CDF},\mu}^2(F, F_z)$, conditional $W_2^2(\nu_g, \nu_z)$, and fixed-measure projection contraction vs. cross-policy $\Lambda_{\max}$ transfer on synthetic/semi-synthetic known conditional law vs. real `R1/R2` policy shift (exposing when `P(tau | h, s)` itself shifts across `BBR <-> CUBIC`).
   - Evaluate all 4 structural ablations: `No-MinRTT-Floor`, `Convex-ReLU-Mono`, `No-Size-FSD`, and `Uncoupled-Quantile-Head`.
3. **Table 3 — Commit-Exact 1-Step IPS (`epsilon_greedy_bba`) & Separated Labeled Emulated MPC**:
   - Report 1-step IPS timeout/stall estimates (across propensity-positive $p \ge 0.001$ 10-format decisions, never conflating with pairwise ladder set $E_{i,j}$) separately from trace-driven emulated closed-loop MPC (`stall ratio`, `SSIM`, `Bitrate-Safety Paradox %` evaluated over strictly byte-ordered pairs $\{(m_1,m_2): s_{m_1} < s_{m_2}\}$ with `N/A` if zero evaluable pairs occur, fallback frequency) plus **10-format ladder batch inference latency (`p50 / p95` ms)** vs. `DeepLattice-BiMono-CDF` and `AAR-Style Flow`.

---

## 3. Power, Uncertainty Quantification & Stop Criteria

- **Statistical Power**: Each Puffer day contains $\sim 0.5\text{M}\text{–}4.4\text{M}$ sent chunks across thousands of unique `session_id`s (`2025-06-01` has `1,800+` sessions per arm; `2026-01-01` has `2,500+` sessions/arm; `2019-03-01` has `514,402` matched chunks). Multi-day 5–7 day blind windows yield $> 5\times 10^6$ matched chunks and $> 5{,}000$ independent session clusters, giving $>99\%$ power under session-cluster bootstrap ($B=2{,}000$) to detect $\ge 0.5\%$ relative CRPS and $\ge 2\%$ `q95` tail differences.
- **Stop Conditions & Compute**: Locked verbatim in [`PREREG.json`](file:///Users/dddkazusa/Deeplearning/论文/论文4/planning/PREREG.json). Stage 3 executes on authorized Colab **A100 80GB / G4** with GCS caching and W&B `693623649-/paper4-monotcp-ttp`.
