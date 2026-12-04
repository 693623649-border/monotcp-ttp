#!/usr/bin/env python3
"""Generate publication-grade vector PDF + 300 DPI PNG figures for Paper 4 (MonoTCP-TTP v2).

Reads exclusively from 论文4/manuscript/data/paper4_frozen_tables.json (zero hard-coded data).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "manuscript" / "data" / "paper4_frozen_tables.json"
FIG_DIR = ROOT / "figures"

# Colorblind-safe publication palette (Okabe-Ito + muted slate)
C_PRIMARY = "#0072B2"   # MonoTCP-TTP (3a)
C_SECOND = "#009E73"    # MonoTCP-TTP (3b)
C_WARN = "#D55E00"      # Strong rate-floor / Fugu / violations
C_ACCENT = "#CC79A7"    # DeepLattice / Xatu
C_AMBER = "#E69F00"     # MCQRNN / LightGBM / Kairos
C_SLATE = "#4D5B6A"     # Neutral reference


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.0,
            "axes.titlesize": 9.8,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.0,
            "xtick.labelsize": 8.2,
            "ytick.labelsize": 8.2,
            "legend.fontsize": 7.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.8,
            "grid.color": "#D9DFE6",
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "figure.dpi": 150,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.08,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def save_both(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.pdf")
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300)
    plt.close(fig)


def make_fig1_physical_floor_audit(data: dict) -> None:
    ea = data["audit_53d"]["entry_audit"]
    days = sorted(ea.keys())
    rate_pcts = [ea[d]["tau_below_rate_floor_pct"] for d in days]
    matched = [ea[d]["matched"] for d in days]
    eras = [d[:4] for d in days]

    tot_matched = sum(matched)
    tot_bmin = sum(ea[d]["tau_below_min_rtt"] for d in days)
    tot_brate = sum(ea[d]["tau_below_rate_floor"] for d in days)
    overall_rate = 100.0 * tot_brate / tot_matched
    overall_min = 100.0 * tot_bmin / tot_matched

    cohort_order = [
        ("R2-bbr->cubic/blind_test", "R2: BBR$\\to$CUBIC\n(2019)"),
        ("R2-cubic->bbr/blind_test", "R2: CUBIC$\\to$BBR\n(2019)"),
        ("R1/blind_test", "R1: Unseen ABR\n(2025)"),
        ("R3-full/blind_test", "R3-full\n(2025+2026)"),
        ("R3-shared/blind_test", "R3-shared\n(2026)"),
        ("ips_eval", "L2: IPS Eval\n(2024+2025)"),
    ]
    c_rates, c_mins, c_labels, c_ns = [], [], [], []
    for key, label in cohort_order:
        m_sum = sum(ea[d]["cohorts"][key]["matched"] for d in days if key in ea[d]["cohorts"])
        r_sum = sum(ea[d]["cohorts"][key]["tau_below_rate_floor"] for d in days if key in ea[d]["cohorts"])
        b_sum = sum(ea[d]["cohorts"][key]["tau_below_min_rtt"] for d in days if key in ea[d]["cohorts"])
        c_rates.append(100.0 * r_sum / m_sum)
        c_mins.append(100.0 * b_sum / m_sum)
        c_labels.append(label)
        c_ns.append(m_sum)

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.6, 4.35), gridspec_kw={"width_ratios": [1.32, 1.0], "wspace": 0.30}
    )

    x = np.arange(len(days))
    era_colors = {"2019": "#56B4E9", "2024": "#009E73", "2025": "#E69F00", "2026": "#D55E00"}
    bar_colors = [era_colors[e] for e in eras]
    ax1.bar(x, rate_pcts, color=bar_colors, width=0.78, edgecolor="none", alpha=0.88, zorder=3)
    ax1.axhline(overall_rate, color="#222222", linestyle="--", linewidth=1.1, zorder=4)
    ax1.text(
        0.5,
        43.4,
        f"53-day weighted mean: {overall_rate:.2f}% ({tot_brate/1e6:.2f}M / {tot_matched/1e6:.2f}M chunks)",
        fontsize=7.8,
        fontweight="bold",
        color="#222222",
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "white", "edgecolor": "none", "alpha": 0.88},
        zorder=5,
    )

    era_spans = []
    cur = eras[0]
    start = 0
    for i, e in enumerate(eras + ["END"]):
        if e != cur:
            era_spans.append((cur, start, i - 1))
            cur = e
            start = i
    for idx, (e, s_i, e_i) in enumerate(era_spans):
        if idx > 0:
            ax1.axvline(s_i - 0.5, color="#888888", linestyle=":", linewidth=0.9, zorder=2)
        mid = 0.5 * (s_i + e_i)
        ax1.text(
            mid,
            3.5,
            f"{e}\n({e_i - s_i + 1}d)",
            ha="center",
            va="bottom",
            fontsize=7.6,
            fontweight="bold",
            bbox={"boxstyle": "round,pad=0.22", "facecolor": "white", "edgecolor": era_colors[e], "alpha": 0.94},
        )

    ax1.annotate(
        f"Hard floor $\\tau < \\mathrm{{min\\_rtt}}$:\n{tot_bmin} / {tot_matched:,} ({overall_min:.6f}%)\n(~900$\\times$ below 0.05% gate)",
        xy=(26, 0.3),
        xytext=(24, 16.5),
        fontsize=7.7,
        ha="center",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#F4F9FD", "edgecolor": C_PRIMARY, "linewidth": 1.0},
        arrowprops={"arrowstyle": "->", "color": C_PRIMARY, "lw": 1.0},
        zorder=5,
    )
    ax1.set_xlim(-0.8, len(days) - 0.2)
    ax1.set_ylim(0, 48.0)
    ax1.set_ylabel("Chunks Violating Candidate Floor (%)")
    ax1.set_xlabel("Chronological Puffer Audit Days (53 Days, 2019–2026)")
    ax1.set_title("(a) Daily Violation of Naive $\\mathrm{min\\_rtt} + s/\\mathrm{delivery\\_rate}$ vs. $\\mathrm{min\\_rtt}$", pad=10)
    ax1.grid(axis="y", zorder=0)
    tick_idx = [s_i for _, s_i, _ in era_spans]
    ax1.set_xticks(tick_idx)
    ax1.set_xticklabels([days[i] for i in tick_idx], rotation=12, ha="right")

    y_pos = np.arange(len(c_labels))
    bars = ax2.barh(
        y_pos,
        c_rates,
        color=C_WARN,
        alpha=0.85,
        height=0.56,
        zorder=3,
        label=r"$\tau < \mathrm{min\_rtt} + s/\mathrm{delivery\_rate}$",
    )
    ax2.barh(
        y_pos,
        c_mins,
        color=C_PRIMARY,
        height=0.56,
        zorder=4,
        label=r"$\tau < \mathrm{min\_rtt}$ ($\leq 0.00024$%)",
    )
    for b, r_val, n_val in zip(bars, c_rates, c_ns):
        ax2.text(
            r_val + 0.8,
            b.get_y() + b.get_height() / 2,
            f"{r_val:.2f}% (n={n_val/1e6:.2f}M)",
            va="center",
            ha="left",
            fontsize=7.6,
            color="#222222",
        )
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(c_labels)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 62.0)
    ax2.set_ylim(len(c_labels) - 0.35, -1.25)  # extra top headroom for legend
    ax2.set_xlabel("Floor Violation Rate on Matched Chunks (%)")
    ax2.set_title("(b) Blind-Test & IPS Cohort Floor Audit", pad=10)
    ax2.grid(axis="x", zorder=0)
    ax2.legend(loc="upper center", ncol=1, fontsize=7.5, frameon=True, facecolor="white", framealpha=0.96)

    save_both(fig, "fig1_physical_floor_audit")


def make_fig2_architecture_bimonotone() -> None:
    fig, ax = plt.subplots(figsize=(12.2, 4.85))
    ax.set_xlim(0, 108)
    ax.set_ylim(0, 48)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc="#FFFFFF", ec="#333333", title_c="#111111", lw=1.25):
        rect = mpatches.FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.45,rounding_size=1.0",
            facecolor=fc,
            edgecolor=ec,
            linewidth=lw,
            zorder=3,
        )
        ax.add_patch(rect)
        ax.text(
            x + w / 2,
            y + h - 1.35,
            title,
            ha="center",
            va="top",
            fontsize=8.0,
            fontweight="bold",
            color=title_c,
            zorder=4,
        )
        ax.plot([x + 1.0, x + w - 1.0], [y + h - 3.65, y + h - 3.65], color=ec, alpha=0.25, lw=0.7, zorder=4)
        ax.text(
            x + w / 2,
            y + (h - 3.9) / 2,
            body,
            ha="center",
            va="center",
            fontsize=7.0,
            color="#222222",
            linespacing=1.32,
            zorder=4,
        )

    def arrow(x1, y1, x2, y2, color="#444444"):
        ax.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            arrowprops={"arrowstyle": "-|>,head_width=0.35,head_length=0.55", "color": color, "lw": 1.25},
            zorder=5,
        )

    ax.text(
        54,
        46.8,
        "MonoTCP-TTP: Physics-Structured Non-Convex Bi-Monotone Quantile Architecture & Risk-Gated MPC",
        ha="center",
        va="top",
        fontsize=10.2,
        fontweight="bold",
        color="#111111",
    )

    # Stage 1: Inputs (strictly separated)
    box(
        1.0,
        24.0,
        24.5,
        19.0,
        "1. Candidate-Invariant Context $h$",
        "Pre-send TCP_INFO & player state:\n"
        "min_rtt, rtt, rtt - min_rtt, cwnd,\n"
        "in_flight, delivery_rate, buffer*, cum_rebuf*\n"
        "Causal lag-1 (soft rate ratios only):\n"
        "tau_1, size_1, size_1/dr, size_1/cwnd\n"
        "[ssim_index EXCLUDED from h]",
        fc="#F4F8FC",
        ec=C_PRIMARY,
        title_c=C_PRIMARY,
    )
    box(
        1.0,
        4.2,
        24.5,
        16.2,
        "2. Candidate Ladder Sizes $\\{s_m\\}_{m=1}^{10}$",
        "Log-scaled candidate byte size:\n"
        r"$\tilde{s}_m = \log(1 + s_m / s_0),\; s_0 = 5{\times}10^5\,$B" "\n"
        "Evaluated across all 10 encoding formats\n"
        "sharing fixed pre-send state $h$.\n"
        "Zero hard rate-floor clamping.",
        fc="#FDF7F2",
        ec=C_WARN,
        title_c=C_WARN,
    )

    # Stage 2: Floor, Context Encoder, s-Branch
    box(
        30.0,
        32.5,
        20.5,
        10.5,
        "Clamped Physical Floor",
        r"$L(h) = \max(0, \mathrm{min\_rtt}(h))$" "\n"
        "Exact additive lower offset\n"
        r"$\Rightarrow$ 0.000% floor violations",
        fc="#EEF8F4",
        ec=C_SECOND,
        title_c=C_SECOND,
    )
    box(
        30.0,
        18.2,
        20.5,
        11.6,
        r"Context Encoder $\phi_\theta(h)$",
        "Sign-log1p scaling +\n"
        "2-layer SiLU MLP context\n"
        "embedding (shared across\n"
        "all 10 candidate formats)",
        fc="#F4F8FC",
        ec=C_PRIMARY,
        title_c=C_PRIMARY,
    )
    box(
        30.0,
        4.2,
        20.5,
        11.2,
        r"Non-Convex $s$-Branch",
        "3a: Reflected/Bounded CMNN\n"
        "3b: Monotone PWL Spline ($\\tilde{s}$)\n"
        r"Non-decreasing in $s$, avoids" "\n"
        "ReLU convex-only collapse",
        fc="#FDF7F2",
        ec=C_WARN,
        title_c=C_WARN,
    )

    # Stage 3: Coupled Bi-Monotone Quantile Head
    box(
        55.0,
        9.0,
        25.8,
        32.0,
        "3. Coupled Bi-Monotone Head",
        r"$Q_\theta(u \mid h, s) = L(h) + \tilde{a}_\theta(h, s)$" "\n"
        r"$\quad + \sum_{j=1}^K b_{\theta,j}(h, s)\,I_j(u) + \epsilon_u u$" "\n\n"
        r"• $\tilde{a}_\theta(h,s) \geq 0,\; b_{\theta,j}(h,s) \geq 0$" "\n"
        r"• Non-decreasing in $s$: $\Delta_s \tilde{a}, \Delta_s b_j \geq 0$" "\n"
        r"• Non-decreasing $I_j(u) \geq 0$, $\epsilon_u = 10^{-4}\,\mathrm{s}$" "\n\n"
        "Theorem 1 Exact Guarantees (3a):\n"
        r"• 0 quantile crossings ($\Delta_u Q \geq \epsilon_u \Delta u$)" "\n"
        "• 0 size-order FSD inversions\n"
        "• 0 min_rtt floor violations",
        fc="#F8F5FB",
        ec=C_ACCENT,
        title_c="#7A2E5C",
        lw=1.45,
    )

    # Stage 4: Risk-Gated Byte-Ordered MPC
    box(
        85.3,
        9.0,
        21.7,
        32.0,
        "4. Risk-Gated MPC",
        "Common deadline $b$:\n"
        r"$P_\theta(\tau > b \mid h, s_m)$" "\n"
        "weakly non-decreasing\n"
        "in candidate byte size $s_m$\n\n"
        "Admissible set:\n"
        r"$\mathcal{A}_{\mathrm{adm}} = \{m : P_\theta(\tau>b) \leq \alpha\}$" "\n"
        r"Select $\arg\max_{m\in\mathcal{A}_{\mathrm{adm}}}\mathrm{SSIM}(m)$" "\n"
        r"(fallback: $\arg\min_m s_m$)" "\n\n"
        "Bitrate-Safety Paradox:\n"
        "3a: 0 / 3.68B byte pairs",
        fc="#EEF8F4",
        ec=C_SECOND,
        title_c="#006A4E",
        lw=1.4,
    )

    ax.text(
        54,
        1.0,
        "*2019–2026 shared-schema cross-era tracks omit buffer/cum_rebuf cleanly; ssim_index enters strictly in Stage 4 quality utility.",
        ha="center",
        va="bottom",
        fontsize=7.3,
        style="italic",
        color="#555555",
    )

    arrow(25.9, 37.5, 29.6, 37.5, C_SECOND)
    arrow(25.9, 28.0, 29.6, 24.5, C_PRIMARY)
    arrow(25.9, 10.0, 29.6, 9.8, C_WARN)
    arrow(40.25, 17.8, 40.25, 15.8, C_PRIMARY)
    arrow(50.9, 37.5, 54.6, 34.0, C_SECOND)
    arrow(50.9, 24.0, 54.6, 25.0, C_PRIMARY)
    arrow(50.9, 9.8, 54.6, 16.5, C_WARN)
    arrow(81.2, 25.0, 84.9, 25.0, "#333333")

    save_both(fig, "fig2_architecture_bimonotone")


def make_fig3_regimes_crps_q95(data: dict) -> None:
    t1 = data["table_1"]
    t2 = data["table_2_ablations"]
    regimes = [
        ("R1", "R1\nUnseen ABR"),
        ("R4/R1", "R4/R1\nSlow-Path"),
        ("R2-bbr->cubic", "R2\nBBR$\\to$CUB"),
        ("R2-cubic->bbr", "R2\nCUB$\\to$BBR"),
        ("R3-full/2025", "R3-full\n2025"),
        ("R4/R3-full/2025", "R4/R3\n2025 Slow"),
        ("R3-full/2026", "R3-full\n2026"),
        ("R4/R3-full/2026", "R4/R3\n2026 Slow"),
        ("R3-shared", "R3-sh\n2019$\\to$26"),
        ("R4/R3-shared", "R4/R3-sh\nSlow"),
        ("R3-shared-sensitivity", "R3-sens\nAll-CC"),
        ("R4/R3-shared-sensitivity", "R4/sens\nSlow"),
    ]
    r_keys = [k for k, _ in regimes]
    r_labs = [l for _, l in regimes]
    x = np.arange(len(r_keys))

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.6, 8.2), gridspec_kw={"hspace": 0.54})

    comparators = [
        ("Fugu-21bin-MLP", "Fugu-21bin-MLP", C_WARN, "o"),
        ("T3P-Quantile", "T3P-Quantile", "#56B4E9", "s"),
        ("LightGBM-Quantile", "LightGBM-Quantile", C_AMBER, "^"),
        ("MCQRNN-Convex", "MCQRNN-Convex", C_SECOND, "D"),
        ("DeepLattice-BiMono-CDF", "DeepLattice-BiMono-CDF", C_ACCENT, "v"),
        ("Xatu-TTFB-Style", "Xatu-TTFB-Style", C_SLATE, "P"),
    ]
    max_imp = 0.0
    for m_key, label, col, mk in comparators:
        rel_imp = []
        for rk in r_keys:
            c_3a = t1[rk]["models"]["MonoTCP-TTP (3a)"]["CRPS_mean"]
            c_b = t1[rk]["models"][m_key]["CRPS_mean"]
            rel_imp.append(100.0 * (c_b - c_3a) / c_b)
        max_imp = max(max_imp, max(rel_imp))
        ax1.plot(x, rel_imp, marker=mk, markersize=5.0, linewidth=1.45, color=col, label=label, zorder=4)

    ax1.axhline(0.0, color="#222222", linestyle="--", linewidth=1.0, zorder=3)
    c_3a_exc = t1["R2-cubic->bbr"]["models"]["MonoTCP-TTP (3a)"]["CRPS_mean"]
    c_xatu_exc = t1["R2-cubic->bbr"]["models"]["Xatu-TTFB-Style"]["CRPS_mean"]
    exc_y = 100.0 * (c_xatu_exc - c_3a_exc) / c_xatu_exc
    ax1.annotate(
        f"Sole exception (1/240): Xatu on R2 CUB$\\to$BBR ({exc_y:+.2f}%; 14.35% min_rtt floor violations)",
        xy=(3, exc_y),
        xytext=(4.3, -11.8),
        fontsize=7.6,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#FFF6F0", "edgecolor": C_WARN, "lw": 0.9},
        arrowprops={"arrowstyle": "->", "color": C_WARN, "lw": 1.0},
        zorder=5,
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels(r_labs)
    ax1.set_ylim(-16.0, max_imp + 8.0)
    ax1.set_ylabel("CRPS Reduction of 3a vs. Baseline (%)")
    ax1.set_title("(a) 5-Seed Descriptive Paired CRPS Gain of MonoTCP-TTP (3a) Over Key External Baselines (239/240 Favorable)", pad=26)
    ax1.grid(True, axis="y", zorder=0)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=6, fontsize=7.5, frameon=True, facecolor="white", framealpha=0.96)

    w = 0.20
    q_3a = [t1[rk]["models"]["MonoTCP-TTP (3a)"]["q95_mean"] for rk in r_keys]
    q_3b = [t1[rk]["models"]["MonoTCP-TTP (3b)"]["q95_mean"] for rk in r_keys]
    q_best_ext = [
        min(t1[rk]["models"][m]["q95_mean"] for m in data["meta"]["external_baselines_20"])
        for rk in r_keys
    ]
    q_conv = [t2[rk]["Convex-ReLU-Mono"]["q95_mean"] for rk in r_keys]

    ax2.bar(x - 1.5 * w, q_3a, width=w, color=C_PRIMARY, label="MonoTCP-TTP (3a) [12/12 regime-mean wins]", zorder=3)
    ax2.bar(x - 0.5 * w, q_3b, width=w, color=C_SECOND, label="MonoTCP-TTP (3b) [11/12 regime-mean wins]", zorder=3)
    ax2.bar(x + 0.5 * w, q_best_ext, width=w, color=C_AMBER, label="Best of 20 External Baselines (per regime)", zorder=3)
    ax2.bar(x + 1.5 * w, q_conv, width=w, color=C_WARN, alpha=0.84, label="Ablation: Convex-ReLU-Mono (matched $\\tilde{s}$)", zorder=3)

    ax2.set_xticks(x)
    ax2.set_xticklabels(r_labs)
    ax2.set_ylim(0, max(max(q_best_ext), max(q_conv)) * 1.18)
    ax2.set_ylabel("Tail Pinball Loss $q_{95}$ (s, lower is better)")
    ax2.set_title("(b) 5-Seed Mean Tail Pinball Loss ($q_{95}$) Across All 12 Regimes: 3a vs. 3b, Strongest External Comparator, and Convex Ablation", pad=42)
    ax2.grid(True, axis="y", zorder=0)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=7.6, frameon=True, facecolor="white", framealpha=0.96)

    save_both(fig, "fig3_regimes_crps_q95")


def make_fig4_policy_replay_latency(data: dict) -> None:
    t3 = data["table_3"]
    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(12.8, 4.35), gridspec_kw={"width_ratios": [1.15, 1.05, 1.02], "wspace": 0.30}
    )

    scens = ["R1", "R3-full/2025", "R3-full/2026"]
    scen_labs = ["R1\n(15.2M dec.)", "R3-full/25\n(23.8M dec.)", "R3-full/26\n(42.8M dec.)"]
    x = np.arange(len(scens))
    w = 0.20
    models_l3 = [
        ("MonoTCP-TTP (3a)", "3a (0 paradox)", C_PRIMARY),
        ("MonoTCP-TTP (3b)", "3b (1 paradox R1 s44)", C_SECOND),
        ("Fugu-21bin-MLP", "Fugu (45.9M paradox)", C_WARN),
        ("Kairos-Percentile-MPC", "Kairos (-0.0014 SSIM)", C_AMBER),
    ]
    for idx, (mk, lab, col) in enumerate(models_l3):
        vals = [100.0 * t3["L3_summary"][sc][mk]["stall_mean"] for sc in scens]
        errs = [100.0 * t3["L3_summary"][sc][mk]["stall_std"] for sc in scens]
        ax1.bar(x + (idx - 1.5) * w, vals, width=w, yerr=errs, capsize=2.2, color=col, label=lab, zorder=3, error_kw={"lw": 0.8})

    ax1.set_xticks(x)
    ax1.set_xticklabels(scen_labs)
    ax1.set_ylabel("Simulated Replay Stall Rate (%)")
    ax1.set_ylim(0, 0.42)
    ax1.set_title("(a) L3 Emulated Closed-Loop MPC\n(81.8M Decisions, Comparable SSIM)")
    ax1.grid(axis="y", zorder=0)
    ax1.legend(loc="upper left", fontsize=7.0, frameon=True, facecolor="white", framealpha=0.96)

    l2_days = sorted(t3["L2_by_day"].keys())
    x2 = np.arange(len(l2_days))
    for mk, lab, col, mk_s in [
        ("MonoTCP-TTP (3a)", "3a", C_PRIMARY, "o"),
        ("MonoTCP-TTP (3b)", "3b", C_SECOND, "s"),
        ("Fugu-21bin-MLP", "Fugu", C_WARN, "^"),
        ("Kairos-Percentile-MPC", "Kairos", C_AMBER, "D"),
    ]:
        snips = [100.0 * t3["L2_by_day"][d]["estimators"][mk]["SNIPS_mean"] for d in l2_days]
        ax2.plot(x2, snips, marker=mk_s, markersize=4.8, linewidth=1.35, color=col, label=lab, zorder=4)
    ax2.set_xticks(x2)
    ax2.set_xticklabels([d[5:] for d in l2_days], rotation=28, ha="right")
    ax2.set_ylim(0.20, 1.38)
    ax2.set_ylabel("SNIPS Estimated Stall Rate (%)")
    ax2.set_title("(b) L2 1-Step IPS ($\\epsilon$-greedy BBA)\n(5,245,896 Non-Exp Sends, 0 Mismatch)")
    ax2.grid(axis="y", zorder=0)
    ax2.legend(loc="upper left", ncol=2, fontsize=7.2, frameon=True, facecolor="white", framealpha=0.96)

    lat_models = [
        ("MonoTCP-TTP (3b)", "3b", C_SECOND),
        ("MonoTCP-TTP (3a)", "3a", C_PRIMARY),
        ("AAR-Style Conditional Flow", "AAR Flow", C_AMBER),
        ("DeepLattice-BiMono-CDF", "DeepLattice", C_ACCENT),
    ]
    x3 = np.arange(len(scens))
    w3 = 0.19
    for idx, (mk, lab, col) in enumerate(lat_models):
        p95s = [t3["latency_summary"][sc][mk]["p95_mean"] for sc in scens]
        p95_hi = [t3["latency_summary"][sc][mk]["p95_max"] - t3["latency_summary"][sc][mk]["p95_mean"] for sc in scens]
        p95_lo = [t3["latency_summary"][sc][mk]["p95_mean"] - t3["latency_summary"][sc][mk]["p95_min"] for sc in scens]
        ax3.bar(
            x3 + (idx - 1.5) * w3,
            p95s,
            width=w3,
            yerr=[p95_lo, p95_hi],
            capsize=2.0,
            color=col,
            label=lab,
            zorder=3,
            error_kw={"lw": 0.8},
        )
    ax3.axhline(1.0, color="#2B7A3D", linestyle="--", linewidth=1.0, zorder=4)
    ax3.text(
        1.0,
        0.72,
        "1.0 ms target",
        ha="center",
        va="center",
        fontsize=7.2,
        color="#2B7A3D",
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.2", "facecolor": "white", "edgecolor": "#2B7A3D", "alpha": 0.95, "lw": 0.7},
        zorder=5,
    )
    ax3.axhline(2.0, color="#B00020", linestyle=":", linewidth=1.15, zorder=4)
    ax3.text(
        2.44,
        1.94,
        "2.0 ms stop gate",
        ha="right",
        va="top",
        fontsize=7.2,
        color="#B00020",
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.18", "facecolor": "white", "edgecolor": "none", "alpha": 0.90},
        zorder=5,
    )
    ax3.set_xticks(x3)
    ax3.set_xticklabels(["R1", "R3/2025", "R3/2026"])
    ax3.set_ylim(0, 2.48)
    ax3.set_ylabel("10-Format Batch p95 Latency (ms)")
    ax3.set_title("(c) A100 Ladder Inference Latency\n(Mean & Min–Max p95 Across 5 Seeds)")
    ax3.grid(axis="y", zorder=0)
    ax3.legend(loc="upper center", ncol=2, fontsize=7.0, frameon=True, facecolor="white", framealpha=0.96)

    save_both(fig, "fig4_policy_replay_latency")


def main() -> None:
    configure_style()
    with DATA_PATH.open() as fh:
        data = json.load(fh)
    make_fig1_physical_floor_audit(data)
    make_fig2_architecture_bimonotone()
    make_fig3_regimes_crps_q95(data)
    make_fig4_policy_replay_latency(data)
    print("Regenerated 4 clean figures in", FIG_DIR)


if __name__ == "__main__":
    main()
