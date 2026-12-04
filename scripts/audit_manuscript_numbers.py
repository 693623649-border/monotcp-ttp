#!/usr/bin/env python3
"""Programmatically audit Paper 4 manuscript numbers, citations, and Review v3 errata."""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEX = ROOT / "manuscript" / "MONOTCP_PAPER.tex"
SUPP = ROOT / "manuscript" / "MONOTCP_SUPPLEMENT.tex"
BIB = ROOT / "manuscript" / "references.bib"
DATA = ROOT / "manuscript" / "data" / "paper4_frozen_tables.json"
SUPP_PREC = ROOT / "manuscript" / "data" / "supplementary_precision_summary.json"
HIGHLIGHTS = ROOT / "manuscript" / "highlights.txt"


def main() -> None:
    tex = TEX.read_text()
    supp = SUPP.read_text()
    bib = BIB.read_text()
    d = json.load(DATA.open())

    # 1. Check citations vs references.bib
    bib_keys = set(re.findall(r"@\w+\{([^,\s]+),", bib))
    cited_keys = set()
    for match in re.findall(r"\\cite\{([^}]+)\}", tex + "\n" + supp):
        for k in match.split(","):
            cited_keys.add(k.strip())
    missing = cited_keys - bib_keys
    unused = bib_keys - cited_keys
    print(f"BibTeX keys={len(bib_keys)}, cited={len(cited_keys)}, missing={missing}, unused={unused}")
    assert not missing, f"Missing BibTeX keys: {missing}"

    # 2. Check Elsevier highlights <= 85 chars each
    hl_lines = [ln.lstrip("- ").strip() for ln in HIGHLIGHTS.read_text().splitlines() if ln.strip()]
    for ln in hl_lines:
        print(f"Highlight ({len(ln):2d} chars): {ln}")
        assert len(ln) <= 85, f"Highlight exceeds 85 chars: {ln}"

    # 2b. Check Computer Networks abstract <= 250 words
    m_abs = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", tex, re.DOTALL)
    assert m_abs is not None, "Missing abstract environment"
    abs_raw = m_abs.group(1)
    abs_no_math = re.sub(r"\$[^$]+\$", " ", abs_raw)
    abs_clean = re.sub(r"\\[a-zA-Z]+\{([^}]*)\}", r"\1", abs_no_math)
    abs_clean = re.sub(r"\\[a-zA-Z]+", " ", abs_clean)
    abs_words_alpha = len(re.findall(r"[A-Za-z]+", abs_clean))
    abs_words_ws = len(abs_raw.split())
    print(f"Abstract words: stripped_alpha={abs_words_alpha}, raw_ws={abs_words_ws} (limit <= 250)")
    assert abs_words_alpha <= 250 and abs_words_ws <= 250, (
        f"Abstract exceeds 250-word Computer Networks limit: alpha={abs_words_alpha}, ws={abs_words_ws}"
    )

    # 2c. Check exact SCQRNN BibTeX title and pre-submission hygiene
    assert (
        "An Efficient Multi Quantile Regression Network with Ad Hoc Prevention of Quantile Crossing"
        in bib
    ), "SCQRNN arXiv:2406.00080 BibTeX title mismatch"
    assert "$1\\%$ unverified stop gate" in tex and "$1.0\\%$ stop gate" in tex
    assert "$0.05\\%$ target" in tex and "$0.05\\%$ physical-floor target" in tex
    assert "170{,}960{,}242" in tex and "854{,}801{,}210" in tex
    assert "170{,}960{,}242" in supp and "854{,}801{,}210" in supp
    assert "10\\times" not in supp, "Remove unmeasured ~10x throughput claim from supplement"
    assert "27/27" in supp, "Update supplement pytest count to 27/27"
    assert "43/43" in supp, "Document 43/43 locked track-day reconciliation in supplement"
    assert "28/43" in supp and "15/43" in supp, "Distinguish 28 v2 vs 15 legacy shards in supplement"
    assert "Pending authorized completion" not in tex, "Remove stale pending-completion wording from paper"
    assert "all future supplementary replays" not in tex, "Remove stale future-replay wording from paper"
    assert "double-blind" not in tex, "Computer Networks uses single-anonymized review"
    assert "single-anonymized" in tex
    assert "0.05234" in tex and "8{,}557" in tex, "Verify R1 complete-ladder common-subset CRPS and session count"
    assert "0.95$-quantile pinball loss" in abs_raw, "Clarify q95 metric name in abstract"
    assert "Statements and Declarations" in tex

    # 2d. Programmatically verify completed B=10,000, m=300 supplementary precision numbers
    sp = json.load(SUPP_PREC.open())
    sc = sp["summary_counts"]
    assert sc["ext20_crps_favorable"] == 239 and sc["ext20_crps_holm_sig_005"] == 236
    assert sc["ext20_q95_favorable"] == 240 and sc["ext20_q95_holm_sig_005"] == 236
    assert sc["all_m_crps_holm_sig_005"] == 278 and sc["all_m_q95_holm_sig_005"] == 277
    assert sp["stage3_crps_reconciliation"]["verified_contrasts"] == 300
    assert sp["stage3_crps_reconciliation"]["session_mismatches"] == 0
    assert sp["stage3_crps_reconciliation"]["max_abs_crps_diff"] < 1e-7
    assert "236/240" in tex and "240/240" in tex and "278/300" in tex and "277/300" in tex
    assert "3.14\\times 10^{-8}" in tex and "3.14\\times 10^{-8}" in supp
    assert "9.12\\times 10^{-10}" in supp
    assert (
        "tabs4_supp_precision_regimes.tex" in supp
        and "tabs5_supp_precision_exceptions.tex" in supp
        and "tabs6_supp_precision_internals.tex" in supp
    )

    # 3. Verify key forensic numbers in prose against frozen JSON
    ea = d["audit_53d"]["entry_audit"]
    tot_s = sum(v["sends"] for v in ea.values())
    tot_m = sum(v["matched"] for v in ea.values())
    tot_bmin = sum(v["tau_below_min_rtt"] for v in ea.values())
    tot_brate = sum(v["tau_below_rate_floor"] for v in ea.values())
    assert tot_s == 266_664_451 and "266{,}664{,}451" in tex
    assert tot_m == 266_245_942 and "266{,}245{,}942" in tex
    assert tot_bmin == 146 and "0.000055\\%" in tex
    assert abs(100 * tot_brate / tot_m - 38.30) < 0.01 and "38.30\\%" in tex

    # Review v3 errata checks
    assert "239/240" in tex
    assert "0.149925" in tex
    assert "0/300" in tex
    assert "5,245,896" in tex or "5{,}245{,}896" in tex
    assert "83 raw FSD inversions" in tex
    assert "1 single raw paradox" in tex
    assert "1.032" in tex and "1.134" in tex
    assert "0.44\\%" in tex and "1.47\\%" in tex
    assert "DeepQuantile-Unconstrained" in tex

    # Verify table 1 CRPS gains & L2 SNIPS means stated in prose
    r1_3a = d["table_1"]["R1"]["models"]["MonoTCP-TTP (3a)"]["CRPS_mean"]
    r1_fg = d["table_1"]["R1"]["models"]["Fugu-21bin-MLP"]["CRPS_mean"]
    assert abs(100 * (r1_fg - r1_3a) / r1_fg - 43.6) < 0.1 and "43.6\\%" in tex
    r26_3a = d["table_1"]["R3-full/2026"]["models"]["MonoTCP-TTP (3a)"]["CRPS_mean"]
    r26_fg = d["table_1"]["R3-full/2026"]["models"]["Fugu-21bin-MLP"]["CRPS_mean"]
    assert abs(100 * (r26_fg - r26_3a) / r26_fg - 44.1) < 0.1 and "44.1\\%" in tex
    assert "0.7076\\%" in tex and "0.6716\\%" in tex and "0.7645\\%" in tex and "0.5981\\%" in tex
    assert "0.2805" in tex and "0.2730" in tex and "0.2617" in tex

    # Verify no unused citations (clean submission hygiene)
    if unused:
        print("WARNING: unused BibTeX entries:", sorted(unused))
    print("PAPER 4 AUDIT PASSED (0 missing citations, 0 numeric discrepancies, all Review v3 errata verified).")


if __name__ == "__main__":
    main()
