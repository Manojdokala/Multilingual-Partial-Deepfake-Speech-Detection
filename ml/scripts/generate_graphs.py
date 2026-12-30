"""Generate summary charts in results/graphs/ from completed Phase 8 and Phase 10C JSON reports.

Uses only verified values stored in results/metrics/ — no scores are altered or fabricated.
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent.parent
METRICS = ROOT / "results" / "metrics"
OUT = ROOT / "results" / "graphs"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.edgecolor": "#cbd5e1",
    "axes.linewidth": 0.9,
    "grid.color": "#e2e8f0",
    "grid.linestyle": "--",
    "grid.linewidth": 0.7,
    "figure.facecolor": "white",
    "axes.facecolor": "#fcfdff",
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
})

COLORS = {
    "logmel_baseline": "#94a3b8",
    "complete_refined": "#2563eb",
    "xlsr_only_control": "#0d9488",
}
LABELS = {
    "logmel_baseline": "Log-Mel TCN Baseline",
    "complete_refined": "Complete Refined Hybrid",
    "xlsr_only_control": "XLS-R-Only Control",
}


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def plot_phase10c_comparison(p10c: dict) -> None:
    models = ["logmel_baseline", "complete_refined", "xlsr_only_control"]
    higher_metrics = [
        ("utterance_auc", "Utterance\nAUC"),
        ("utterance_balanced_accuracy_locked", "Balanced Acc\n(locked thr)"),
        ("partial_frame_f1_locked", "Partial Frame F1\n(locked thr)"),
        ("partial_frame_ap", "Partial\nFrame AP"),
        ("partial_clip_macro_iou_locked", "Clip Macro IoU\n(locked thr)"),
    ]

    fig, axes = plt.subplots(
        2, 2, figsize=(13.5, 8.2),
        gridspec_kw={"width_ratios": [4.2, 1.15], "hspace": 0.42, "wspace": 0.22},
    )
    ds_info = [
        ("hq_internal", "HQ-MPSD Internal Test (n = 9,620 clips)"),
        ("partialspoof_external", "PartialSpoof External Test (n = 71,237 clips)"),
    ]

    for row, (ds_key, ds_title) in enumerate(ds_info):
        stats = p10c["datasets"][ds_key]["test_mean_sample_std"]
        ax = axes[row, 0]
        x = np.arange(len(higher_metrics))
        w = 0.255
        for i, m in enumerate(models):
            means = [stats[m][k]["mean"] * 100 for k, _ in higher_metrics]
            stds = [stats[m][k]["sample_std"] * 100 for k, _ in higher_metrics]
            bars = ax.bar(
                x + (i - 1) * w, means, w, yerr=stds, capsize=3,
                color=COLORS[m], label=LABELS[m], edgecolor="white", linewidth=0.6,
                error_kw={"elinewidth": 1.0, "ecolor": "#334155"},
                zorder=3,
            )
            for b, val, sd in zip(bars, means, stds):
                ax.text(
                    b.get_x() + b.get_width() / 2, val + sd + 1.4, f"{val:.1f}",
                    ha="center", va="bottom", fontsize=7.0, color="#1e293b", rotation=0,
                )
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in higher_metrics])
        ax.set_ylim(0, 113)
        ax.set_ylabel("Score (%)")
        ax.set_title(f"{ds_title} — Higher is better")
        ax.grid(axis="y", zorder=0)
        if row == 0:
            ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.15), ncol=3, frameon=False)

        ax_eer = axes[row, 1]
        ex = np.arange(len(models))
        emeans = [stats[m]["utterance_eer"]["mean"] * 100 for m in models]
        estds = [stats[m]["utterance_eer"]["sample_std"] * 100 for m in models]
        ebars = ax_eer.bar(
            ex, emeans, 0.58, yerr=estds, capsize=3,
            color=[COLORS[m] for m in models], edgecolor="white", linewidth=0.6,
            error_kw={"elinewidth": 1.0, "ecolor": "#334155"},
            zorder=3,
        )
        for b, val, sd in zip(ebars, emeans, estds):
            ax_eer.text(
                b.get_x() + b.get_width() / 2, val + sd + (max(emeans) * 0.03 + 0.6),
                f"{val:.2f}%", ha="center", va="bottom", fontsize=7.8, color="#1e293b",
            )
        ax_eer.set_xticks(ex)
        ax_eer.set_xticklabels(["Log-Mel", "Hybrid", "XLS-R"], rotation=15)
        ax_eer.set_ylim(0, max(emeans) + max(estds) + 14)
        ax_eer.set_ylabel("EER (%)")
        ax_eer.set_title("Utterance EER\n(lower is better)")
        ax_eer.grid(axis="y", zorder=0)

    fig.suptitle(
        "Phase 10C Follow-Up Test Comparison (3-Seed Mean ± Sample SD; Seeds 42, 43, 44)",
        fontsize=13.5, fontweight="bold", y=1.02,
    )
    fig.savefig(OUT / "01_phase10c_model_comparison.png")
    plt.close(fig)


def plot_phase8_ablation(p8: dict) -> None:
    order = p8["model_order"]
    pretty = {
        "baseline": "Log-Mel\nBaseline",
        "complete_refined": "Complete\nRefined",
        "no_localization_loss": "No Loc.\nLoss",
        "no_grl": "No GRL",
        "fixed_fusion": "Fixed\nFusion",
        "uniform_temporal": "Uniform\nTemporal",
        "no_acoustic_descriptors": "No Acoustic\nDesc.",
    }
    colors = ["#94a3b8" if m == "baseline" else ("#2563eb" if m == "complete_refined" else "#64748b") for m in order]

    fig, axes = plt.subplots(2, 3, figsize=(15.0, 8.2), gridspec_kw={"hspace": 0.56, "wspace": 0.28})
    ds_info = [
        ("hq_internal", "HQ-MPSD Internal (n = 9,620)"),
        ("partialspoof_external", "PartialSpoof External (n = 71,237)"),
    ]
    metric_specs = [
        ("Utterance EER % (↓)", lambda md: md["utterance"]["ranking"]["eer"] * 100),
        ("Partial Frame AP % (↑)", lambda md: md["frame_partial_only"]["ranking"]["average_precision"] * 100),
        ("Partial Frame F1 % (locked, ↑)", lambda md: md["frame_partial_only"]["at_locked_hq_threshold"]["f1"] * 100),
    ]

    for r, (ds_key, ds_title) in enumerate(ds_info):
        models = p8["datasets"][ds_key]["models"]
        for c, (m_title, fn) in enumerate(metric_specs):
            ax = axes[r, c]
            vals = [fn(models[m]) for m in order]
            x = np.arange(len(order))
            bars = ax.bar(x, vals, 0.65, color=colors, edgecolor="white", zorder=3)
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + (max(vals) * 0.025 + 0.5),
                        f"{v:.1f}", ha="center", va="bottom", fontsize=7.5, color="#1e293b")
            ax.set_xticks(x)
            ax.set_xticklabels([pretty[m] for m in order], fontsize=7.6, rotation=24, ha="right")
            ax.set_ylim(0, max(vals) * 1.22 + 3)
            ax.set_title(f"{ds_title}\n{m_title}", fontsize=10)
            ax.grid(axis="y", zorder=0)

    fig.suptitle(
        "Phase 8 Independent Test — Baseline, Complete Hybrid & 5 Ablations (Seed 42)",
        fontsize=13, fontweight="bold", y=1.01,
    )
    fig.savefig(OUT / "02_phase8_ablation_study.png")
    plt.close(fig)


def plot_paired_differences(p10c: dict) -> None:
    metrics = [
        ("utterance_auc", "Utterance AUC"),
        ("utterance_balanced_accuracy_locked", "Balanced Acc (locked)"),
        ("partial_frame_f1_locked", "Partial Frame F1 (locked)"),
        ("partial_frame_ap", "Partial Frame AP"),
        ("partial_clip_macro_iou_locked", "Clip Macro IoU (locked)"),
        ("utterance_eer", "Utterance EER (neg = Hybrid better)"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.9), sharey=True, gridspec_kw={"wspace": 0.14})
    for ax, (ds_key, title) in zip(axes, [
        ("hq_internal", "HQ-MPSD Internal (n = 9,620)"),
        ("partialspoof_external", "PartialSpoof External (n = 71,237)"),
    ]):
        paired = p10c["datasets"][ds_key]["paired_complete_minus_xlsr"]
        y = np.arange(len(metrics))
        diffs = [paired[k]["mean_difference"] * 100 for k, _ in metrics]
        sds = [paired[k]["sample_std"] * 100 for k, _ in metrics]
        bar_colors = []
        for (k, _), d in zip(metrics, diffs):
            hybrid_better = (d < 0) if k == "utterance_eer" else (d > 0)
            bar_colors.append("#2563eb" if hybrid_better else "#0d9488")
        ax.barh(y, diffs, xerr=sds, height=0.58, color=bar_colors, capsize=3,
                error_kw={"elinewidth": 1.0, "ecolor": "#334155"}, zorder=3)
        ax.axvline(0, color="#0f172a", linewidth=1.1, zorder=4)
        for yi, d, s in zip(y, diffs, sds):
            offset = 0.25 if d >= 0 else -0.25
            ha = "left" if d >= 0 else "right"
            ax.text(d + offset + (s * 0.9 if d >= 0 else -s * 0.9), yi, f"{d:+.2f}%",
                    va="center", ha=ha, fontsize=8.0, color="#1e293b")
        ax.set_yticks(y)
        ax.set_yticklabels([lbl for _, lbl in metrics])
        ax.invert_yaxis()
        ax.set_xlabel("Percentage-point difference (Hybrid − XLS-R-only)")
        ax.set_xlim(-6.8, 6.2)
        ax.set_title(title)
        ax.grid(axis="x", zorder=0)

    from matplotlib.patches import Patch
    legend_elems = [
        Patch(facecolor="#2563eb", label="Favors Complete Refined Hybrid"),
        Patch(facecolor="#0d9488", label="Favors XLS-R-Only Control"),
    ]
    fig.legend(handles=legend_elems, loc="lower center", bbox_to_anchor=(0.5, 0.95), ncol=2, frameon=False)
    fig.suptitle(
        "Paired Differences Across 3 Seeds: Complete Hybrid vs. XLS-R-Only Control",
        fontsize=13, fontweight="bold", y=1.06,
    )
    fig.savefig(OUT / "03_phase10c_paired_differences.png")
    plt.close(fig)


def plot_hq_per_language(p8: dict, hq10: dict) -> None:
    langs = ["English", "German", "Spanish"]
    # Collect all 3 seeds for each model family
    series = {
        "logmel_baseline": [
            p8["datasets"]["hq_internal"]["models"]["baseline"],
            hq10["models"]["logmel_baseline_seed43"],
            hq10["models"]["logmel_baseline_seed44"],
        ],
        "complete_refined": [
            p8["datasets"]["hq_internal"]["models"]["complete_refined"],
            hq10["models"]["complete_refined_seed43"],
            hq10["models"]["complete_refined_seed44"],
        ],
        "xlsr_only_control": [
            hq10["models"]["xlsr_only_control_seed42"],
            hq10["models"]["xlsr_only_control_seed43"],
            hq10["models"]["xlsr_only_control_seed44"],
        ],
    }

    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.6), gridspec_kw={"wspace": 0.25})
    models = ["logmel_baseline", "complete_refined", "xlsr_only_control"]
    w = 0.25

    # Panel 1: Utterance AUC
    x = np.arange(len(langs))
    for i, m in enumerate(models):
        means = [np.mean([s["per_language"][l]["utterance"]["ranking"]["roc_auc"] * 100 for s in series[m]]) for l in langs]
        sds = [np.std([s["per_language"][l]["utterance"]["ranking"]["roc_auc"] * 100 for s in series[m]], ddof=1) for l in langs]
        axes[0].bar(x + (i - 1) * w, means, w, yerr=sds, capsize=3, color=COLORS[m], label=LABELS[m], zorder=3)
    axes[0].set_xticks(x); axes[0].set_xticklabels(langs)
    axes[0].set_ylim(85, 101.5); axes[0].set_ylabel("ROC-AUC (%)")
    axes[0].set_title("Utterance ROC-AUC by Language")
    axes[0].grid(axis="y", zorder=0)

    # Panel 2: Utterance EER
    for i, m in enumerate(models):
        means = [np.mean([s["per_language"][l]["utterance"]["ranking"]["eer"] * 100 for s in series[m]]) for l in langs]
        sds = [np.std([s["per_language"][l]["utterance"]["ranking"]["eer"] * 100 for s in series[m]], ddof=1) for l in langs]
        axes[1].bar(x + (i - 1) * w, means, w, yerr=sds, capsize=3, color=COLORS[m], zorder=3)
    axes[1].set_xticks(x); axes[1].set_xticklabels(langs)
    axes[1].set_ylabel("EER (%) — lower is better")
    axes[1].set_title("Utterance EER by Language")
    axes[1].grid(axis="y", zorder=0)

    # Panel 3: Partial Frame AP (German & Spanish only — English has no partial frame annotations)
    plangs = ["German", "Spanish"]
    px = np.arange(len(plangs))
    for i, m in enumerate(models):
        means = [np.mean([s["per_language"][l]["frame_partial_only"]["ranking"]["average_precision"] * 100 for s in series[m]]) for l in plangs]
        sds = [np.std([s["per_language"][l]["frame_partial_only"]["ranking"]["average_precision"] * 100 for s in series[m]], ddof=1) for l in plangs]
        bars = axes[2].bar(px + (i - 1) * w, means, w, yerr=sds, capsize=3, color=COLORS[m], zorder=3)
        for b, v in zip(bars, means):
            axes[2].text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5)
    axes[2].set_xticks(px); axes[2].set_xticklabels(plangs)
    axes[2].set_ylim(0, 102); axes[2].set_ylabel("Partial Frame AP (%)")
    axes[2].set_title("Partial Frame AP (DE & ES only*)")
    axes[2].grid(axis="y", zorder=0)

    axes[0].legend(loc="lower center", bbox_to_anchor=(1.65, 1.13), ncol=3, frameon=False)
    fig.text(0.5, -0.04, "*English HQ-MPSD subset has no frame-level partial-spoof annotations.", ha="center", fontsize=8.5, color="#475569")
    fig.suptitle("HQ-MPSD Internal Test — Per-Language Performance (3-Seed Mean ± SD)", fontsize=13, fontweight="bold", y=1.08)
    fig.savefig(OUT / "04_hq_per_language_breakdown.png")
    plt.close(fig)


def plot_confusion_matrices(p8: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.5), gridspec_kw={"wspace": 0.46})
    for ax, (ds_key, title) in zip(axes, [
        ("hq_internal", "HQ-MPSD Internal (n = 9,620)"),
        ("partialspoof_external", "PartialSpoof External (n = 71,237)"),
    ]):
        c = p8["datasets"][ds_key]["models"]["complete_refined"]["utterance"]["at_locked_hq_threshold"]
        cm = np.array([[c["tn"], c["fp"]], [c["fn"], c["tp"]]], dtype=float)
        cm_pct = cm / cm.sum(axis=1, keepdims=True) * 100.0
        im = ax.imshow(cm_pct, cmap="Blues", vmin=0, vmax=100)
        for i in range(2):
            for j in range(2):
                txt_col = "white" if cm_pct[i, j] > 55 else "#0f172a"
                ax.text(j, i, f"{cm_pct[i, j]:.2f}%\n({int(cm[i, j]):,})",
                        ha="center", va="center", color=txt_col, fontsize=10.5, fontweight="bold")
        ax.set_xticks([0, 1]); ax.set_xticklabels(["Pred: Bona fide", "Pred: Spoofed"])
        ax.set_yticks([0, 1]); ax.set_yticklabels(["True: Bona fide", "True: Spoofed"])
        thr = p8["datasets"][ds_key]["models"]["complete_refined"]["thresholds_locked_from_hq_validation"]["utterance_eer"]
        ax.set_title(f"{title}\nLocked thr = {thr:.4f} | BalAcc = {c['balanced_accuracy']*100:.2f}%", fontsize=10.2)
    fig.suptitle("Complete Refined Hybrid (Seed 42) — Utterance Confusion Matrices at Locked Threshold", fontsize=12.5, fontweight="bold", y=1.04)
    fig.savefig(OUT / "05_confusion_matrices_seed42.png")
    plt.close(fig)


def main() -> None:
    p8 = load_json(METRICS / "independent_test" / "independent_test_report.json")
    p10c = load_json(METRICS / "phase10" / "phase10c_test_summary.json")
    hq10 = load_json(METRICS / "phase10" / "phase10c_hq_internal_report.json")

    plot_phase10c_comparison(p10c)
    plot_phase8_ablation(p8)
    plot_paired_differences(p10c)
    plot_hq_per_language(p8, hq10)
    plot_confusion_matrices(p8)

    created = sorted(p.name for p in OUT.glob("*.png"))
    print("Generated charts:", created)


if __name__ == "__main__":
    main()
