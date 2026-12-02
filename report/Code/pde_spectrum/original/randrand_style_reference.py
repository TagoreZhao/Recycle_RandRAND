#!/usr/bin/env python3
"""Render report figures from saved measurements; never run numerical solves."""
from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/randrand-report-matplotlib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import ConnectionPatch, Rectangle
from matplotlib.ticker import FixedLocator, LogFormatterMathtext, NullLocator
import numpy as np

HERE = Path(__file__).resolve().parent
PLOTTING = HERE.parent
FIGURES = HERE / "figures"
WIDTH = (8.5 * 2.54 - 4) / 2.54
MU, KW = 1e-8, 100 * np.finfo(float).eps / 2
METHODS = ["baseline", "c_randrand", "newton", "nystrom", "lsrand_explicit", "lsrand_basisless"]
NAMES = ["Unpreconditioned", "C-RandRAND", "Newton sketch", "Nyström", "Basic LS-RandRAND", "Basisless LS-RandRAND"]
COLORS = ["#333333", "#009E73", "#9E5A98", "#0072B2", "#D55E00", "#A87900"]
LINES = ["-", "--", "-.", "--", "-", "-."]
MARKERS = ["o", "s", "^"]
ALPHAS = ["0.4", "1", "5"]
NU_CASES = [1, 3, 4, 5, 7, 8]
# Shared blue gradient for the shift sweep; saturated dark shades stay distinct
# from the charcoal original. Preserve the reference setting's Nyström blue.
NU_COLORS = ["#85C4EB", "#5AADE0", "#3294CE", "#0072B2", "#1E66C4", "#4055CB"]
CLIPPING_COLOR = "#D62728"
NU_MARKERS = ["o", "^", "v", "D", "<", "p"]
NU_LABELS = [r"$0.15\nu_{\rm paper}$", r"$0.316\nu_{\rm paper}$", r"$\nu_{\rm paper}$", r"$1.78\nu_{\rm paper}$ (ref.)", r"$10\nu_{\rm paper}$", r"$31.6\nu_{\rm paper}$"]
INPUTS: dict[str, str] = {}
AUDIT: list[dict] = []
CLIPPING: list[dict] = []
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.2,
    "axes.labelsize": 8.2, "axes.titlesize": 8.6, "xtick.labelsize": 8,
    "ytick.labelsize": 8, "legend.fontsize": 8.2, "axes.linewidth": .6, "axes.grid": False,
    "mathtext.fontset": "dejavusans", "pdf.fonttype": 42, "ps.fonttype": 42,
    "savefig.facecolor": "white"})


def read(experiment: str, filename: str) -> list[dict[str, str]]:
    path = PLOTTING / experiment / "output" / filename
    INPUTS[str(path.relative_to(PLOTTING))] = hashlib.sha256(path.read_bytes()).hexdigest()
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def values(rows, field):
    return np.array([float(row[field]) for row in rows])


def axes(fig, col, bottom, height, title, ylabel, spectrum=False, ticks=None):
    ax = fig.add_axes([.081 + col * .329, bottom, .242, height])
    ax.set_yscale("log")
    ax.set_title(title, pad=7, fontweight="normal")
    ax.set_ylabel(ylabel, labelpad=2)
    ax.set_xlabel("Eigenvalue index" if spectrum else "LSQR iterations", labelpad=2)
    ax.tick_params(length=2.5, pad=2)
    ax.yaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_minor_locator(NullLocator())
    if ticks is not None:
        ax.yaxis.set_major_locator(FixedLocator(ticks))
        ax.yaxis.set_major_formatter(LogFormatterMathtext())
    if spectrum:
        ax.set_xlim(1, 300)
        ax.set_xticks([60, 180, 300])
    else:
        ax.set_xlim(0, 5000)
        ax.set_xticks([0, 2500, 5000])
    ax.get_xticklabels()[0].set_horizontalalignment("left")
    ax.get_xticklabels()[-1].set_horizontalalignment("right")
    return ax


def curve(ax, rows, xfield, yfield, color, line="-", marker=None, tag="", source_rows=None, view=None):
    x, raw = values(rows, xfield), values(rows, yfield)
    y = raw.copy()
    positive = y[np.isfinite(y) & (y > 0)]
    floor = min(positive.min() / 10, KW / 10) if positive.size else KW / 10
    y[y == 0] = floor
    y[~np.isfinite(y) | (y < 0)] = np.nan
    ax.plot(x, y, color=color, linestyle=line, linewidth=1.05,
            marker=marker, markevery=max(1, len(x) // 6), markersize=3,
            markerfacecolor="white", markeredgewidth=.7)
    AUDIT.append({"curve": tag, "samples": len(x), "first_x": float(x[0]), "last_x": float(x[-1]),
                  "source_samples": len(source_rows) if source_rows is not None else len(rows),
                  "view": view or ("tail_only" if source_rows is not None else "full"),
                  "last_raw_y": float(raw[-1]), "zero_display_floor": float(floor)})


def guide(ax, value, label, vertical=False, label_side="right"):
    if vertical:
        ax.axvline(value, color="#777777", linestyle=":", linewidth=.7)
    else:
        ax.axhline(value, color="#777777", linestyle=":", linewidth=.7)
        left = label_side == "left"
        ax.text(.02 if left else .98, value * 1.25, label, transform=ax.get_yaxis_transform(),
                ha="left" if left else "right", va="bottom", color="#555555", fontsize=8)


def legend(fig, handles, labels, y, columns=3):
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.51, y),
               ncol=columns, frameon=False, columnspacing=1.5,
               handlelength=2.4, handletextpad=.5, labelspacing=.35,
               borderaxespad=0)


def save(fig, name):
    for ax in fig.axes:
        for line in ax.lines:
            if line.get_transform() != ax.transData:
                continue  # Reference guides use blended axis/data transforms.
            x, y = np.asarray(line.get_xdata()), np.asarray(line.get_ydata())
            valid = np.isfinite(x) & np.isfinite(y)
            if not valid.any():
                continue
            assert np.all((x[valid] >= ax.get_xlim()[0]) & (x[valid] <= ax.get_xlim()[1])), name
            assert np.all((y[valid] >= ax.get_ylim()[0]) & (y[valid] <= ax.get_ylim()[1])), name
    path = FIGURES / f"{name}.pdf"
    fig.savefig(path)
    plt.close(fig)
    import fitz
    with fitz.open(path) as document:
        document[0].get_pixmap(dpi=180).save(FIGURES / f"{name}.png")


def reference_convergence():
    fig = plt.figure(figsize=(WIDTH, 2.55))
    labels = ["1(a) Backward accuracy\non reference $A_1$", "1(b) Normal-residual\nconvergence", "1(c) Spectrum after\npreconditioning"]
    fields = ["karlson_walden_backward_error_estimate", "relative_normal_equation_residual_norm", None]
    axs = [axes(fig, j, .30, .49, labels[j], ["KW estimate", "Relative normal residual", "Normal eigenvalue"][j],
                spectrum=j == 2, ticks=([1e-14, 1e-7, 1] if j == 0 else [1e-16, 1e-8, 1] if j == 1 else [1e-10, 1, 1e10])) for j in range(3)]
    spectra = read("convergence_spectrum", "preconditioned_normal_spectra.csv")
    for method, name, color, line in zip(METHODS, NAMES, COLORS, LINES):
        history = read("convergence_spectrum", f"{method}_history.csv")
        for j in range(2):
            curve(axs[j], history, "iteration", fields[j], color, line, tag=f"1{chr(97+j)}:{method}")
        curve(axs[2], spectra, "index", method, color, line, tag=f"1c:{method}")
    axs[0].set_ylim(7e-16, 2)
    axs[1].set_ylim(1e-17, 2)
    axs[2].set_ylim(5e-12, 2e12)
    guide(axs[0], KW, "$100u$")
    guide(axs[2], MU, r"$\mu$", label_side="left")
    guide(axs[2], 60, "", vertical=True)
    legend(fig, [Line2D([], [], color=c, linestyle=l, linewidth=1.3) for c, l in zip(COLORS, LINES)], NAMES, .020)
    save(fig, "reference_convergence")


def small_spectrum_robustness():
    fig = plt.figure(figsize=(WIDTH, 2.65))
    titles = ["2(a) Backward accuracy\nas large spikes grow", "2(b) Nyström: small-\nspectrum distortion", "2(c) LS-RandRAND: small-\nspectrum protection"]
    lower = [axes(fig, j, .32, .48, titles[j], "KW estimate" if j == 0 else "Normal eigenvalue", spectrum=j > 0,
                  ticks=[1e-14, 1e-7, 1] if j == 0 else [1e-12, 1, 1e12]) for j in range(3)]
    histories = read("small_spec_preconditioning", "convergence_histories.csv")
    spectra = read("small_spec_preconditioning", "normal_spectra.csv")
    for k, marker in enumerate(MARKERS, 1):
        for method, color, line in [("lsrand", COLORS[4], "-"), ("nystrom", COLORS[3], "--")]:
            rows = [r for r in histories if int(r["case_index"]) == k and r["method"] == method]
            visible = [r for r in rows if float(r["iteration"]) <= 1000]
            curve(lower[0], visible, "iteration", "karlson_walden_backward_error_estimate", color, line, marker,
                  f"2a:{method}:case{k}", source_rows=rows, view="iterations_0_1000")
        for j, method, color in [(1, "nystrom", COLORS[3]), (2, "lsrand", COLORS[4])]:
            curve(lower[j], spectra, "index", f"case_{k}_original", COLORS[0], "--", marker, f"2{chr(97+j)}:original:case{k}")
            curve(lower[j], spectra, "index", f"case_{k}_{method}", color, "-", marker, f"2{chr(97+j)}:{method}:case{k}")
    lower[0].set_xlim(0, 1000)
    lower[0].set_xticks([0, 500, 1000])
    lower[0].set_ylim(7e-16, 2)
    guide(lower[0], KW, "$100u$")
    for j, ax in enumerate(lower[1:], 1):
        ax.set_ylim(3e-13, 5e13)
        guide(ax, MU, r"$\mu$", label_side="left")
        guide(ax, 60, "", vertical=True)
        bounds = ax.get_position()
        zoom = fig.add_axes([bounds.x0 + .48 * bounds.width, bounds.y0 + .52 * bounds.height,
                             .47 * bounds.width, .43 * bounds.height])
        zoom.set_yscale("log")
        zoom.set_xlim(.5, 10.5)
        zoom.set_ylim(1e8, 5e13)
        zoom.set_xticks([1, 5, 10])
        zoom.set_yticks([1e8, 1e10, 1e12])
        zoom.tick_params(length=2, pad=1, labelsize=8)
        zoom.yaxis.set_minor_locator(NullLocator())
        zoom.xaxis.set_minor_locator(NullLocator())
        zoom.get_xticklabels()[0].set_horizontalalignment("left")
        zoom.get_xticklabels()[-1].set_horizontalalignment("right")
        head = [r for r in spectra if int(r["index"]) <= 10]
        for k, marker in enumerate(MARKERS, 1):
            curve(zoom, head, "index", f"case_{k}_original", COLORS[0], "--", marker,
                  tag=f"2{chr(97+j)}:leading_original:case{k}", source_rows=spectra,
                  view="leading_spectrum")
            zoom.lines[-1].set(markersize=2.5, linewidth=.9)
        ax.add_patch(Rectangle((1, 1e8), 9, 5e13 - 1e8,
                               fill=False, edgecolor="#888888", linewidth=.6))
        pointer = ConnectionPatch(xyA=(0, .92), coordsA=zoom.transAxes,
                                  xyB=(10, 2e13), coordsB=ax.transData,
                                  arrowstyle="->", mutation_scale=5,
                                  color="#888888", linewidth=.6,
                                  shrinkA=2, shrinkB=2, clip_on=False)
        fig.add_artist(pointer)
    handles = [Line2D([], [], color=COLORS[4], label="Basic LS-RandRAND"),
               Line2D([], [], color=COLORS[3], linestyle="--", label="Nyström"),
               Line2D([], [], color=COLORS[0], linestyle="--", label="Original spectrum")]
    legend(fig, handles, [h.get_label() for h in handles], .085)
    legend(fig, [Line2D([], [], color="#555555", linestyle="none", marker=m, markersize=4, markerfacecolor="white") for m in MARKERS],
           [r"$A_{0.4}$: smaller spikes", r"$A_1$: reference", r"$A_5$: larger spikes"], .025)
    save(fig, "small_spectrum_robustness")


def shift_sensitivity():
    fig = plt.figure(figsize=(WIDTH, 2.70))
    titles = ["3(a) Backward accuracy\nversus shift", "3(b) Preconditioned\nspectrum versus shift", "3(c) Tail values erased\nby shift removal"]
    axs = [axes(fig, j, .34, .46, titles[j], ["KW estimate", "Normal eigenvalue", r"Pre-subtraction $s_i^2$"][j],
                spectrum=j > 0, ticks=[1e-14, 1e-7, 1] if j == 0 else [1e-12, 1, 1e12]) for j in range(3)]
    histories = read("nu_ablation", "convergence_histories.csv")
    spectra = read("nu_ablation", "preconditioned_spectra.csv")
    approximation = read("nu_ablation", "approximation_eigenvalues.csv")
    for k, color, marker in zip(NU_CASES, NU_COLORS, NU_MARKERS):
        h = [r for r in histories if int(r["case_index"]) == k]
        s = [r for r in spectra if int(r["case_index"]) == k]
        a = [r for r in approximation if int(r["case_index"]) == k]
        visible = [r for r in h if float(r["iteration"]) <= 1000]
        curve(axs[0], visible, "iteration", "karlson_walden_backward_error_estimate", color, marker=marker,
              tag=f"3a:case{k}", source_rows=h, view="iterations_0_1000")
        curve(axs[1], s, "index", "preconditioned_normal_eigenvalue", color, marker=marker, tag=f"3b:case{k}")
        tail = [r for r in a if int(r["index"]) >= 33]
        curve(axs[2], tail, "index", "factor_squared_singular_value", color, tag=f"3c:case{k}", source_rows=a)
        positive_markers = [r for r in tail if int(r["index"]) % 4 == 1 and not int(r["clipped"])]
        axs[2].plot(values(positive_markers, "index"), values(positive_markers, "factor_squared_singular_value"),
                    linestyle="none", marker=marker, color=color, markersize=3, markerfacecolor="white")
        clipped = [r for r in a if int(r["clipped"])]
        assert all(float(r["factor_squared_singular_value"]) <= float(r["nu"]) and float(r["recovered_eigenvalue"]) == 0 for r in clipped)
        assert len(clipped) == sum(float(r["factor_squared_singular_value"]) <= float(r["nu"]) for r in a)
        axs[2].plot(values(clipped, "index"), values(clipped, "factor_squared_singular_value"), linestyle="none",
                    marker=marker, color=CLIPPING_COLOR, markerfacecolor="none", markersize=3.5, markeredgewidth=.8)
        CLIPPING.append({"case_index": k, "nu": float(a[0]["nu"]),
                         "indices": values(clipped, "index").astype(int).tolist(),
                         "pre_subtraction_values": values(clipped, "factor_squared_singular_value").tolist(),
                         "marker": marker, "marker_fill": "none", "color": CLIPPING_COLOR})
    basic_history = read("convergence_spectrum", "lsrand_explicit_history.csv")
    basic_visible = [r for r in basic_history if float(r["iteration"]) <= 1000]
    curve(axs[0], basic_visible, "iteration", "karlson_walden_backward_error_estimate", COLORS[4], LINES[4],
          tag="3a:lsrand_explicit", source_rows=basic_history, view="iterations_0_1000")
    first_s = [r for r in spectra if int(r["case_index"]) == 1]
    first_a = [r for r in approximation if int(r["case_index"]) == 1]
    curve(axs[1], first_s, "index", "original_normal_eigenvalue", COLORS[0], "--", tag="3b:original")
    original_tail = [r for r in first_a if int(r["index"]) >= 33]
    curve(axs[2], original_tail, "index", "original_eigenvalue", COLORS[0], "--", tag="3c:original", source_rows=first_a)
    axs[0].set_xlim(0, 1000)
    axs[0].set_xticks([0, 500, 1000])
    axs[0].set_ylim(7e-16, 2)
    axs[1].set_ylim(3e-13, 2e12)
    axs[2].set_ylim(8e-6, 2.5e-2)
    axs[2].set_xlim(33, 60.4)
    axs[2].set_xticks([33, 40, 50, 60])
    axs[2].get_xticklabels()[0].set_horizontalalignment("left")
    axs[2].get_xticklabels()[-1].set_horizontalalignment("right")
    axs[2].yaxis.set_major_locator(FixedLocator([1e-5, 1e-4, 1e-3, 1e-2]))
    guide(axs[0], KW, "$100u$")
    guide(axs[1], MU, r"$\mu$", label_side="left")
    guide(axs[1], 60, "", vertical=True)
    handles = [Line2D([], [], color=c, marker=m, markerfacecolor="white", markersize=3, linewidth=1.1) for c, m in zip(NU_COLORS, NU_MARKERS)]
    legend(fig, handles, NU_LABELS, .075)
    legend(fig, [Line2D([], [], color=COLORS[4], linestyle=LINES[4]),
                 Line2D([], [], color=COLORS[0], linestyle="--"),
                 Line2D([], [], color=CLIPPING_COLOR, marker="o", markerfacecolor="none", linestyle="none", markersize=4)],
           ["Basic LS-RandRAND", "Original spectrum", r"$s_i^2\leq\nu$: becomes zero"], .008)
    save(fig, "nystrom_stabilization_sensitivity")


def approximation_full_spectrum():
    fig, ax = plt.subplots(figsize=(WIDTH, 2.65))
    fig.subplots_adjust(left=.13, right=.97, bottom=.34, top=.86)
    ax.set_yscale("log")
    ax.set_xlim(1, 60)
    ax.set_ylim(8e-6, 2e12)
    ax.set_xlabel("Eigenvalue index")
    ax.set_ylabel(r"Pre-subtraction $s_i^2$")
    ax.set_title("Nyström factor spectrum before subtracting the stabilization shift")
    data = read("nu_ablation", "approximation_eigenvalues.csv")
    for k, color, marker in zip(NU_CASES, NU_COLORS, NU_MARKERS):
        rows = [r for r in data if int(r["case_index"]) == k]
        curve(ax, rows, "index", "factor_squared_singular_value", color, marker=marker, tag=f"A:full_approximation:case{k}")
    original = [r for r in data if int(r["case_index"]) == 1]
    curve(ax, original, "index", "original_eigenvalue", COLORS[0], "--", tag="A:full_approximation:original")
    handles = [Line2D([], [], color=c, marker=m, markerfacecolor="white", markersize=3, linewidth=1.1) for c, m in zip(NU_COLORS, NU_MARKERS)]
    legend(fig, handles, NU_LABELS, .015)
    save(fig, "nystrom_approximation_full_spectrum")


def reference_spectrum_and_residual():
    fig = plt.figure(figsize=(WIDTH, 2.85))
    spectrum_ax = fig.add_axes([.095, .32, .355, .51])
    residual_ax = fig.add_axes([.585, .32, .38, .51])
    for ax in [spectrum_ax, residual_ax]:
        ax.set_yscale("log")
        ax.tick_params(length=2.5, pad=2)
        ax.yaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_minor_locator(NullLocator())
    spectrum_ax.set_xlim(1, 300)
    spectrum_ax.set_ylim(1e-11, 2e12)
    spectrum_ax.set_xticks([60, 180, 300])
    spectrum_ax.set_yticks([1e-10, 1e-8, 1, 1e12])
    spectrum_ax.set_xlabel("Eigenvalue index", labelpad=2)
    spectrum_ax.set_ylabel("Normal eigenvalue", labelpad=2)
    spectrum_ax.set_title("5(a) Original spectrum\nand regularization", pad=7)
    data = read("convergence_spectrum", "spectrum.csv")
    for row in data:
        row["unregularized_normal_eigenvalue"] = str(float(row["measured_sigma_A"]) ** 2)
    before_color = "#6B9EB8"
    curve(spectrum_ax, data, "index", "unregularized_normal_eigenvalue", before_color, "--",
          tag="A:reference_spectrum:before")
    curve(spectrum_ax, data, "index", "measured_lambda_H", COLORS[0],
          tag="A:reference_spectrum:after")
    guide(spectrum_ax, MU, r"$\mu$", label_side="left")
    guide(spectrum_ax, 60, "", vertical=True)

    # Keep the entire spectrum and enlarge the ten separated small spikes.
    tail_ax = fig.add_axes([.282, .595, .151, .207])
    tail_ax.set_yscale("log")
    tail_ax.set_xlim(290.5, 300.5)
    tail_ax.set_ylim(2e-11, 2e-7)
    tail_ax.set_xticks([291, 300])
    tail_ax.set_yticks([1e-10, 1e-8])
    tail_ax.tick_params(length=2, pad=1, labelsize=8)
    tail_ax.yaxis.set_minor_locator(NullLocator())
    tail_ax.xaxis.set_minor_locator(NullLocator())
    tail_ax.text(.04, .08, "Small spikes", transform=tail_ax.transAxes, fontsize=8)
    tail = [r for r in data if int(r["index"]) >= 291]
    curve(tail_ax, tail, "index", "unregularized_normal_eigenvalue", before_color, "--", "o",
          tag="A:reference_spectrum:tail_before", source_rows=data)
    curve(tail_ax, tail, "index", "measured_lambda_H", COLORS[0], "-", "s",
          tag="A:reference_spectrum:tail_after", source_rows=data)
    guide(tail_ax, MU, "")

    residual_ax.set_xlim(0, 5000)
    residual_ax.set_ylim(3e-10, 2)
    residual_ax.set_xticks([0, 2500, 5000])
    residual_ax.set_yticks([1e-9, 1e-6, 1e-3, 1])
    residual_ax.set_xlabel("LSQR iterations", labelpad=2)
    residual_ax.set_ylabel("Relative residual", labelpad=2)
    residual_ax.set_title("5(b) Primal-residual\nconvergence on $A_1$", pad=7)
    for method, color, line in zip(METHODS, COLORS, LINES):
        curve(residual_ax, read("convergence_spectrum", f"{method}_history.csv"), "iteration", "relative_residual_norm", color, line, tag=f"A:residual:{method}")
    fig.legend([Line2D([], [], color=before_color, linestyle="--"),
                Line2D([], [], color=COLORS[0])],
               [r"Before: $\sigma_i(A_1)^2$", r"After: $\sigma_i(A_1)^2+\mu$"],
               loc="lower center", bbox_to_anchor=(.28, .06), frameon=False,
               handlelength=2.4, labelspacing=.45)
    fig.legend([Line2D([], [], color=c, linestyle=l) for c, l in zip(COLORS, LINES)], NAMES,
               loc="lower center", bbox_to_anchor=(.772, .018), ncol=2, frameon=False,
               columnspacing=.9, handlelength=2, handletextpad=.45, labelspacing=.4)
    save(fig, "reference_spectrum_and_residual")


def supporting_tables():
    def sci(x):
        mantissa, power = f"{float(x):.2e}".split("e")
        return rf"${mantissa}\times10^{{{int(power)}}}$"

    main = read("convergence_spectrum", "summary.csv")
    rows = [r"\begin{tabular}{lrrr}\toprule Method & Iterations & Restarts & Final KW \\\midrule"]
    for r, name in zip(main, NAMES):
        tex_name = r"\Nys{}" if name == "Nyström" else name
        rows.append(rf"{tex_name} & {r['iterations']} & {r['restarts']} & {sci(r['karlson_walden_backward_error_estimate'])} \\")
    rows.append(r"\bottomrule\end{tabular}")
    (HERE / "reference_results.tex").write_text("\n".join(rows) + "\n")
    summary = read("nu_ablation", "summary.csv")
    rows = [r"\begin{tabular}{rrrrrr}\toprule $\nu/\nu_{\rm paper}$ & Clipped & $\tau_{\rm N}$ & Iterations & Restarts & Final KW \\\midrule"]
    for r in summary:
        rows.append(rf"{float(r['nu_over_paper']):.3g} & {r['clipped_eigenvalues']} & {sci(r['tau'])} & {r['iterations']} & {r['restarts']} & {sci(r['final_kw'])} \\")
    rows.append(r"\bottomrule\end{tabular}")
    (HERE / "shift_results.tex").write_text("\n".join(rows) + "\n")
    summary = read("small_spec_preconditioning", "summary.csv")
    rows = [r"\begin{tabular}{lrrr}\toprule Matrix & $\lambda_{\min}$, original & $\lambda_{\min}$, Nystr\"om & $\lambda_{\min}$, LS-RandRAND \\\midrule"]
    for k, alpha in enumerate(ALPHAS, 1):
        vals = [next(r for r in summary if int(r["case_index"]) == k and r["method"] == m) for m in ["original", "nystrom", "lsrand"]]
        rows.append(rf"$A_{{{alpha}}}$ & " + " & ".join(sci(r["minimum_normal_eigenvalue"]) for r in vals) + r" \\")
    rows.append(r"\bottomrule\end{tabular}")
    (HERE / "small_spectrum_results.tex").write_text("\n".join(rows) + "\n")
    read("small_spec_preconditioning", "convergence_summary.csv")
    for experiment in ["convergence_spectrum", "small_spec_preconditioning", "nu_ablation"]:
        path = PLOTTING / experiment / "output" / "settings.json"
        INPUTS[str(path.relative_to(PLOTTING))] = hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    FIGURES.mkdir(exist_ok=True)
    reference_convergence()
    small_spectrum_robustness()
    shift_sensitivity()
    approximation_full_spectrum()
    reference_spectrum_and_residual()
    supporting_tables()
    manifest = {"inputs_sha256": INPUTS, "renderer_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "matplotlib_version": matplotlib.__version__, "minimum_plot_font_pt": 8,
                "width_inches": WIDTH, "curves": AUDIT, "displayed_nu_cases": NU_CASES,
                "nu_colors": dict(zip(map(str, NU_CASES), NU_COLORS)),
                "clipping_highlights": CLIPPING, "approximation_tail_view": {"indices": [33, 60], "ylim": [8e-6, 2.5e-2]},
                "leading_spectrum_insets": {"panels": ["2b", "2c"], "indices": [1, 10],
                                             "varying_indices": [1, 5], "quantity": "original regularized normal eigenvalues"},
                "figures": ["reference_convergence", "small_spectrum_robustness", "nystrom_stabilization_sensitivity",
                            "nystrom_approximation_full_spectrum", "reference_spectrum_and_residual"],
                "mutates_numerical_inputs": False, "normalization": "native saved values"}
    (HERE / "figure_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Rendered five vector figures and supporting tables in {HERE}")


if __name__ == "__main__":
    main()
