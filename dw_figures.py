"""Plotting helpers for the GW250114 direct-wave example notebook.

Everything here only reads posterior samples: the fits themselves are set up and run in the notebook.
A fit result is a dict of per-chain samples, ``r["m"]``, ``r["chi"]`` with shape (chain, draw) and
``r["f"]``, ``r["g"]``, ``r["a"]`` (and ``r["df"]``, ``r["dg"]`` for deviation fits) with shape
(chain, draw, component). Results are passed around as ``res[(model, start_time)]``.

Time unit: start times t0 - t_peak are given in t_Mf = 0.337 ms, the detector-frame remnant mass in seconds.
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.colors import BoundaryNorm, ListedColormap
from scipy import stats

import ringdown as rd

HERE = os.path.dirname(os.path.abspath(__file__))
STYLE = os.path.join(HERE, "stylesheet.mplstyle")
FIG_WIDTH = 246.0 / 72.27                    # one column (inches)
T_MF = 0.337e-3                              # s

# components of each model, in the order of the modes in the fit
COMPONENTS = {"220+221": ["220", "221"], "220+DW": ["220", "DW"], "220+221+DW": ["220", "221", "DW"],
              "220+221+222": ["220", "221", "222"], "220+DW+330": ["220", "DW", "330"],
              "220+DW+d330": ["220", "DW", "330"]}


def colors2(n):
    """`n` magma colours, trimmed of the extremes."""
    return [plt.cm.magma(x) for x in np.linspace(0.07, 0.88, n)]


# ---------------------------------------------------------------------------
# labels: QNMs as (l,m,n), the direct wave as DW
# ---------------------------------------------------------------------------

def lmn(mode):
    mode = str(mode).strip()
    if mode == "DW":
        return r"\mathrm{DW}"
    if len(mode) == 3 and mode.isdigit():
        return "({}{{,}}{}{{,}}{})".format(*mode)
    return rf"\mathrm{{{mode}}}"


def model_label(name, prefix="", wrap=None):
    """'220+221+DW' -> '$(2,2,0) + (2,2,1) + \\mathrm{DW}$'; with `wrap` = k, components after the k-th go on new
    lines starting with '+'."""
    modes = [m.strip() for m in name.split("+")] if isinstance(name, str) else list(name)
    if wrap and len(modes) > wrap:
        return "\n".join([model_label(modes[:wrap], prefix)] + model_label(modes[wrap:], r"+\:", wrap).split("\n"))
    return "$" + prefix + " + ".join(lmn(m) for m in modes) + "$"


def mode_symbol(sym, mode, suffix=""):
    return rf"${sym}_{{{lmn(mode)}}}{suffix}$"


def base_legend(ax, handles, names, **kw):
    """Legend with the components shared by all `names` as title and '+ ...' entries."""
    lists = [[m.strip() for m in n.split("+")] for n in names]
    k = 0
    while all(len(l) > k + 1 for l in lists) and len({l[k] for l in lists}) == 1:
        k += 1
    labels = [model_label(l[k:], prefix=r"+\:") for l in lists]
    kw = dict(dict(alignment="left", title_fontsize=kw.get("fontsize", plt.rcParams["legend.fontsize"])), **kw)
    return ax.legend(handles, labels, title=model_label(lists[0][:k]) if k else None, **kw)


# ---------------------------------------------------------------------------
# amplitudes: significance and predicted evolution
# ---------------------------------------------------------------------------

def amplitude_significance(a):
    """Significance of A > 0 as in arXiv:2509.08054 (Supp. IIB3): HPD mass at which A = 0 is excluded, from a KDE
    reflected about A = 0. Returns (p, sigma); saturates at ~8 sigma."""
    a = np.asarray(a).ravel()
    kde = stats.gaussian_kde(a)
    grid = np.linspace(0, a.max() * 1.2, 4000)
    k = kde(grid) + kde(-grid)
    p = min(np.trapezoid(np.where(k > k[0], k, 0.0), grid), 1 - 1e-16)
    return p, stats.norm.isf((1 - p) / 2)


def amplitude_excluded_below(a, nsigma=3.0, ngrid=8000):
    """Amplitude below which A is excluded at >= nsigma (the hatching of 2509.08054 Fig. 3): the lower edge of the
    highest-density region (reflected KDE) holding mass erf(nsigma / sqrt 2); 0 if A = 0 lies inside it."""
    a = np.asarray(a).ravel()
    kde = stats.gaussian_kde(a)
    bw = np.sqrt(kde.covariance[0, 0])
    grid = np.linspace(0, a.max() + 12 * bw, ngrid)
    dx = grid[1] - grid[0]
    k = kde(grid) + kde(-grid)
    k /= k.sum() * dx
    order = np.argsort(k)
    low_mass = np.cumsum(k[order]) * dx
    n_out = np.searchsorted(low_mass, 2 * stats.norm.sf(nsigma), side="right")
    kstar = k[order][n_out - 1] if n_out > 0 else -np.inf
    return 0.0 if k[0] > kstar else grid[np.argmax(k > kstar)]


def predicted_from(r, i, lab, t_grid, t_ref):
    """Amplitude of component i at start times t_grid [t_Mf], predicted from fit r (started at t_ref): a QNM decays
    as exp(-g dt); the DW follows its Gaussian envelope exp(-g x - c x^2 / 2), x = t - t_peak, c = gamma / M_f^2."""
    a, g = r["a"][..., i].ravel(), r["g"][..., i].ravel()
    x_ref, x = t_ref * T_MF, np.asarray(t_grid)[:, None] * T_MF
    if lab == "DW":
        c = rd.qnms.GDW[2] / (r["m"].ravel() * rd.qnms.T_MSUN) ** 2
        logE = lambda y: -g * y - 0.5 * c * y ** 2
        return a * np.exp(logE(x) - logE(x_ref))
    return a * np.exp(-g * (x - x_ref))


def median_params(r):
    """Fit r reduced to one sample: the median a and g of each component, and the median m."""
    flat = lambda k: r[k].reshape(-1, r[k].shape[-1])
    return {"a": np.median(flat("a"), axis=0), "g": np.median(flat("g"), axis=0), "m": np.atleast_1d(np.median(r["m"]))}


def _bands(ax, ref, i, lab, t_grid, t_ref):
    """Grey 50% / 90% bands of the evolution predicted from the reference fit, its median (dashed), and t_ref."""
    p = np.percentile(predicted_from(ref, i, lab, t_grid, t_ref), [5, 25, 50, 75, 95], axis=1) / 1e-21
    ax.fill_between(t_grid, p[0], p[4], color="0.9", lw=0, zorder=0)
    ax.fill_between(t_grid, p[1], p[3], color="0.78", lw=0, zorder=0)
    ax.plot(t_grid, predicted_from(median_params(ref), i, lab, t_grid, t_ref)[:, 0] / 1e-21, c="0.4", lw=0.7, ls="--",
            zorder=1)
    ax.axvline(t_ref, c="0.5", ls=":", lw=0.6, zorder=0)


def _bar(ax, x, a, st, label=None):
    """90% (thin) and 50% (thick) interval, open marker at the median."""
    q5, q25, q50, q75, q95 = np.percentile(a, [5, 25, 50, 75, 95])
    ax.plot([x, x], [q5, q95], c=st["color"], lw=0.8, zorder=2)
    ax.plot([x, x], [q25, q75], c=st["color"], lw=2.6, solid_capstyle="butt", zorder=2)
    ax.plot(x, q50, st["marker"], c=st["color"], mfc="w", mew=0.8, ms=3.2 * st.get("ms_scale", 1), zorder=3,
            label=label)


def _hatch(ax, res, m, lab, ts, color):
    """Amplitudes excluded at >= 3 sigma by model m, joined across start times ts."""
    ts = [t for t in ts if res.get((m, t)) is not None]
    ae = [amplitude_excluded_below(res[(m, t)]["a"][..., COMPONENTS[m].index(lab)], 3.0) / 1e-21 for t in ts]
    ax.fill_between(ts, 0, ae, facecolor="none", edgecolor=color, hatch="//////", lw=0, alpha=0.5, zorder=1)
    ax.plot(ts, ae, c=color, lw=0.6, alpha=0.8, zorder=1)


def _save(fig, outdir, fname, **kw):
    os.makedirs(outdir, exist_ok=True)
    for ext in ["pdf", "png"]:
        fig.savefig(os.path.join(outdir, f"{fname}.{ext}"), **kw)


# ---------------------------------------------------------------------------
# figures
# ---------------------------------------------------------------------------

def mass_spin_figure(res, imr, starts, outdir, fname="mass_spin_vs_start",
                     panels=("220+221", "220+DW", "220+221+DW", "220+221+222"), xlim=(50, 90), ylim=(0.45, 0.95),
                     snr=None, snr_model="220+DW"):
    """2x2 remnant figure: 90% regions of (M_f, chi_f) per start time, one panel per model, IMR 90% region in grey.
    imr: dict with IMR samples "m" and "chi". snr: {start time: posterior samples of the network matched-filter SNR}
    of snr_model; if given, a bottom panel shows their median against start time."""
    starts = np.asarray(starts)
    cols = [plt.cm.viridis(x) for x in np.linspace(0, 0.95, len(starts))]
    cmap, norm = ListedColormap(cols), BoundaryNorm(np.append(starts - 2.5, starts[-1] + 2.5), len(starts))
    m_imr, chi_imr = np.median(imr["m"]), np.median(imr["chi"])
    with plt.style.context(STYLE):
        if snr is None:
            fig, axs = plt.subplots(2, 2, figsize=(FIG_WIDTH, 1.08 * FIG_WIDTH), sharex=True, sharey=True,
                                    gridspec_kw=dict(hspace=0.06, wspace=0.06))
        else:
            fig = plt.figure(figsize=(FIG_WIDTH, 1.37 * FIG_WIDTH))
            outer = fig.add_gridspec(2, 1, height_ratios=[2.0, 0.43], hspace=0.27)
            axs = outer[0].subgridspec(2, 2, hspace=0.06, wspace=0.06).subplots(sharex=True, sharey=True)
        for ax, name in zip(axs.flat, panels):
            sns.kdeplot(x=imr["m"], y=imr["chi"], levels=[0.1, 1], fill=True, color="0.6", ax=ax, zorder=1)
            for t, c in zip(starts, cols):
                r = res.get((name, int(t)))
                if r is not None:
                    sns.kdeplot(x=r["m"].ravel(), y=r["chi"].ravel(), levels=[0.1], color=c, linewidths=0.8, ax=ax,
                                zorder=2)
            ax.axhline(chi_imr, color="0.5", lw=0.7, ls="--", zorder=1)
            ax.axvline(m_imr, color="0.5", lw=0.7, ls="--", zorder=1)
            ax.text(0.04, 0.95, model_label(name, wrap=2), transform=ax.transAxes, ha="left", va="top")
            ax.set(xlim=xlim, ylim=ylim, xlabel="", ylabel="")
            ax.set_xticks([55, 65, 75, 85])
            ax.minorticks_on()
        for ax in axs[-1]:
            ax.set_xlabel(r"$M_f\ [M_\odot]$")
        for ax in axs[:, 0]:
            ax.set_ylabel(r"$\chi_f$")
        cbar = fig.colorbar(plt.cm.ScalarMappable(cmap=cmap, norm=norm), ax=axs, location="top", ticks=starts,
                            fraction=0.05, pad=0.03, aspect=35)
        cbar.set_label(r"$t_0 - t_{\rm peak}\ [M_f]$")
        cbar.ax.tick_params(length=0)
        cbar.outline.set_linewidth(0.5)
        if snr is not None:
            ax = fig.add_subplot(outer[1])
            for t, c in zip(starts, cols):      # posterior median; the 5-95% spread is only ~0.1
                ax.plot(t, np.median(snr[int(t)]), "+", ms=7, mec=c, mew=1.8, zorder=3)
            ax.set(xlabel=r"$t_0 - t_{\rm peak}\ [M_f]$", ylabel=r"$\rho_{\rm mf}$", xticks=starts,
                   xlim=(starts[0] - 2.5, starts[-1] + 2.5), ylim=(25, 53), yticks=[30, 40, 50])
            ax.text(0.97, 0.9, model_label(snr_model), transform=ax.transAxes, ha="right", va="top")
            ax.minorticks_on()
            ax.grid(color="gainsboro", alpha=0.7, zorder=0)
            ax.set_axisbelow(True)
            ax.tick_params(axis="x", which="minor", bottom=False, top=False)
        _save(fig, outdir, fname)
    return fig


STYLE_221 = {"220+221+DW": dict(color="#d9822b", marker="o"),
             "220+DW": dict(color=plt.cm.Blues(0.8), marker="s"),
             "220+221": dict(color="#b5478a", marker="D", ms_scale=0.85)}


def amplitudes_221_figure(res, series, hatches, t_ref, t_grid, xlim, xticks, outdir, fname, ref_model="220+221+DW",
                          panels=("220", "DW", "221"), ylims=None, legend_kw=None):
    """Amplitudes at each start time for 220 + 221 + DW, 220 + DW and 220 + 221, with the evolution predicted from the
    ref_model fit at t_ref. series: {model: (start times, x offset)}; hatches: {panel: (model, start times)}."""
    ref, labs = res[(ref_model, t_ref)], COMPONENTS[ref_model]
    with plt.style.context(STYLE):
        fig, axs = plt.subplots(len(panels), 1, figsize=(FIG_WIDTH, 1.45 * FIG_WIDTH), sharex=True,
                                gridspec_kw=dict(hspace=0.08))
        for ax, lab in zip(axs, panels):
            _bands(ax, ref, labs.index(lab), lab, t_grid, t_ref)
            if lab in hatches:
                m, ts = hatches[lab]
                _hatch(ax, res, m, lab, ts, STYLE_221[m]["color"])
            for m, (starts, dx) in series.items():
                if lab not in COMPONENTS[m]:
                    continue
                first = True
                for t in starts:
                    r = res.get((m, t))
                    if r is None:
                        continue
                    _bar(ax, t + dx, r["a"][..., COMPONENTS[m].index(lab)].ravel() / 1e-21, STYLE_221[m],
                         model_label(m) if first else None)
                    first = False
            ax.set_ylabel(mode_symbol("A", lab) + r"$(t_0)\ [10^{-21}]$")
            ax.set_ylim(bottom=0, top=(ylims or {}).get(lab))
            ax.minorticks_on()
        h, l = [], []
        for ax in axs:
            for hh, ll in zip(*ax.get_legend_handles_labels()):
                if ll not in l:
                    h.append(hh)
                    l.append(ll)
        names = [m for m in series if model_label(m) in l]
        base_legend(axs[0], [h[l.index(model_label(m))] for m in names], names,
                    **(legend_kw or dict(loc="upper right", handlelength=1.0, borderaxespad=0.3)))
        axs[-1].set(xlabel=r"$t_0 - t_{\rm peak}\ [M_f]$", xlim=xlim)
        axs[-1].set_xticks(xticks)
        _save(fig, outdir, fname)
    return fig


HIGHER_COL = {"320": "#2a9d4b", "330": "#c0392b"}


def amplitudes_3x0_figure(res, third="330", t_ref=-10, outdir=".", fname="pp330_amplitudes", ylims=None):
    """Amplitudes of 220 + DW + <third> (even t0) and 220 + DW (odd t0) against start time, with the evolution
    predicted from the 220 + DW + <third> fit at t_ref, and its 3 sigma exclusion (hatched, from every t0)."""
    ref_model = f"220+DW+{third}"
    labs = COMPONENTS[ref_model]
    ref = res[(ref_model, t_ref)]
    t_grid = np.linspace(-16, 6, 200)
    shown = {ref_model: dict(starts=range(-14, 5, 2), color=HIGHER_COL[third], marker="o", hatch=list(range(-15, 6))),
             "220+DW": dict(starts=range(-15, 6, 2), color=plt.cm.Blues(0.8), marker="s", hatch=None)}
    with plt.style.context(STYLE):
        fig, axs = plt.subplots(len(labs), 1, figsize=(FIG_WIDTH, 1.45 * FIG_WIDTH), sharex=True,
                                gridspec_kw=dict(hspace=0.08))
        for ax, lab in zip(axs, labs):
            _bands(ax, ref, labs.index(lab), lab, t_grid, t_ref)
            for m, st in shown.items():
                if lab not in COMPONENTS[m]:
                    continue
                j = COMPONENTS[m].index(lab)
                for t in st["starts"]:
                    r = res.get((m, t))
                    if r is not None:
                        _bar(ax, t, r["a"][..., j].ravel() / 1e-21, st,
                             model_label(m) if t == st["starts"][0] else None)
                if st["hatch"] is not None:
                    _hatch(ax, res, m, lab, st["hatch"], st["color"])
            ax.set_ylabel(mode_symbol("A", lab) + r"$(t_0)\ [10^{-21}]$")
            ax.set_ylim(bottom=0, top=(ylims or {}).get(lab))
            ax.minorticks_on()
        h, l = axs[0].get_legend_handles_labels()
        names = [m for m in shown if model_label(m) in l]
        base_legend(axs[0], [h[l.index(model_label(m))] for m in names], names, loc="upper right", handlelength=1.0,
                    borderaxespad=0.3)
        axs[-1].set(xlabel=r"$t_0 - t_{\rm peak}\ [M_f]$", xlim=(-16, 6))
        axs[-1].set_xticks(range(-15, 6, 5))
        _save(fig, outdir, fname)
    return fig


REF_MARK = {"320": dict(marker="D", color="#2a9d4b", ms_scale=0.8), "330": dict(marker="X", color="#7b3fa0")}


def spectroscopy_330_figure(res_d, starts, f_imr, df_bounds, outdir, fname="d330", xlim=(-0.5, 0.4),
                            flim=((325, 460), (235, 262)), headroom=1.02, kerr_loc="upper right"):
    """Fig. 4 of 2509.08054 for 220 + DW + delta330. Top: 90% regions in the (f_330, f_220) plane, with the Kerr
    region of the 330 for any (M_f, chi_f) shaded and the IMR values marked. Bottom: 1D delta f_330 posteriors (90%
    interval shaded, line at the median), with the 330, 320 and 220 frequencies at the IMR remnant.
    f_imr: {"220": ..., "320": ..., "330": ...} Kerr frequencies at the IMR remnant [Hz]."""
    ref, other, i = "330", "320", COMPONENTS["220+DW+d330"].index("330")
    lo_b, hi_b = df_bounds
    cols = dict(zip(starts, colors2(4)[:3]))
    m330, m320, m220 = (1, -2, 3, 3, 0), (1, -2, 3, 2, 0), (1, -2, 2, 2, 0)
    with plt.style.context(STYLE):
        fig, (ax, axr) = plt.subplots(2, 1, figsize=(FIG_WIDTH, 1.6 * FIG_WIDTH),
                                      gridspec_kw=dict(height_ratios=[1, 0.8], hspace=0.38))
        chis = np.linspace(0, 0.99, 200)
        ratio = rd.qnms.KerrMode(m330).ftau(chis, 68.4)[0] / rd.qnms.KerrMode(m220).ftau(chis, 68.4)[0]
        y = np.array([100.0, 400.0])
        ax.fill(np.r_[ratio.min() * y, (ratio.max() * y)[::-1]], np.r_[y, y[::-1]], fc="0.75", ec="none", lw=0.4,
                alpha=0.6, zorder=0, label=f"Kerr {model_label(ref)}")
        for lab in (ref, other):
            st = REF_MARK[lab]
            ax.plot(f_imr[lab], f_imr["220"], st["marker"], c=st["color"], ms=4.5 * st.get("ms_scale", 1), mec="k",
                    mew=0.4, zorder=4)
            ax.annotate(model_label(lab), (f_imr[lab], f_imr["220"]), xytext=(4, 3), textcoords="offset points",
                        fontsize=7, color=st["color"], bbox=dict(fc="w", ec="none", pad=0.6, alpha=0.85))
        for t in starts:
            r = res_d[t]
            sns.kdeplot(x=r["f"][..., i].ravel(), y=r["f"][..., 0].ravel(), levels=[0.1], color=cols[t], ax=ax,
                        linewidths=1.0)
        ax.set(xlabel=mode_symbol("f", ref) + " [Hz]", ylabel=mode_symbol("f", "220") + " [Hz]", xlim=flim[0],
               ylim=flim[1])
        ax.legend(loc=kerr_loc, fontsize=6, handlelength=1.2, borderaxespad=0.3)
        ax.minorticks_on()
        g = np.linspace(lo_b, hi_b, 800)
        for t in starts:
            x = res_d[t]["df"][..., i].ravel()
            kde = stats.gaussian_kde(x)
            d = kde(g) + kde(2 * lo_b - g) + kde(2 * hi_b - g)        # reflected at the prior bounds
            q5, q50, q95 = np.percentile(x, [5, 50, 95])
            band = (g >= q5) & (g <= q95)
            axr.plot(g, d, c=cols[t], lw=1.0, label=rf"${t:+g}\,M_f$")
            axr.fill_between(g[band], d[band], color=cols[t], alpha=0.2, lw=0)
            axr.plot([q50, q50], [0, np.interp(q50, g, d)], c=cols[t], lw=1.0)
        axr.set_ylim(0, headroom * axr.get_ylim()[1])
        axr.axvspan(xlim[0], lo_b, fc="none", ec="0.75", hatch="////", lw=0, zorder=0)
        lines = {ref: 0.0, other: np.log(f_imr[other] / f_imr[ref]), "220": np.log(f_imr["220"] / f_imr[ref])}
        for lab, ls in [(ref, "-"), (other, "--"), ("220", ":")]:
            axr.axvline(lines[lab], c="k", ls=ls, lw=0.7)
            ha = "center" if lab == "220" else ("right" if lines[lab] < lines[{ref: other, other: ref}[lab]] else "left")
            axr.text(lines[lab], 1.01, model_label(lab), transform=axr.get_xaxis_transform(), ha=ha, va="bottom",
                     fontsize=7)
        axr.set(xlabel=mode_symbol(r"\delta f", ref), ylabel="posterior density", xlim=xlim)
        axr.set_yticks([])
        axr.minorticks_on()
        axr.legend(loc="upper right", fontsize=6, handlelength=1.5, borderaxespad=0.3, title=r"$t_0 - t_{\rm peak}$",
                   title_fontsize=6, frameon=True, framealpha=1, edgecolor="none", fancybox=False).set_zorder(5)
        _save(fig, outdir, fname, bbox_inches="tight")
    return fig
