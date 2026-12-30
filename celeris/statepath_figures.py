# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.
"""StatePathway (statepath.py), the job's figures: landscape, states, changes between states, route."""
from __future__ import annotations

from . import modparts
modparts.part(__name__, "statepath")          # (this file's code runs in statepath's namespace: modparts.include)

import numpy as np

from .statepath_grid import G_CAP


# ================================================================================================ figures
def landscape_figure(path: str, L: dict, axes: list, title_: str):
    from .plotstyle import themed
    themed(_draw_landscape)(path, L, axes, title_)


def _draw_landscape(path, L, axes, title_):
    from .plotstyle import T, grid_y, plt, title, top
    g = L["grid"]
    d = len(g.n)
    G = np.where(L["G"] >= G_CAP, np.nan, L["G"])
    if d == 1:
        x = g.axes()[0]
        fig, ax = plt.subplots(1, 1, figsize=(8.0, 4.2))
        fig.subplots_adjust(left=0.09, right=0.98, top=top(fig, 0.8), bottom=0.13)
        sd = L["G_boot"].std(0) if L["G_boot"] is not None else None
        lab = L["labels"]
        top_ = np.nanmax(G[np.isfinite(G)]) if np.isfinite(G).any() else 1.0
        ylim = (-0.6, min(G_CAP, top_ + 0.8))
        for k in range(int(lab.max()) + 1 if (lab >= 0).any() else 0):
            m = lab == k
            # a filled band, not axvspan: the page's interactive figure draws rectangles as opaque bars
            ax.fill_between(x, ylim[0], ylim[1], where=m, color=T.series[k % len(T.series)], alpha=0.10, lw=0)
            b = L["basins"][k]
            ax.text(b["minimum"][0], b["G_min_kT"] - 0.35, f"{k + 1}", ha="center", va="top", color=T.ink, fontsize=11,
                    fontweight="bold")
        Go = np.where(L["G_obs"] >= G_CAP, np.nan, L["G_obs"])
        ax.plot(x, Go - np.nanmin(Go), lw=1.2, ls="--", color=T.ink3, label="measured coordinates (no deconvolution)")
        if sd is not None:
            ax.fill_between(x, G - sd, G + sd, color=T.series[0], alpha=0.25, lw=0, label="± 1 sd (micrograph bootstrap)")
        ax.plot(x, G, lw=2.0, color=T.series[0], label="G(z), noise deconvolved")
        for h, (wh, ls) in enumerate(zip(L["w_half"], (":", "-."))):
            gh = -np.log(np.maximum(wh, 1e-300))
            gh = np.where(gh - gh.min() >= G_CAP, np.nan, gh - gh.min())
            ax.plot(x, gh, lw=1.0, ls=ls, color=T.series[2], alpha=0.9, label=f"half set {h + 1}, fitted alone")
        for s in L["saddles"]:
            ax.plot(s["point"][0], s["G_kT"], marker="v", ms=7, color=T.accent, ls="none")
        ax.set_xlabel(axes[0]["label"] + " (prior sd units)")
        ax.set_ylabel("G / kT")
        ax.set_ylim(*ylim)
        grid_y(ax)
        ax.legend(fontsize=7.5, loc="upper center", ncol=2)
    else:
        X, Y = g.axes()[0], g.axes()[1]
        Gs = G if d == 2 else np.nanmin(np.where(np.isnan(G), np.inf, G), axis=tuple(range(2, d)))
        Gs = np.where(np.isinf(Gs), np.nan, Gs) if d > 2 else Gs
        along = len(L["path"] or []) >= 2         # one state has no path: no empty "along the path" panel
        if along:
            fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.6), gridspec_kw=dict(width_ratios=[1.25, 1]))
            fig.subplots_adjust(left=0.07, right=0.97, top=top(fig, 0.8), bottom=0.12, wspace=0.28)
        else:
            fig, axs = plt.subplots(1, 1, figsize=(6.4, 4.8), squeeze=False)
            axs = axs[0]
            fig.subplots_adjust(left=0.12, right=0.95, top=top(fig, 0.8), bottom=0.12)
        ax = axs[0]
        im = ax.contourf(X, Y, Gs.T, levels=np.arange(0, min(G_CAP, np.nanmax(Gs) + 0.5), 0.5), cmap=T.density.reversed())
        ax.contour(X, Y, Gs.T, levels=np.arange(0, min(G_CAP, np.nanmax(Gs) + 0.5), 1.0), colors=[T.ink3], linewidths=0.4)
        fig.colorbar(im, ax=ax, fraction=0.05, pad=0.02, label="G / kT" + (" (lowest over the other dimensions)" if d > 2 else ""))
        if along:
            p = np.asarray(L["path"])
            ax.plot(p[:, 0], p[:, 1], color=T.accent, lw=1.8, label="route between the states")
        for k, b in enumerate(L["basins"]):
            ax.plot(b["minimum"][0], b["minimum"][1], marker="o", ms=6, color=T.series[k % len(T.series)], ls="none")
            ax.text(b["minimum"][0], b["minimum"][1], f" {k + 1}", color=T.ink, fontsize=11, fontweight="bold")
        for s in L["saddles"]:
            ax.plot(s["point"][0], s["point"][1], marker="x", ms=7, color=T.accent, ls="none")
        ax.set_xlabel(axes[0]["label"])
        ax.set_ylabel(axes[1]["label"])
        ax.set_title("Free energy (deconvolved)")
        if along:
            a2 = axs[1]
            p = np.asarray(L["path"])
            s_ = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
            idx = [int(np.argmin(((g.points() - q) ** 2).sum(1))) for q in p]
            gp = L["G"].ravel()[idx]
            a2.plot(s_, gp, lw=2.0, color=T.series[0])
            if L["G_boot"] is not None:
                sd = L["G_boot"].reshape(len(L["G_boot"]), -1)[:, idx].std(0)
                a2.fill_between(s_, gp - sd, gp + sd, color=T.series[0], alpha=0.25, lw=0)
            a2.set_xlabel("distance along the route")
            a2.set_ylabel("G / kT")
            grid_y(a2)
            a2.set_title("Along the route")
    title(fig, "Free-energy landscape", title_)
    fig.savefig(path)
    plt.close(fig)


def states_figure(path: str, L: dict, rec_rows: list, kt: float, title_: str) -> bool:
    """The states side by side (populations, ratios, the core maps' resolutions). One state has nothing to set side by
    side: no file, False (the page's state table says it)."""
    if len(L.get("basins") or []) < 2:
        return False
    from .plotstyle import themed
    themed(_draw_states)(path, L, rec_rows, kt, title_)
    return True


def _draw_states(path, L, rec_rows, kt, title_):
    from .plotstyle import T, grid_y, plt, title, top
    B = L["basins"]
    res = [r["resolution_a"] if r else np.nan for r in rec_rows]
    with_res = bool(np.isfinite(np.asarray(res, float)).any())     # (no empty "not reconstructed" panel)
    fig, axs = plt.subplots(1, 3 if with_res else 2, figsize=(11.5 if with_res else 8.0, 3.8))
    fig.subplots_adjust(left=0.06 if with_res else 0.08, right=0.98, top=top(fig, 0.8), bottom=0.15, wspace=0.35)
    x = np.arange(1, len(B) + 1)
    cols = [T.series[k % len(T.series)] for k in range(len(B))]
    axs[0].bar(x, [b["population"] * 100 for b in B], yerr=[(b["population_err"] or 0) * 100 for b in B],
               color=cols, ecolor=T.ink2, capsize=3)
    for k, b in enumerate(B):
        if len(b.get("population_halves") or []) == 2:
            axs[0].plot([k + 0.8, k + 1.2], [b["population_halves"][0] * 100, b["population_halves"][1] * 100],
                        ls="none", marker="o", ms=3, color=T.ink)
    p0 = max(b["population"] for b in B)
    rat = [b["population"] / p0 for b in B]
    rer = [r * (b["dG_err_kT"] or 0.0) for r, b in zip(rat, B)]       # d(ratio) = ratio x d(ln ratio)
    axs[1].errorbar(x, rat, yerr=rer, ls="none", marker="o", color=T.series[0], capsize=3)
    axs[1].set_ylim(0, 1.15)
    if with_res:
        axs[2].bar(x, res, color=cols)
        axs[2].set_title("Core map resolution (Å)")
        axs[2].set_xlabel("state")
    axs[0].set_title("Population (%)")
    axs[0].set_xlabel("state")
    axs[1].set_title("Ratio to the largest state")
    axs[1].set_ylabel("ratio")
    axs[1].set_xlabel("state")
    for a in axs:
        a.set_xticks(x)
        grid_y(a)
    title(fig, "States", title_)
    fig.savefig(path)
    plt.close(fig)


def changes_figure(path: str, M: dict, L: dict, title_: str) -> bool:
    """The changes between the states as a figure of the panels that have something to show (changes_panels); none
    (one state, or no chain whose density or position changes): no file is written and False is returned."""
    if not changes_panels(M):
        return False
    from .plotstyle import themed
    themed(_draw_changes)(path, M, L, title_)
    return True


def changes_panels(M: dict | None) -> list:
    """The panels of the changes figure that hold data: "density" (chains whose density changes between the states),
    "steps" (state-to-state changes of the models) and "chains" (chains moving within their rigid body). A panel
    without data is left out (an empty axis with a note in it read as a broken figure)."""
    M = M or {}
    out = []
    if [v for v in M.get("occupancy_varying") or [] if isinstance(v, dict) and v.get("level")]:
        out.append("density")
    if (M.get("changes") or {}).get("steps"):
        out.append("steps")
    if M.get("chain_motions"):
        out.append("chains")
    return out


def _chain_label(c: str, name: str, n: int = 18) -> str:
    return c + (" " + name[:n] if name else "")


def _draw_changes(path, M, L, title_):
    """Presence of the chains whose density changes (each state's own reconstruction, in zones of its own model; cells
    drawn as they are, no interpolation), each step's change against the fit's own (noise floor), and the chains that
    move within their rigid body - each only when it has data (changes_panels)."""
    from .plotstyle import T, grid_y, plt, title, top
    kinds = changes_panels(M)
    ratios = {"density": 1.1, "steps": 1.0, "chains": 1.0}
    fig, axs = plt.subplots(1, len(kinds), figsize=(1.0 + 3.8 * len(kinds), 4.4), squeeze=False,
                            gridspec_kw=dict(width_ratios=[ratios[k] for k in kinds]))
    fig.subplots_adjust(left=0.1 if len(kinds) > 1 else 0.22, right=0.98, top=top(fig, 0.8), bottom=0.2, wspace=0.55)
    ax_of = dict(zip(kinds, axs[0]))
    if "density" in ax_of:
        ax = ax_of["density"]
        rows = [v for v in M.get("occupancy_varying") or [] if isinstance(v, dict) and v.get("level")][:14]
        names = [_chain_label(v["chain"], v.get("name", "")) for v in rows]
        mat = np.array([[np.nan if x is None else max(x, 0.0) for x in v["level"]] for v in rows], float)
        im = ax.imshow(mat, aspect="auto", cmap=T.density, vmin=0, vmax=1.2, interpolation="nearest")
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels(names, fontsize=7)
        ax.set_xticks(range(mat.shape[1]))
        ax.set_xticklabels([str(k + 1) for k in range(mat.shape[1])])
        fig.colorbar(im, ax=ax, fraction=0.05, pad=0.02, label="density / the typical chain's")
        for i, v in enumerate(rows):
            for k, pr in enumerate(v.get("present") or []):
                if pr is False:
                    ax.text(k, i, "absent", ha="center", va="center", fontsize=6.5, color=T.ink)
        ax.set_title(f"Chain density per state ({M.get('occupancy_source') or 'maps'})"[:60])
        ax.set_xlabel("state")
    if "steps" in ax_of:
        ax = ax_of["steps"]
        ch = M.get("changes") or {}
        steps, floor = ch.get("steps") or [], ch.get("floor")
        lab = [f"{x['a']}→{x['b']}" for x in steps] + (["fit alone"] if floor else [])
        rms = [x["rms_a"] for x in steps] + ([floor["rms_a"]] if floor else [])
        spr = [x["spring_rms_a"] for x in steps] + ([floor["spring_rms_a"]] if floor else [])
        xx = np.arange(len(lab))
        cols = [T.series[0]] * len(steps) + ([T.ink3] if floor else [])
        ax.bar(xx - 0.2, rms, width=0.4, color=cols, label="rms of all atoms")
        ax.bar(xx + 0.2, spr, width=0.4, color=[T.series[1]] * len(steps) + ([T.ink3] if floor else []),
               label="rms change of a 15 Å spring")
        ax.set_xticks(xx)
        ax.set_xticklabels(lab, fontsize=8)
        ax.set_ylabel("Å")
        ax.legend(fontsize=7)
        grid_y(ax)
        ax.set_title("State to state (grey: the fit alone)")
    if "chains" in ax_of:
        ax = ax_of["chains"]
        top_ = (M.get("chain_motions") or [])[:10]
        ax.barh(range(len(top_))[::-1], [c["angle_deg"] for c in top_], color=T.series[0])
        ax.set_yticks(range(len(top_))[::-1])
        ax.set_yticklabels([_chain_label(c["chain"], c["name"], 14) + f" (body {c['body']}, "
                            f"{100 * c['share_in_body']:.0f} %)" for c in top_], fontsize=7)
        ax.set_xlabel("turn within its body (°, a lower bound)")
        ax.set_title("Chains moving within their body")
    title(fig, "What changes between the states", title_)
    fig.savefig(path)
    plt.close(fig)


def route_figure(path: str, prof: dict, route: dict | None, axes: list, title_: str):
    from .plotstyle import themed
    themed(_draw_route)(path, prof, route, axes, title_)


def _draw_route(path, prof, route, axes, title_):
    """Along the route, on one x: the free energy (deconvolved, its bootstrap sd, the measurements' own density
    dashed; the states' basins shaded, frames marked), the rigid bodies' turn from the first frame (lower bounds),
    and for a linear latent model the chains' density (extrapolated stretches shaded)."""
    from .plotstyle import T, grid_y, plt, title, top
    mo = (route or {}).get("motion")
    de = (route or {}).get("density")
    n_ = 1 + bool(mo) + bool(de)
    hr = [1.35] + [1.0] * (n_ - 1)
    fig, axs = plt.subplots(n_, 1, figsize=(8.6, 2.5 + 2.1 * n_), sharex=True, gridspec_kw=dict(height_ratios=hr),
                            squeeze=False)
    axs = axs[:, 0]
    fig.subplots_adjust(left=0.1, right=0.86 if mo else 0.97, top=top(fig, 0.8), bottom=0.08 + 0.02 * (3 - n_),
                        hspace=0.18)
    x = np.asarray(prof["x"], float)
    G = np.asarray([np.nan if v is None else v for v in prof["G"]], float)
    ax = axs[0]
    top_ = float(np.nanmax(G)) if np.isfinite(G).any() else 1.0
    ylim = (-0.5, min(G_CAP, top_ + 0.8))
    st = np.asarray(prof["state"])
    for k in sorted(set(st.tolist()) - {0}):
        m = st == k
        ax.fill_between(x, ylim[0], ylim[1], where=m, color=T.series[(k - 1) % len(T.series)], alpha=0.10, lw=0)
    rng_ = prof.get("data_range")
    if rng_:
        for a_, b_ in ((x.min(), rng_[0]), (rng_[1], x.max())):
            if b_ > a_:
                ax.fill_between([a_, b_], ylim[0], ylim[1], color=T.ink3, alpha=0.12, lw=0)
    if prof.get("G_obs"):
        Go = np.asarray([np.nan if v is None else v for v in prof["G_obs"]], float)
        ax.plot(x, Go - np.nanmin(Go), lw=1.1, ls="--", color=T.ink3, label="measured coordinates (no deconvolution)")
    if prof.get("G_sd"):
        sd = np.asarray(prof["G_sd"], float)
        ax.fill_between(x, G - sd, G + sd, color=T.series[0], alpha=0.25, lw=0, label="± 1 sd (bootstrap)")
    ax.plot(x, G, lw=2.0, color=T.series[0], label="free energy, noise deconvolved")
    for f in prof.get("frames") or []:
        gx = float(np.interp(f["x"], x[np.isfinite(G)], G[np.isfinite(G)])) if np.isfinite(G).any() else 0.0
        if f["kind"] == "state":
            ax.plot(f["x"], gx, marker="o", ms=6, color=T.series[(f["state"] - 1) % len(T.series)], ls="none")
            # (above the minimum: below it, the lowest state's number sat on the x axis' ticks)
            ax.text(f["x"], gx + 0.35, str(f["state"]), ha="center", va="bottom", fontsize=11, fontweight="bold",
                    color=T.ink)
        else:
            ax.errorbar([f["x"]], [gx], xerr=[f.get("x_err") or 0.0], marker="v", ms=7, color=T.accent, ls="none",
                        capsize=3)
    ax.set_ylim(*ylim)
    ax.set_ylabel("G / kT")
    ax.set_title("Particle density along the route (as a free energy)")
    grid_y(ax)
    ax.legend(fontsize=7.5, loc="upper center", ncol=3)
    i = 1
    fx = [f["x"] for f in (mo or {}).get("frames") or []]
    if mo:
        a2 = axs[i]
        i += 1
        for j, b in enumerate(mo["bodies"]):
            if b["relative_to"].startswith("the map frame"):
                continue
            nm = ", ".join(c["chain"] for c in b.get("chains") or [])[:28]
            a2.plot(fx, b["angle_deg"], marker="o", ms=4, lw=1.6, color=T.series[j % len(T.series)],
                    label=f"body {b['body']}" + (f" ({nm})" if nm else ""))
        a3 = a2.twinx()
        a3.plot(fx, mo["residues"]["disp_p90_a"], lw=1.2, ls="--", color=T.ink3, marker="s", ms=3,
                label="residues, 90th percentile")
        a3.set_ylabel("displacement (Å)")
        a2.set_ylabel("turn from frame 1 (°)")
        a2.set_title(f"The model's bodies along the route (fitted at {(route or {}).get('frames_res_a') or 0:.0f} Å; "
                     f"lower bounds)")
        grid_y(a2)
        h1, l1 = a2.get_legend_handles_labels()
        h2, l2 = a3.get_legend_handles_labels()
        a2.legend(h1 + h2, l1 + l2, fontsize=7, loc="upper left")
    if de:
        a4 = axs[i]
        vals = [np.asarray(c["values"], float) for c in de["chains"]]
        lo = min(0.0, min(float(v.min()) for v in vals)) - 0.1 if vals else -0.1
        hi = max(1.2, max(float(v.max()) for v in vals) + 0.1) if vals else 1.2
        for a_, b_ in de.get("outside_data") or []:
            a4.fill_between([a_, b_], lo, hi, color=T.ink3, alpha=0.12, lw=0)
        for a_, b_ in de.get("below_zero") or []:
            a4.fill_between([a_, b_], lo, hi, color=T.accent, alpha=0.10, lw=0)
        for j, (c, v) in enumerate(zip(de["chains"], vals)):
            a4.plot(x, v, lw=1.5, color=T.series[j % len(T.series)], label=_chain_label(c["chain"], c["name"], 16))
        a4.plot([x.min(), x.max()], [1.0, 1.0], lw=0.8, color=T.ink3)
        a4.plot([x.min(), x.max()], [0.0, 0.0], lw=0.8, color=T.ink3, ls=":")
        a4.set_ylim(lo, hi)
        a4.set_ylabel("density / typical chain")
        a4.set_title("Chain density in the latent maps (shaded: extrapolated)")
        grid_y(a4)
        a4.legend(fontsize=7, loc="upper left", ncol=2)
    for f in fx:
        for a_ in axs[1:]:
            a_.axvline(f, lw=0.5, color=T.ink3, alpha=0.5)
    axs[-1].set_xlabel((axes[0]["label"] + " (prior sd units)") if prof.get("kind") == "coordinate"
                       else "distance along the route")
    title(fig, "Along the route", title_)
    fig.savefig(path)
    plt.close(fig)
