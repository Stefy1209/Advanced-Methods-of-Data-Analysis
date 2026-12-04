"""Încărcare și vizualizare pentru SV Tagged DiJet Ntuples (LHCb Open Data, 2015).

Toate impulsurile/masele din ntuple sunt în MeV; aici sunt convertite în GeV.
"""

from pathlib import Path

import awkward as ak
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import uproot

# ---------------------------------------------------------------- stil ------
# Paletă categorială validată (CVD-safe): slot 1 = albastru, slot 2 = portocaliu.
COLORS = {"Magnet Down": "#257de0", "Magnet Up": "#f47230"}
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SEQ_CMAP = "Blues"
DIV_CMAP = plt.matplotlib.colors.LinearSegmentedColormap.from_list(
    "div", ["#1757ac", "#84b9f3", "#efefef", "#f4a3a3", "#b8292a"]
)

plt.rcParams.update({
    "figure.dpi": 110,
    "savefig.dpi": 150,
    "savefig.bbox": "tight",
    "font.family": "sans-serif",
    "font.size": 10,
    "axes.edgecolor": AXIS,
    "axes.labelcolor": INK2,
    "axes.titlecolor": INK,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "legend.frameon": False,
    "lines.linewidth": 2,
})

# ------------------------------------------------------------ încărcare -----
JET_VARS = ["PT", "Eta", "Phi", "NTrk", "JetWidth", "CPF", "N90", "MTF"]
SV_VARS = ["m", "mCor", "nTrk", "fdChi2", "ipChi2Sum", "bdt0", "bdt1", "tau", "pt", "z", "drSvrJet"]
EVT_VARS = ["H_10_M", "H_10_PT", "runNumber", "eventNumber", "Polarity", "nCandidate"]


def load(path, polarity, entry_stop=None):
    """Citește ramurile relevante într-un DataFrame cu jeturile ordonate după pT."""
    tree = uproot.open(path)["dijets/DecayTree"]
    branches = list(EVT_VARS)
    for j in ("CELLjet", "CELLjet_0"):
        branches += [f"{j}_{v}" for v in JET_VARS]
        branches += [f"{j}_BDTTag_{v}" for v in SV_VARS]
    arr = tree.arrays(branches, entry_stop=entry_stop)

    raw = {}
    for b in branches:
        col = arr[b]
        if col.ndim > 1:  # ramuri SV jagged: un singur SV per jet (NbTag == 1)
            col = ak.fill_none(ak.firsts(col), np.nan)
        raw[b] = ak.to_numpy(col).astype(float)

    df = pd.DataFrame({
        "M_jj": raw["H_10_M"], "PT_jj": raw["H_10_PT"],
        "run": raw["runNumber"].astype(int), "event": raw["eventNumber"].astype(np.int64),
        "nCandidate": raw["nCandidate"].astype(int),
    })
    # j1 = jetul cu pT mai mare (leading), j2 = subleading
    lead = raw["CELLjet_PT"] >= raw["CELLjet_0_PT"]
    for v in JET_VARS + [f"BDTTag_{s}" for s in SV_VARS]:
        a, b = raw[f"CELLjet_{v}"], raw[f"CELLjet_0_{v}"]
        name = v.replace("BDTTag_", "sv_")
        df[f"j1_{name}"] = np.where(lead, a, b)
        df[f"j2_{name}"] = np.where(lead, b, a)

    gev_cols = ["M_jj", "PT_jj"] + [f"{j}_{v}" for j in ("j1", "j2")
                                     for v in ("PT", "sv_m", "sv_mCor", "sv_pt")]
    df[gev_cols] = df[gev_cols] / 1000.0  # MeV -> GeV

    dphi = df["j1_Phi"] - df["j2_Phi"]
    df["dPhi"] = np.abs((dphi + np.pi) % (2 * np.pi) - np.pi)
    df["dEta"] = np.abs(df["j1_Eta"] - df["j2_Eta"])
    df["polarity"] = polarity
    return df


# ------------------------------------------------------------ grafice -------
def _hist(ax, df, col, bins, logy=False, density=True, label=None, xlabel=None):
    for pol, g in df.groupby("polarity"):
        v = g[col].to_numpy()
        v = v[np.isfinite(v)]
        ax.hist(v, bins=bins, histtype="step", density=density, linewidth=2,
                color=COLORS[pol], label=f"{pol} (N={len(v):,})")
    if logy:
        ax.set_yscale("log")
    ax.set_xlabel(xlabel or col)
    ax.set_ylabel("normalised density" if density else "candidates / bin")
    if label:
        ax.set_title(label)


def _legend(fig, axes):
    h, l = axes.flat[0].get_legend_handles_labels()
    l = [s.split(" (")[0] for s in l]
    fig.legend(h, l, loc="upper right", ncol=2, frameon=False)


def plot_dijet(df, save=None):
    """Masa invariantă și pT-ul sistemului dijet, Δφ și Δη între jeturi."""
    fig, ax = plt.subplots(2, 2, figsize=(11, 7.5))
    _hist(ax[0, 0], df, "M_jj", np.linspace(0, 250, 101), logy=True,
          label="Dijet invariant mass", xlabel=r"$m_{jj}$ [GeV]")
    _hist(ax[0, 1], df, "PT_jj", np.linspace(0, 100, 101), logy=True,
          label="Dijet system pT", xlabel=r"$p_{T}^{jj}$ [GeV]")
    _hist(ax[1, 0], df, "dPhi", np.linspace(0, np.pi, 64),
          label="Azimuthal separation (back-to-back at π)", xlabel=r"$|\Delta\phi_{jj}|$ [rad]")
    _hist(ax[1, 1], df, "dEta", np.linspace(0, 3, 61),
          label="Pseudorapidity separation", xlabel=r"$|\Delta\eta_{jj}|$")
    _legend(fig, ax)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    if save:
        fig.savefig(save)
    return fig


def plot_jets(df, save=None):
    """Cinematica și structura jeturilor: leading (linie plină) vs subleading (punctat)."""
    specs = [
        ("PT", np.linspace(20, 120, 101), True, r"$p_T$ [GeV]", "Jet pT"),
        ("Eta", np.linspace(1.5, 5, 71), False, r"$\eta$", "Pseudorapidity (LHCb acceptance)"),
        ("Phi", np.linspace(-np.pi, np.pi, 64), False, r"$\phi$ [rad]", "Azimuthal angle"),
        ("NTrk", np.arange(0.5, 26.5, 1), False, "number of tracks", "Track multiplicity"),
        ("JetWidth", np.linspace(0, 0.4, 81), False, "jet width", "Jet width"),
        ("CPF", np.linspace(0, 1, 51), False, "charged pT fraction", "Charged pT fraction (CPF)"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.5))
    for ax, (v, bins, logy, xl, title) in zip(axes.flat, specs):
        for pol, g in df.groupby("polarity"):
            for jet, ls in (("j1", "-"), ("j2", ":")):
                ax.hist(g[f"{jet}_{v}"], bins=bins, histtype="step", density=True,
                        color=COLORS[pol], linestyle=ls, linewidth=2,
                        label=f"{pol} – {'leading' if jet == 'j1' else 'subleading'}")
        if logy:
            ax.set_yscale("log")
        ax.set_xlabel(xl)
        ax.set_ylabel("normalised density")
        ax.set_title(title)
    h, l = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper right", ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    if save:
        fig.savefig(save)
    return fig


def plot_sv(df, save=None):
    """Proprietățile vertexului secundar (SV) folosite de b-tagger, ambele jeturi combinate."""
    both = pd.concat([
        df[[c for c in df.columns if c.startswith(p + "_sv_")] + ["polarity"]]
        .rename(columns=lambda c: c.replace(p + "_sv_", ""))
        for p in ("j1", "j2")
    ])
    specs = [
        ("m", np.linspace(0, 10, 101), False, r"$m_{SV}$ [GeV]", "SV mass"),
        ("mCor", np.linspace(0, 15, 101), False, r"$m_{cor}$ [GeV]", "SV corrected mass"),
        ("nTrk", np.arange(1.5, 12.5, 1), False, "tracks in SV", "Tracks in SV"),
        ("fdChi2", np.logspace(1, 5, 81), True, r"$\chi^2_{FD}$", "Flight-distance significance (FD χ²)"),
        ("tau", np.linspace(0, 1.5, 76), True, r"$\tau$ = FD / p [mm/GeV]", "SV flight distance / momentum"),
        ("pt", np.linspace(0, 60, 121), False, r"$p_T^{SV}$ [GeV]", "pT SV"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.5))
    for ax, (v, bins, logx, xl, title) in zip(axes.flat, specs):
        _hist(ax, both, v, bins, label=title, xlabel=xl)
        if logx:
            ax.set_xscale("log") if v == "fdChi2" else ax.set_yscale("log")
    _legend(fig, axes)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    if save:
        fig.savefig(save)
    return fig


def plot_bdt(df, save=None):
    """Planul BDT: bdt0 (b,c vs light) × bdt1 (b vs c), histogramă 2D pentru ambele jeturi."""
    x = np.concatenate([df["j1_sv_bdt0"], df["j2_sv_bdt0"]])
    y = np.concatenate([df["j1_sv_bdt1"], df["j2_sv_bdt1"]])
    ok = np.isfinite(x) & np.isfinite(y)
    fig, ax = plt.subplots(figsize=(6.8, 5.6))
    h = ax.hist2d(x[ok], y[ok], bins=100, cmap=SEQ_CMAP, norm=plt.matplotlib.colors.LogNorm(), cmin=1)
    fig.colorbar(h[3], ax=ax, label="SV / bin")
    ax.set_xlabel("BDT0 (heavy flavour vs light)")
    ax.set_ylabel("BDT1 (b vs c)")
    ax.set_title("BDT plane of the b-tagger (all jets)")
    ax.grid(False)
    fig.tight_layout()
    if save:
        fig.savefig(save)
    return fig


def plot_corr(df, save=None):
    """Matricea de corelație Pearson pentru variabilele jetului leading și ale dijetului."""
    cols = ["M_jj", "PT_jj", "dPhi", "dEta"] + [f"j1_{v}" for v in JET_VARS if v != "Phi"] \
        + [f"j1_sv_{v}" for v in ("m", "mCor", "nTrk", "fdChi2", "bdt0", "bdt1", "tau", "pt")]
    c = df[cols].corr()
    fig, ax = plt.subplots(figsize=(10, 8.5))
    im = ax.imshow(c, cmap=DIV_CMAP, vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)), cols, rotation=60, ha="right")
    ax.set_yticks(range(len(cols)), cols)
    for i in range(len(cols)):
        for j in range(len(cols)):
            if abs(c.iat[i, j]) >= 0.3 and i != j:
                ax.text(j, i, f"{c.iat[i, j]:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if abs(c.iat[i, j]) > 0.7 else INK)
    ax.grid(False)
    ax.spines[:].set_visible(False)
    fig.colorbar(im, ax=ax, shrink=0.8, label="Pearson correlation")
    ax.set_title("Correlations between variables (leading jet, |r| ≥ 0.3 labelled)")
    fig.tight_layout()
    if save:
        fig.savefig(save)
    return fig


def plot_runs(df, save=None):
    """Numărul de candidați pe run, colorat după polaritatea magnetului."""
    counts = df.groupby(["run", "polarity"]).size().reset_index(name="n").sort_values("run")
    fig, ax = plt.subplots(figsize=(12, 3.8))
    x = np.arange(len(counts))
    ax.bar(x, counts["n"], width=0.85, color=counts["polarity"].map(COLORS))
    handles = [plt.matplotlib.patches.Patch(color=c, label=p) for p, c in COLORS.items()]
    ax.set_xticks(x[:: max(1, len(x) // 20)], counts["run"].iloc[:: max(1, len(x) // 20)], rotation=45)
    ax.set_xlabel("run")
    ax.set_ylabel("candidates")
    ax.set_title("Dijet candidates per run (2015)")
    ax.grid(axis="x", visible=False)
    ax.legend(handles=handles, loc="upper left")
    fig.tight_layout()
    if save:
        fig.savefig(save)
    return fig
