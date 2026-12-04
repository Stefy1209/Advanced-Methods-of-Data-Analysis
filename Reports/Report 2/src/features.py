"""Tabel la nivel de jet pentru detecția de anomalii.

Fiecare rând este un jet (două jeturi pe eveniment), cu cele 10 variabile ale
vertexului secundar folosite ca intrări de BDT-urile tagger-ului LHCb
(JINST 10 (2015) P06013, Sec. 3.1), plus variabile de context folosite doar la
interpretare (scorurile BDT, cinematica jetului, pile-up).
"""

import awkward as ak
import numpy as np
import pandas as pd
import uproot

# Cele 10 intrări ale BDT-urilor, în ordinea din JINST 10 (2015) P06013, Sec. 3.1
SV_FEATURES = [
    "m",          # (1) masa SV
    "mCor",       # (2) masa corectată
    "fdrMin",     # (3) distanța de zbor transversală a SV-ului cu 2 trasee cel mai apropiat de PV
    "ptSvrJet",   # (4) pT(SV) / pT(jet)
    "drSvrJet",   # (5) ΔR între direcția de zbor a SV-ului și axa jetului
    "nTrk",       # (6) numărul de trasee din SV
    "nTrkJet",    # (7) numărul de trasee SV cu ΔR < 0.5 față de axa jetului
    "absQSum",    # (8) |sarcina netă| a traseelor SV
    "fdChi2",     # (9) χ² al distanței de zbor
    "ipChi2Sum",  # (10) Σ χ²_IP al traseelor SV
]

# Variabile folosite doar la interpretare, nu ca intrări
CONTEXT_SV = ["bdt0", "bdt1", "tau", "z", "pt"]
CONTEXT_JET = ["PT", "Eta", "NTrk", "PU_NPVs"]

MEV_TO_GEV = {"m", "mCor", "pt", "PT"}


def load_jets(path, polarity, entry_stop=None):
    """Întoarce un DataFrame cu un rând per jet."""
    tree = uproot.open(path)["dijets/DecayTree"]
    sv = SV_FEATURES + CONTEXT_SV
    branches = ["runNumber", "eventNumber"]
    for j in ("CELLjet", "CELLjet_0"):
        branches += [f"{j}_BDTTag_{v}" for v in sv] + [f"{j}_{v}" for v in CONTEXT_JET]
    arr = tree.arrays(branches, entry_stop=entry_stop)

    def col(name):
        c = arr[name]
        if c.ndim > 1:  # ramuri SV: exact un SV per jet în acest set de date
            c = ak.firsts(c)
        return ak.to_numpy(c).astype(float)

    frames = []
    for idx, j in enumerate(("CELLjet", "CELLjet_0")):
        d = {"run": ak.to_numpy(arr["runNumber"]).astype(np.int64),
             "event": ak.to_numpy(arr["eventNumber"]).astype(np.int64),
             "jet": idx}
        d.update({v: col(f"{j}_BDTTag_{v}") for v in sv})
        d.update({f"jet_{v}": col(f"{j}_{v}") for v in CONTEXT_JET})
        frames.append(pd.DataFrame(d))
    df = pd.concat(frames, ignore_index=True)

    for c in ("m", "mCor", "pt"):
        df[c] /= 1000.0
    df["jet_PT"] /= 1000.0
    df["polarity"] = polarity
    # identificator unic al evenimentului (pentru împărțirea pe evenimente)
    df["event_id"] = df["run"] * 10**10 + df["event"]
    return df


def split_by_event(df, fractions=(0.6, 0.1, 0.3), stratify=None, seed=0):
    """Împarte pe evenimente: ambele jeturi ale unui eveniment ajung în aceeași parte.

    `fractions` dă fracția de evenimente din fiecare parte. Cu `stratify` (numele unei
    coloane, ex. "polarity"), împărțirea se face separat pentru fiecare valoare a coloanei,
    deci fiecare parte păstrează proporțiile din setul complet.
    """
    if not np.isclose(sum(fractions), 1.0):
        raise ValueError("fracțiile trebuie să însumeze 1")
    rng = np.random.default_rng(seed)
    groups = [df] if stratify is None else [g for _, g in df.groupby(stratify, sort=True)]
    part_of_event = {}
    for g in groups:
        events = rng.permutation(g["event_id"].unique())
        bounds = np.round(np.cumsum(fractions) * len(events)).astype(int)
        for k, chunk in enumerate(np.split(events, bounds[:-1])):
            part_of_event.update(dict.fromkeys(chunk.tolist(), k))
    part = df["event_id"].map(part_of_event).to_numpy()
    return tuple(df[part == k].reset_index(drop=True) for k in range(len(fractions)))
