"""Visible ZH candidate selection from the four Durham jets and their constituents."""

from dataclasses import dataclass
from itertools import combinations
from math import inf

import ROOT


Z_MASS = 91.1876  # GeV
Z_MASS_HALF_WINDOW = 10.0  # GeV
JJ_MASS_HALF_WINDOW = 30.0  # GeV
Z_CHANNELS = {"MuMu": 1, "EE": 2, "JJ": 3}
H_CHANNELS = {
    (13, 15): ("MuTauh", 1),
    (11, 15): ("ETauh", 2),
    (13, 11): ("MuE", 3),
    (15, 15): ("TauhTauh", 4),
    (13, 13): ("MuMu", 5),
    (11, 11): ("EE", 6),
}
TAU_CONE = 0.1  # opening angle in radians
TAU_MAX_MASS = 1.8  # GeV
TAU_MIN_JET_FRACTION = 0.5
P4_COMPONENTS = ("px", "py", "pz", "e", "m")
P4_PREFIXES = (
    "GenZ", "GenH", "GenH_trueTau", "GenH_collinear", "GenMissing", "GenZH_vis", "GenRecoilZ",
    "GenZ_daughter1", "GenZ_daughter2", "GenH_daughter1", "GenH_daughter2",
    "GenH_trueTau_daughter1", "GenH_trueTau_daughter2",
    "TrueMCZ", "TrueMCH", "TrueMCZH", "TrueMCRecoilZ",
    "GenZ_full", "GenH_full", "GenZH_full", "GenRecoilZ_full",
)
COLLINEAR_FIELDS = ("GenH_collinear_nu1_e", "GenH_collinear_nu2_e", "GenH_collinear_residual_p")
VISIBLE_PREFIXES = {
    "GenZ": "GenZ_visible",
    "GenH": "GenH_visible",
    "GenRecoilZ": "GenRecoilZ_visible",
    "GenZH_vis": "GenZH_visible",
    **{f"Gen{boson}_daughter{i}": f"Gen{boson}_visible_daughter{i}"
       for boson in ("Z", "H") for i in (1, 2)},
    **{f"ZBest_{channel}": f"ZBest_{channel}_visible" for channel in Z_CHANNELS},
}


def visible_name(name):
    """Name a visible observable explicitly while retaining its source branch."""
    if name in VISIBLE_PREFIXES:
        return VISIBLE_PREFIXES[name]
    prefix, _, component = name.rpartition("_")
    if prefix in VISIBLE_PREFIXES:
        return f"{VISIBLE_PREFIXES[prefix]}_{component}"
    return name.replace("_vis_", "_visible_").replace("Jet_VisTau", "Jet_VisibleTau")


def book_visible_branch(tree, name, buffer, kind=None):
    """Expose the explicit visible name with the same backing buffer."""
    explicit = visible_name(name)
    if explicit != name:
        if kind is None:
            tree.Branch(explicit, buffer)
        else:
            tree.Branch(explicit, buffer, f"{explicit}/{kind}")


@dataclass
class Candidate:
    p4: ROOT.TLorentzVector
    indices: frozenset
    pdg: int
    jet: int
    tau_id: int = -999


def particle_p4(particle):
    p = particle.getMomentum()
    return ROOT.TLorentzVector(p.x, p.y, p.z, particle.getEnergy())


def p4_values(p4):
    return p4.Px(), p4.Py(), p4.Pz(), p4.E(), p4.M()


def jet_tau(jet_index, jet_p4, indices, visible, tau_reco, identity):
    if jet_p4.E() <= 0:
        return None
    seeds = [i for i in indices if abs(visible[i].getPDG()) == 211]
    if not seeds:
        return None
    seed = max(seeds, key=lambda i: visible[i].getEnergy())
    axis = particle_p4(visible[seed]).Vect()
    if axis.Mag2() == 0:
        return None
    # Pass the already selected cone to the common tau ID, using the
    # opening angle to define the cone across the phi boundary.
    cone = [visible[i] for i in indices if i != seed
            and axis.Angle(particle_p4(visible[i]).Vect()) <= TAU_CONE]
    p4, tau_id, charge, _, _, constituents = tau_reco(visible[seed], cone, DRCone=inf)
    if tau_id < 0 or p4.M() > TAU_MAX_MASS or p4.E() <= TAU_MIN_JET_FRACTION * jet_p4.E():
        return None
    core = frozenset(identity[particle.getObjectID().index] for particle in constituents.values())
    return Candidate(p4, core, -15 if charge > 0 else 15, jet_index, tau_id)


def select_candidates(jets, lepton_ids, visible, tau_reco, jj_window):
    leptons = {13: [], 11: []}
    taus = []
    hadronic_jets = []
    identity = {particle.getObjectID().index: index for index, particle in visible.items()}
    for jet_index, ((jet_p4, indices), (_, lepton_id)) in enumerate(zip(jets, lepton_ids)):
        for index in indices:
            part = visible[index]
            pdg = part.getPDG()
            if abs(pdg) in leptons:
                leptons[abs(pdg)].append(Candidate(particle_p4(part), frozenset((index,)), pdg, jet_index))
        tau = jet_tau(jet_index, jet_p4, indices, visible, tau_reco, identity)
        taus.append(tau)
        if lepton_id["id"] == 0 and tau is None:
            hadronic_jets.append(Candidate(jet_p4, frozenset(indices), 0, jet_index))

    best, channel, z_pair, h_pair = select_zh_pairs(leptons, taus, hadronic_jets, jj_window)
    return best, channel, z_pair, h_pair, taus, (len(leptons[13]), len(leptons[11]))


def best_z_pair(objects):
    """Choose the opposite-sign pair (or two neutral jets) nearest the Z mass."""
    return min(
        ((a, b) for a, b in combinations(objects, 2) if a.pdg == -b.pdg),
        key=lambda pair: abs((pair[0].p4 + pair[1].p4).M() - Z_MASS),
        default=None,
    )


def select_z_pair(leptons, taus, hadronic_jets, jj_window, *, include_tautau=False):
    """Choose the visible Z hypothesis nearest the Z mass."""
    best = {}
    distances = {}
    passing = []
    channels = [
        ("MuMu", leptons[13], Z_MASS_HALF_WINDOW),
        ("EE", leptons[11], Z_MASS_HALF_WINDOW),
        ("JJ", hadronic_jets, jj_window),
    ]
    if include_tautau:
        # The visible mass can be far below mZ because both tau decays
        # carry off neutrinos. Compare it without a separate mass window.
        channels.append(("TauTau", taus, inf))
    for channel, objects, mass_window in channels:
        pair = best_z_pair(objects)
        if pair is None:
            continue
        mass = (pair[0].p4 + pair[1].p4).M()
        best[channel] = mass
        distances[channel] = abs(mass - Z_MASS)
        if distances[channel] <= mass_window:
            passing.append((channel, pair))

    channel, z_pair = min(passing, key=lambda entry: distances[entry[0]], default=(None, ()))
    if z_pair and channel != "JJ" and z_pair[0].pdg < 0:
        z_pair = z_pair[::-1]
    return best, channel, z_pair


def select_zh_pairs(leptons, taus, hadronic_jets, jj_window, *, include_tautau=False):
    """Select the Z and remaining Higgs pair from the supplied object collections."""
    best, channel, z_pair = select_z_pair(leptons, taus, hadronic_jets, jj_window, include_tautau=include_tautau)
    h_pair = ()
    if z_pair:
        h_pair = select_h_pair(leptons, taus, z_pair[0].indices | z_pair[1].indices)
    return best, channel, z_pair, h_pair


def select_h_pair(leptons, taus, used):
    """Find the highest-momentum pair of remaining, disjoint Higgs daughters."""
    remaining = [obj for obj in (*leptons[13], *leptons[11], *taus)
                 if obj is not None and not (obj.indices & used)]
    return max(
        ((a, b) for a, b in combinations(remaining, 2) if not (a.indices & b.indices)),
        key=lambda pair: pair[0].p4.P() + pair[1].p4.P(), default=(),
    )
