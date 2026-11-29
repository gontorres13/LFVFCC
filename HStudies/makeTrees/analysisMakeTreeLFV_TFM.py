#!/usr/bin/env python3
"""Build the HLFV teaching tree, with one row per input event.

Run this script on EDM4hep input with -f INPUT.root -o TREE.root. Use
../makePlots/plotLFVHistos_TFM.py -f TREE.root -o PLOT_DIR to make plots.
CutFlow counts events read and tree rows written. Every event read gets
a row, including events with no jets or no boson candidate.

Object and candidate selection, in order

1. Start from generator-status-1 visible particles, excluding neutrinos
   and particles created in simulation. Cluster them into four exclusive
   Durham jets when there are at least four inputs. Save jets with
   P >= 2 GeV in descending energy order.
2. Read tau four-vectors, charges, IDs and constituents from
   findAllGenTaus. Hadronic taus exclude the e and mu decay IDs (-11 and
   -13). Keep hadronic taus with or without a jet match. Tau_JetAngle
   gives the opening angle to the nearest saved jet, or -999 if the
   angle is unavailable. Tau_JetIndex points to that jet when the angle
   passes the cut (0.4 rad by default) and is -1 otherwise.
   nTaus and nTauh both count all saved hadronic taus. Tau_GenPi0TauID
   stores the helper's ID.
3. Fill the jet labels. Jet_ID is 11 or 13 if an electron or muon
   carries more than half the jet energy. Otherwise it is 15 on a
   hadronic tau's nearest matched jet, and 0 (Hadronic) on other jets.
   Jet_TauOverlap is 1 on every jet inside a hadronic tau cone, so a
   single tau can flag more than one jet. Jet_TauConstituentOverlap
   independently flags any jet containing a visible particle from a
   hadronic tau's helper constituents or their stable descendants,
   including contributions from taus that fail the angle match.
4. Save all visible status-1 electrons and muons. Choose the visible Z
   pair closest to the nominal Z mass among opposite-sign muons,
   electrons or saved hadronic taus, and pairs of jets with Jet_ID == 0
   and Jet_TauOverlap == 0. The e/mu channels use a 10 GeV mass window.
   The dijet mass window is optional. The constituent flag is for
   comparison. selectedZChannel is 0 for no candidate, 1 for mu mu,
   2 for ee, 3 for hadronic tau pairs and 4 for dijets.
5. Build the Higgs from an opposite-sign muon and visible tau leg.
   A leptonic tau leg uses its saved electron or muon daughter. Among
   eligible pairs, choose the largest sum of muon and visible tau
   momenta. A saved object can serve as a daughter of only one boson.
   Distinct objects can share particles, for example a Higgs muon inside
   a Z jet. If both candidates need the same object, keep the Higgs on
   its own when one can be formed. selectedHChannel is 0 for no candidate,
   1 for mu + hadronic tau, 3 for mu + tau(e nu nu), and 5 for mu + tau(mu nu nu).
6. Attach the generator record. TrueZ and TrueH store the final Z and
   Higgs copies and their recorded masses. TrueZ_decayPDG is the absolute
   PDG ID of the Z decay fermion pair. TrueZ_isHadronic is 1 for IDs 1–6.
   Jet_Flavour gives the signed generator Z-quark PDG ID on jets assigned
   to the Z quarks. Other jets use the signed e/mu/tau tag, or 0 if
   there is no tag. The recoil four-vectors use the nominal 240 GeV beams.

Reading the daughters

For either boson and daughter number, check GenZ_Daughter1_PDGId (or
the corresponding GenH or Daughter2 branch) and use its absolute value
to pick the collection: 11 → Electron_*, 13 → Muon_*, 15 → Tau_*,
0 → Jet_*. Then read that collection at the zero-based ObjectIndex.
For example, PDGId == -13 and ObjectIndex == 1 means the second muon,
so Muon_P[1], Muon_Theta[1], Muon_Phi[1] and Muon_E[1] give its kinematics.
The PDG sign identifies the particle or antiparticle. JetIndex separately
points into Jet_*: it is the same as ObjectIndex for a jet daughter,
the containing jet for an electron or muon, and Tau_JetIndex for a
hadronic tau. A valid tau or lepton daughter can have JetIndex == -1
and still be read using its ObjectIndex. An absent daughter has
PDGId == -999 and both indices == -1.
Check the indices before indexing, especially in Python where -1 selects
the last entry.

Collections use parallel vectors, momenta and energies are in GeV and
angles are in radians. Theta is measured from +z and phi is the azimuth.
Missing scalar kinematics are -999.
"""

import argparse
from array import array
from dataclasses import dataclass
from itertools import islice, permutations
import math
from pathlib import Path
import shutil
import subprocess
import sys

import ROOT
from podio import root_io

from gen_truth import find_zh, gen_daughters, particle_key
from higgs_collinear import fit_collinear
from zh_candidates import (
    Candidate, particle_p4, select_z_pair,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "ZStudies" / "makeTrees"))
from reco.tauReco import findAllGenTaus


NEUTRINOS = (12, 14, 16)
N_DURHAM_JETS = 4
JET_MIN_P = 2.0  # GeV
TAU_JET_MAX_ANGLE = 0.4  # radians
OBJECT_COUNTS = {
    "Muon": "nMuons", "Electron": "nElectrons", "Tau": "nTaus", "Jet": "nJets", "Quark": "nQuarks",
}
OBJECT_KINEMATICS = ("Charge", "P", "Theta", "Phi", "E", "Mass")
OBJECT_IDS = {
    "Tau": ("GenPi0TauID", "JetIndex"),
    "Jet": ("ID", "Flavour", "TauOverlap", "TauConstituentOverlap"),
    "Quark": ("ID",),
}
DAUGHTER_FIELDS = {f"Gen{boson}_Daughter{i}_{field}": missing
                   for boson in ("Z", "H") for i in (1, 2)
                   for field, missing in (("ObjectIndex", -1), ("JetIndex", -1), ("PDGId", -999))}
BOSON_PREFIXES = ("TrueZ", "TrueH", "GenZ_visible", "GenH_visible")
P4_COMPONENTS = ("Px", "Py", "Pz", "E", "Mass")
TFM_Z_CHANNELS = {"MuMu": 1, "EE": 2, "TauTau": 3, "JJ": 4}
H_TAU_CHANNELS = {-11: 3, -13: 5}


@dataclass
class GenTau:
    p4: ROOT.TLorentzVector
    tau_id: int
    charge: float
    constituents: dict
    jet: int = -1
    jet_angle: float = -999.0

    @property
    def pdg(self):
        return -15 if self.charge > 0 else 15


def load_fastjet():
    """Load the FastJet C++ library provided by the Key4hep environment."""
    config = shutil.which("fastjet-config")
    if config is None:
        raise RuntimeError("Source the HStudies Key4hep setup to get fastjet-config.")
    prefix = Path(subprocess.check_output([config, "--prefix"], text=True).strip())
    if ROOT.gSystem.Load(str(prefix / "lib" / "libfastjet.so")) < 0:
        raise RuntimeError(f"Could not load FastJet from {prefix}")
    ROOT.gInterpreter.AddIncludePath(str(prefix / "include"))
    if not ROOT.gInterpreter.Declare("#include <fastjet/ClusterSequence.hh>"):
        raise RuntimeError(f"Could not load the FastJet headers from {prefix}")
    return ROOT.fastjet


def visible_particles(particles):
    return {i: p for i, p in enumerate(particles) if p.getGeneratorStatus() == 1
            and not p.isCreatedInSimulation() and abs(p.getPDG()) not in NEUTRINOS}


def cluster_four_jets(visible, fastjet, definition):
    """Run Durham on visible status-1 particles, keeping their input indices."""
    if len(visible) < N_DURHAM_JETS:
        return []
    inputs = ROOT.std.vector("fastjet::PseudoJet")()
    for i, particle in visible.items():
        p = particle.getMomentum()
        jet_input = fastjet.PseudoJet(p.x, p.y, p.z, particle.getEnergy())
        jet_input.set_user_index(i)
        inputs.push_back(jet_input)
    sequence = fastjet.ClusterSequence(inputs, definition)
    jets = sorted(sequence.exclusive_jets(N_DURHAM_JETS), key=lambda jet: jet.E(), reverse=True)
    return [(ROOT.TLorentzVector(jet.px(), jet.py(), jet.pz(), jet.E()),
             [particle.user_index() for particle in jet.constituents()]) for jet in jets]


def jet_lepton_pdg(p4, indices, visible):
    """A lepton tags a jet when it carries more than half the jet energy."""
    leptons = [visible[i] for i in indices if abs(visible[i].getPDG()) in (11, 13)]
    leading = max(leptons, key=lambda p: (p.getEnergy(), -abs(p.getPDG())), default=None)
    return leading.getPDG() if leading is not None and leading.getEnergy() > 0.5 * p4.E() else 0


def visible_input_indices(particles, visible_indices):
    """Find the stable visible jet inputs among these particles and their descendants."""
    indices = set()
    seen = set()
    pending = list(particles)
    while pending:
        particle = pending.pop()
        key = particle_key(particle)
        if key in seen:
            continue
        seen.add(key)
        if key in visible_indices:
            indices.add(visible_indices[key])
        pending.extend(gen_daughters(particle))
    return indices


def truth_references(particles, visible_indices):
    """Read the generator labels after the TFM candidates are chosen."""
    higgs, z, _ = find_zh(particles)
    fermions = (1, 2, 3, 4, 5, 6, 11, 12, 13, 14, 15, 16)
    z_daughters = gen_daughters(z) if z is not None else []
    h_daughters = gen_daughters(higgs) if higgs is not None else []
    daughters = [p for p in z_daughters if abs(p.getPDG()) in fermions]
    decay_pdg = abs(daughters[0].getPDG()) if len(daughters) == 2 and daughters[0].getPDG() == -daughters[1].getPDG() else 0
    quarks = daughters if 1 <= decay_pdg <= 6 else []
    z_inputs = visible_input_indices(z_daughters, visible_indices) - visible_input_indices(h_daughters, visible_indices)
    return higgs, z, decay_pdg, quarks, z_inputs


def match_z_quarks(jets, visible, quarks, z_inputs):
    """Label the highest-Z-energy jets by their opening angles to the Z quarks."""
    flavour = [0] * len(jets)
    references = [(particle_p4(q).Vect(), q.getPDG()) for q in quarks]
    references = [(axis, pdg) for axis, pdg in references if axis.Mag2() > 0]
    energy = {j: sum(visible[i].getEnergy() for i in indices if i in z_inputs)
              for j, (p4, indices) in enumerate(jets) if p4.P() > 0}
    eligible = sorted((j for j in energy if energy[j] > 0), key=energy.__getitem__, reverse=True)
    selected = eligible[:len(references)]
    assignment = min(permutations(references, len(selected)),
                     key=lambda refs: sum(jets[j][0].Vect().Angle(axis)
                                          for j, (axis, _) in zip(selected, refs)))
    for j, (_, pdg) in zip(selected, assignment):
        flavour[j] = pdg
    return flavour


def book_tree():
    """ROOT fills each branch from its buffer when tree.Fill() is called."""
    tree = ROOT.TTree("outtree", "Compact HStudies teaching tree")
    integers = {
        name: array("i", [0]) for name in (
            *OBJECT_COUNTS.values(), "nTauh", "TrueZ_isHadronic", "TrueZ_decayPDG", "selectedZChannel", "selectedHChannel",
            *DAUGHTER_FIELDS,
        )
    }
    floats = {
        name: array("f", [-999.0]) for name in (
            *(f"{prefix}_{component}" for prefix in BOSON_PREFIXES for component in P4_COMPONENTS),
            "GenH_CollinearMass",
            *(f"NeutrinoSum_{component}" for component in P4_COMPONENTS),
            "NeutrinoSum_Pt",
            *(f"{prefix}_{component}" for prefix in ("TrueRecoilZ", "GenRecoilZ_visible") for component in P4_COMPONENTS),
        )
    }
    for kind, fields in (("I", integers), ("F", floats)):
        for name, buffer in fields.items():
            tree.Branch(name, buffer, f"{name}/{kind}")

    vectors = {}
    for prefix in OBJECT_COUNTS:
        kinematics = (*OBJECT_KINEMATICS, "JetAngle") if prefix == "Tau" else OBJECT_KINEMATICS
        for kind, fields in (("float", kinematics), ("int", OBJECT_IDS.get(prefix, ()))):
            for field in fields:
                name = f"{prefix}_{field}"
                vectors[name] = ROOT.std.vector(kind)()
                tree.Branch(name, vectors[name])
    return tree, integers, floats, vectors


def store_p4(floats, prefix, p4, *, recorded_mass=None):
    """Keep the particle-record mass when supplied. Infer candidate masses from their four-vectors."""
    mass = p4.M() if recorded_mass is None else recorded_mass
    values = (p4.Px(), p4.Py(), p4.Pz(), p4.E(), mass)
    for field, value in zip(P4_COMPONENTS, values):
        floats[f"{prefix}_{field}"][0] = value


def store_daughters(integers, boson, daughters, collections):
    """Save each daughter's signed PDG ID and its object and jet indices."""
    for i, daughter in enumerate(daughters, 1):
        prefix = f"Gen{boson}_Daughter{i}"
        objects = collections[abs(daughter.pdg)]
        integers[f"{prefix}_ObjectIndex"][0] = next(j for j, obj in enumerate(objects) if obj is daughter)
        integers[f"{prefix}_JetIndex"][0] = daughter.jet
        integers[f"{prefix}_PDGId"][0] = daughter.pdg


def append_object(counts, vectors, prefix, p4, charge, *, mass=None, **extra):
    """Append one object to the parallel vectors and increment its count."""
    # P, theta and phi are another way to give the three momentum components.
    # For example, p_x = P sin(theta) cos(phi).
    values = (charge, p4.P(), p4.Theta(), p4.Phi(), p4.E(), p4.M() if mass is None else mass)
    for field, value in zip(OBJECT_KINEMATICS, values):
        vectors[f"{prefix}_{field}"].push_back(value)
    for field, value in extra.items():
        vectors[f"{prefix}_{field}"].push_back(value)
    counts[OBJECT_COUNTS[prefix]][0] += 1


def sum_p4(particles):
    total = ROOT.TLorentzVector()
    for particle in particles:
        total += particle_p4(particle)
    return total


def generator_taus(particles):
    """Read valid visible tau records from the common generator helper."""
    return [GenTau(p4, tau_id, charge, constituents)
            for p4, tau_id, charge, _, _, _, constituents, _ in findAllGenTaus(particles, False).values()
            if tau_id != -999 and p4.E() > 0]


def associate_taus(taus, jets, max_angle):
    """Match each tau to its closest jet and flag all jets inside the tau cones."""
    axes = [p4.Vect() for p4, _ in jets]
    overlap = [False] * len(jets)
    for tau in taus:
        direction = tau.p4.Vect()
        if not axes or direction.Mag2() == 0:
            continue
        angles = [direction.Angle(axis) for axis in axes]
        nearest = min(range(len(angles)), key=angles.__getitem__)
        tau.jet_angle = angles[nearest]
        if tau.jet_angle < max_angle:
            tau.jet = nearest
        overlap = [previous or angle < max_angle for previous, angle in zip(overlap, angles)]
    return overlap


def visible_tau_legs(taus, leptons_by_key):
    """Use saved status-1 lepton daughters for leptonic tau decays."""
    legs = []
    for tau in taus:
        if tau.tau_id in H_TAU_CHANNELS:
            compatible = (lepton for part in tau.constituents.values()
                          if (lepton := leptons_by_key.get(particle_key(part))) is not None
                          and abs(lepton.pdg) == -tau.tau_id and lepton.pdg * tau.pdg > 0)
            daughter = max(compatible, key=lambda lepton: lepton.p4.P(), default=None)
        else:
            daughter = tau
        if daughter is not None:
            legs.append((tau, daughter))
    return legs


def choose_higgs_pair(muons, tau_legs, z_pair):
    """Find an opposite-sign pair of saved objects distinct from the Z daughters."""
    used_objects = {id(daughter) for daughter in z_pair}
    decay_muons = {id(daughter) for tau, daughter in tau_legs if tau.tau_id == -13}
    excluded_muons = used_objects | decay_muons
    remaining_muons = [muon for muon in muons if id(muon) not in excluded_muons]
    remaining_legs = [(tau, daughter) for tau, daughter in tau_legs if id(daughter) not in used_objects]
    pairs = ((muon, daughter, tau) for muon in remaining_muons for tau, daughter in remaining_legs
             if muon.pdg * tau.pdg < 0)
    return max(pairs, key=lambda pair: pair[0].p4.P() + pair[2].p4.P(), default=())


def book_cutflow():
    cutflow = ROOT.TH1F("CutFlow", "Event counts;;Events", 2, 0.5, 2.5)
    cutflow.GetXaxis().SetBinLabel(1, "Input events read")
    cutflow.GetXaxis().SetBinLabel(2, "Tree rows written")
    return cutflow


def analyze(reader, collection, output, fastjet, max_events, jj_window, tau_jet_max_angle):
    output.cd()
    tree, integers, floats, vectors = book_tree()
    cutflow = book_cutflow()
    definition = fastjet.JetDefinition(fastjet.ee_kt_algorithm)
    nominal = ROOT.TLorentzVector(0.0, 0.0, 0.0, 240.0)
    events = reader.get("events")
    if max_events >= 0:
        events = islice(events, max_events)

    for event in events:
        cutflow.Fill(1)

        # 1. Cluster the visible inputs and retain the jets above the momentum cut.
        particles = event.get(collection)
        visible = visible_particles(particles)
        visible_indices = {particle_key(p): i for i, p in visible.items()}
        initial_jets = cluster_four_jets(visible, fastjet, definition)
        kept = [i for i, (p4, _) in enumerate(initial_jets) if p4.P() >= JET_MIN_P]
        jets = [initial_jets[i] for i in kept]

        # 2. Match hadronic taus to the saved jets.
        taus = generator_taus(particles)
        hadronic_taus = [tau for tau in taus if tau.tau_id not in H_TAU_CHANNELS]
        tau_overlap = associate_taus(hadronic_taus, jets, tau_jet_max_angle)
        matched_taus = [tau for tau in hadronic_taus if tau.jet >= 0]

        # 3. Prepare the jet labels and the independent constituent check.
        tau_constituent_inputs = visible_input_indices(
            (particle for tau in hadronic_taus for particle in tau.constituents.values()), visible_indices,
        )
        lepton_tags = [jet_lepton_pdg(p4, indices, visible) for p4, indices in jets]
        tau_pdg = {}
        for tau in sorted(matched_taus, key=lambda tau: tau.jet_angle):
            tau_pdg.setdefault(tau.jet, tau.pdg)
        jet_ids = [abs(pdg) for pdg in lepton_tags]
        for j in tau_pdg:
            jet_ids[j] = jet_ids[j] or 15
        # Reset the buffers for this event. In particular, a missing H
        # candidate must not inherit the previous event's four-vector.
        for buffer in integers.values():
            buffer[0] = 0
        integers["nTauh"][0] = len(hadronic_taus)
        for field, missing in DAUGHTER_FIELDS.items():
            integers[field][0] = missing
        for buffer in floats.values():
            buffer[0] = -999.0
        for vector in vectors.values():
            vector.clear()

        # 4. Form the lepton collection from status-1 e/mu particles and
        #    use jets outside the hadronic tau cones for the dijet candidate.
        leptons = {13: [], 11: []}
        leptons_by_key = {}
        jet_for_input = {index: j for j, (_, indices) in enumerate(jets) for index in indices}
        for index, particle in visible.items():
            pdg = particle.getPDG()
            if abs(pdg) in leptons:
                p4 = particle_p4(particle)
                name = "Muon" if abs(pdg) == 13 else "Electron"
                append_object(integers, vectors, name, p4, particle.getCharge(), mass=particle.getMass())
                lepton = Candidate(p4, frozenset((index,)), pdg, jet_for_input.get(index, -1))
                leptons[abs(pdg)].append(lepton)
                leptons_by_key[particle_key(particle)] = lepton
        jet_objects = [Candidate(p4, frozenset(indices), 0, i) for i, (p4, indices) in enumerate(jets)]
        collections = {11: leptons[11], 13: leptons[13], 15: hadronic_taus, 0: jet_objects}
        hadronic_jets = [jet for jet in jet_objects if jet_ids[jet.jet] == 0 and not tau_overlap[jet.jet]]
        _, z_channel, z_pair = select_z_pair(
            leptons, hadronic_taus, hadronic_jets, jj_window, include_tautau=True,
        )

        # 5. Build the Higgs from a muon and a visible tau leg.
        tau_legs = visible_tau_legs(taus, leptons_by_key)
        h_pair = choose_higgs_pair(leptons[13], tau_legs, z_pair)
        if not h_pair and z_pair:
            # Keep a standalone Higgs if both candidates need the same saved object.
            h_pair = choose_higgs_pair(leptons[13], tau_legs, ())
            if h_pair:
                z_channel, z_pair = None, ()
        integers["selectedZChannel"][0] = TFM_Z_CHANNELS.get(z_channel, 0)
        if z_pair:
            store_daughters(integers, "Z", z_pair, collections)
            gen_z = z_pair[0].p4 + z_pair[1].p4
            store_p4(floats, "GenZ_visible", gen_z)
            store_p4(floats, "GenRecoilZ_visible", nominal - gen_z)
        if h_pair:
            first, second, parent_tau = h_pair
            store_daughters(integers, "H", (first, second), collections)
            integers["selectedHChannel"][0] = H_TAU_CHANNELS.get(parent_tau.tau_id, 1)
            store_p4(floats, "GenH_visible", first.p4 + second.p4)
            missing = nominal - sum_p4(visible.values())
            collinear, _ = fit_collinear(first.p4, second.p4, missing, (False, True))
            floats["GenH_CollinearMass"][0] = collinear.M()

        # 6. Attach generator truth after choosing the visible candidates.
        higgs, z, decay_pdg, quarks, z_inputs = truth_references(particles, visible_indices)
        quark_labels = match_z_quarks(initial_jets, visible, quarks, z_inputs)
        integers["TrueZ_isHadronic"][0] = int(1 <= decay_pdg <= 6)
        integers["TrueZ_decayPDG"][0] = decay_pdg
        if z is not None:
            true_z = particle_p4(z)
            store_p4(floats, "TrueZ", true_z, recorded_mass=z.getMass())
            store_p4(floats, "TrueRecoilZ", nominal - true_z)
        if higgs is not None:
            store_p4(floats, "TrueH", particle_p4(higgs), recorded_mass=higgs.getMass())
        for tau in hadronic_taus:
            append_object(integers, vectors, "Tau", tau.p4, tau.charge, GenPi0TauID=tau.tau_id,
                          JetIndex=tau.jet, JetAngle=tau.jet_angle)
        for jet in jet_objects:
            charge = sum(visible[i].getCharge() for i in jet.indices)
            quark_label = quark_labels[kept[jet.jet]]
            flavour = quark_label or lepton_tags[jet.jet] or tau_pdg.get(jet.jet, 0)
            append_object(integers, vectors, "Jet", jet.p4, charge, ID=jet_ids[jet.jet], Flavour=flavour,
                          TauOverlap=int(tau_overlap[jet.jet]),
                          TauConstituentOverlap=int(not jet.indices.isdisjoint(tau_constituent_inputs)))
        for quark in quarks:
            append_object(integers, vectors, "Quark", particle_p4(quark),
                          quark.getCharge(), mass=quark.getMass(), ID=quark.getPDG())

        # Record the full generator neutrino sum for comparisons.
        neutrino_sum = sum_p4(
            part for part in particles if abs(part.getPDG()) in NEUTRINOS
            and part.getGeneratorStatus() == 1 and not part.isCreatedInSimulation()
        )
        store_p4(floats, "NeutrinoSum", neutrino_sum)
        floats["NeutrinoSum_Pt"][0] = neutrino_sum.Pt()

        if tree.Fill() < 0:
            raise OSError("Could not write the event to outtree.")
        cutflow.Fill(2)

    output.Write()
    print(f"Saved {tree.GetEntries()} events.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-f", "--inputfile", required=True, type=Path, help="EDM4hep ROOT input file")
    parser.add_argument("-o", "--outfile", type=Path, default=Path("tree_HLFV_TFM.root"))
    parser.add_argument("-w", "--Winter23", choices=("True", "False"), default="False")
    parser.add_argument("--max-events", type=int, default=-1, help="Process this many input events; -1 uses the full sample")
    parser.add_argument("--jj-mass-window", type=float, help="Optional dijet Z mass half-window in GeV")
    parser.add_argument("--tau-jet-max-angle", type=float, default=TAU_JET_MAX_ANGLE,
                        help="Opening-angle cut in radians for tau–jet matching and cleaning (default: 0.4)")
    args = parser.parse_args()
    if args.inputfile.resolve() == args.outfile.resolve():
        parser.error("Use a different path for the output tree.")
    if args.jj_mass_window is not None and (not math.isfinite(args.jj_mass_window) or args.jj_mass_window <= 0):
        parser.error("--jj-mass-window must be positive and finite.")
    if not 0 < args.tau_jet_max_angle <= math.pi:
        parser.error("--tau-jet-max-angle must be in (0, pi].")

    ROOT.gROOT.SetBatch(True)
    fastjet = load_fastjet()
    collection = "Particle" if args.Winter23 == "True" else "MCParticles"
    reader = root_io.Reader(str(args.inputfile))
    with ROOT.TFile.Open(str(args.outfile), "RECREATE") as output:
        analyze(reader, collection, output, fastjet, args.max_events,
                args.jj_mass_window if args.jj_mass_window is not None else math.inf, args.tau_jet_max_angle)
    print(f"Wrote {args.outfile}")


if __name__ == "__main__":
    main()
