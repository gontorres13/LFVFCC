#!/usr/bin/env python3
"""Plot the TFM teaching tree. Only the optional angle scan needs the EDM4hep input.

Run with -f TREE.root -o PLOT_DIR. Add --edm-input INPUT.root for the angle
cut scan comparing hadronic generator taus and Z-quark-labelled jets.
Use the original input and collection used for the tree, in the same event
order. The tree-only angle plot includes all saved taus with a measured angle.
"""

import argparse
from itertools import islice
import math
from pathlib import Path
import sys

import ROOT


JET_TAG_LABELS = {0: "Hadronic", 11: "Electron", 13: "Muon", 15: "Hadronic tau"}
JET_TAG_BINS = {tag: i for i, tag in enumerate(JET_TAG_LABELS, 1)}

MASS_PLOTS = (
    ("Z_Mass", "Z mass", "m_{Z} [GeV]", 120, 60, 120, ("TrueZ_Mass", "GenZ_visible_Mass")),
    ("H_Mass", "Higgs mass", "m_{H} [GeV]", 120, 0, 240, ("TrueH_Mass", "GenH_visible_Mass", "GenH_CollinearMass")),
    ("Recoil_Mass", "Recoil mass against the Z", "m_{recoil} [GeV]", 240, 100, 240,
     ("TrueRecoilZ_Mass", "GenRecoilZ_visible_Mass")),
)
TAU_MASS_PLOT = ("Tau_Mass", "Visible hadronic generator tau mass", "m_{#tau,vis} [GeV]", 100, 0, 2,
                 ("Tau_Mass",))
MASS_LABELS = {
    "TrueZ_Mass": "Generator-record Z",
    "GenZ_visible_Mass": "Selected visible Z",
    "TrueH_Mass": "Generator-record Higgs",
    "GenH_visible_Mass": "Visible Higgs candidate",
    "GenH_CollinearMass": "Collinear fit",
    "TrueRecoilZ_Mass": "Against generator-record Z",
    "GenRecoilZ_visible_Mass": "Against selected visible Z",
    "Tau_Mass": "Hadronic generator taus",
}


def tree_histograms(tree):
    masses = {
        branch: ROOT.TH1F(f"h{branch}", "", bins, low, high)
        for _, _, _, bins, low, high, branches in (*MASS_PLOTS, TAU_MASS_PLOT) for branch in branches
    }
    n_tags = len(JET_TAG_LABELS)
    jet_tags = ROOT.TH1F("hJet_ID", "Visible Durham jet tags;Jet_ID;Jets", n_tags, 0.5, n_tags + 0.5)
    for tag, label in JET_TAG_LABELS.items():
        jet_tags.GetXaxis().SetBinLabel(JET_TAG_BINS[tag], f"{tag}  {label}")
    tau_angles = ROOT.TH1F("hTauAngles", "Hadronic taus to nearest jet;Opening angle [rad];Taus / 0.01 rad",
                          320, 0, 3.2)
    for row in tree:
        # Compare truth and reconstructed masses on the same events.
        for _, _, _, _, _, _, branches in MASS_PLOTS:
            values = [getattr(row, branch) for branch in branches]
            if all(value != -999 and math.isfinite(value) for value in values[:2]):
                for branch, value in zip(branches, values):
                    if value != -999 and math.isfinite(value):
                        masses[branch].Fill(value)
        for mass in row.Tau_Mass:
            masses["Tau_Mass"].Fill(mass)
        for angle in row.Tau_JetAngle:
            if angle >= 0:
                tau_angles.Fill(angle)
        for tag in row.Jet_ID:
            jet_tags.Fill(JET_TAG_BINS[tag])
    return masses, jet_tags, tau_angles


def plot_mass_and_jet_histograms(histograms, jet_tags, directory):
    directory.mkdir(parents=True, exist_ok=True)
    canvas = ROOT.TCanvas("TFM_masses", "TFM mass comparisons", 1000, 730)
    canvas.SetMargin(0.12, 0.04, 0.13, 0.08)
    colors = (ROOT.kGray + 3, ROOT.kBlue + 1, ROOT.kOrange + 7)
    for filename, title, axis, bins, low, high, branches in (*MASS_PLOTS, TAU_MASS_PLOT):
        spectra = [histograms[branch] for branch in branches]
        maximum = max(hist.GetMaximum() for hist in spectra)
        canvas.Clear()
        canvas.SetLogy(filename in ("H_Mass", "Tau_Mass"))
        legend = ROOT.TLegend(0.62, 0.72, 0.94, 0.90)
        legend.SetBorderSize(0)
        legend.SetFillStyle(0)
        for i, (hist, branch) in enumerate(zip(spectra, branches)):
            hist.SetStats(False)
            hist.SetLineColor(colors[i])
            hist.SetLineStyle(2 if i == 0 else 1)
            hist.SetLineWidth(3)
            unit = "Candidates" if filename == "Tau_Mass" else "Events"
            hist.SetTitle(f"{title};{axis};{unit} / {(high-low)/bins:g} GeV")
            hist.SetMinimum(0.5 if canvas.GetLogy() else 0)
            hist.SetMaximum(max(1, maximum * (3 if canvas.GetLogy() else 1.35)))
            hist.Draw("HIST" if i == 0 else "HIST SAME")
            legend.AddEntry(hist, MASS_LABELS[branch], "l")
        legend.Draw()
        canvas.SaveAs(str(directory / f"{filename}.png"))
    canvas.Clear()
    canvas.SetLogy(False)
    hist = jet_tags
    hist.SetStats(False)
    hist.SetFillColor(ROOT.kBlue - 9)
    hist.SetMinimum(0)
    hist.SetMaximum(max(1, hist.GetMaximum() * 1.25))
    hist.GetXaxis().SetLabelSize(0.042)
    hist.Draw("HIST TEXT")
    canvas.SaveAs(str(directory / "Jet_ID.png"))


def plot_tau_jet_angles(histograms, directory, max_angle):
    labels = ("Hadronic #tau to nearest jet", "Z-quark-labelled jet to nearest hadronic #tau")
    colors = (ROOT.kBlue + 1, ROOT.kOrange + 7)
    canvas = ROOT.TCanvas("TFM_tau_jet_angles", "Visible tau and jet opening angles", 1400, 620)
    canvas.Divide(2, 1)
    distribution = canvas.cd(1)
    distribution.SetMargin(0.12, 0.05, 0.13, 0.09)
    distribution.SetLogy()
    legend = ROOT.TLegend(0.39, 0.69, 0.94, 0.90)
    legend.SetBorderSize(0)
    ymax = max(2, max(hist.GetMaximum() for hist in histograms) * 2)
    for i, (hist, label, color) in enumerate(zip(histograms, labels, colors)):
        hist.SetStats(False)
        hist.SetLineColor(color)
        hist.SetLineWidth(3)
        if i == 0:
            hist.SetTitle("Nearest visible tau and jet angles;Opening angle [rad];Entries / 0.01 rad")
            hist.SetMinimum(0.7)
            hist.SetMaximum(ymax)
        hist.Draw("HIST" if i == 0 else "HIST SAME")
        legend.AddEntry(hist, f"{label} ({hist.GetEntries():.0f})", "l")
    angle_line = ROOT.TLine(max_angle, 0.7, max_angle, ymax)
    angle_line.SetLineWidth(2)
    angle_line.SetLineStyle(2)
    angle_line.Draw()
    legend.AddEntry(angle_line, f"Current cut ({max_angle:g} rad)", "l")
    legend.Draw()

    scan = canvas.cd(2)
    scan.SetMargin(0.12, 0.05, 0.13, 0.09)
    scan.SetGridy()
    scan.DrawFrame(0, 0, min(math.pi, max(0.65, 1.1 * max_angle)), 105,
                   "Opening-angle cut scan;Maximum opening angle [rad];Entries below cut [%]")
    scan_legend = ROOT.TLegend(0.34, 0.35, 0.94, 0.54)
    scan_legend.SetBorderSize(0)
    graphs = []
    for hist, color, label in zip(histograms, colors, ("Hadronic #tau matched", "Z-quark-labelled jets vetoed")):
        if hist.GetEntries() == 0:
            continue
        graph = ROOT.TGraph(hist.GetNbinsX() + 1)
        graph.SetPoint(0, 0, 0)
        count = 0
        for i in range(1, hist.GetNbinsX() + 1):
            count += hist.GetBinContent(i)
            graph.SetPoint(i, hist.GetXaxis().GetBinUpEdge(i), 100 * count / hist.GetEntries())
        graph.SetLineColor(color)
        graph.SetLineWidth(3)
        graph.Draw("L SAME")
        scan_legend.AddEntry(graph, label, "l")
        graphs.append(graph)
    cut_line = ROOT.TLine(max_angle, 0, max_angle, 105)
    cut_line.SetLineWidth(2)
    cut_line.SetLineStyle(2)
    cut_line.Draw()
    scan_legend.Draw()
    canvas.SaveAs(str(directory / "Tau_JetAngle.png"))


def uncut_angle_histograms(tree, edm_input, collection):
    """Compare all generator hadronic taus with the saved jets from the same events."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "makeTrees"))
    from analysisMakeTreeLFV_TFM import H_TAU_CHANNELS, generator_taus
    from podio import root_io

    tau_angles = ROOT.TH1F("hAllTauAngles", "", 320, 0, 3.2)
    quark_jet_angles = ROOT.TH1F("hQuarkJetAngles", "", 320, 0, 3.2)
    reader = root_io.Reader(str(edm_input))
    events = islice(reader.get("events"), tree.GetEntries())
    for row, event in zip(tree, events, strict=True):
        axes = []
        for theta, phi in zip(row.Jet_Theta, row.Jet_Phi):
            axis = ROOT.TVector3()
            axis.SetMagThetaPhi(1, theta, phi)
            axes.append(axis)
        directions = [tau.p4.Vect() for tau in generator_taus(event.get(collection))
                      if tau.tau_id not in H_TAU_CHANNELS and tau.p4.P() > 0]
        if axes and directions:
            for tau in directions:
                tau_angles.Fill(min(tau.Angle(axis) for axis in axes))
            for axis, flavour in zip(axes, row.Jet_Flavour):
                if 1 <= abs(flavour) <= 6:
                    quark_jet_angles.Fill(min(axis.Angle(tau) for tau in directions))
    return tau_angles, quark_jet_angles


def plot_saved_tau_angles(hist, directory):
    canvas = ROOT.TCanvas("TFM_saved_tau_angles", "Saved tau angles", 900, 630)
    canvas.SetLogy()
    hist.SetStats(False)
    hist.SetLineColor(ROOT.kBlue + 1)
    hist.SetLineWidth(3)
    hist.SetMinimum(0.7)
    hist.SetMaximum(max(2, hist.GetMaximum() * 2))
    hist.Draw("HIST")
    canvas.SaveAs(str(directory / "Tau_JetAngle.png"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-f", "--inputfile", required=True, type=Path, help="TFM ROOT tree")
    parser.add_argument("-o", "--plot-dir", required=True, type=Path)
    parser.add_argument("--edm-input", type=Path, help="Original EDM4hep input for the full angle-cut scan")
    parser.add_argument("--collection", default="MCParticles", help="EDM4hep collection (Particle for Winter23)")
    parser.add_argument("--tau-jet-max-angle", type=float, default=0.4, help="Reference cut in the angle scan [rad]")
    args = parser.parse_args()
    if not 0 < args.tau_jet_max_angle <= math.pi:
        parser.error("--tau-jet-max-angle must be in (0, pi].")

    ROOT.gROOT.SetBatch(True)
    ROOT.TH1.AddDirectory(False)
    with ROOT.TFile.Open(str(args.inputfile)) as source:
        tree = source.Get("outtree")
        if not tree or not tree.InheritsFrom("TTree"):
            parser.error(f"{args.inputfile} has no outtree.")
        masses, jet_tags, tau_angles = tree_histograms(tree)
        plot_mass_and_jet_histograms(masses, jet_tags, args.plot_dir)
        if args.edm_input is None:
            plot_saved_tau_angles(tau_angles, args.plot_dir)
        else:
            angles = uncut_angle_histograms(tree, args.edm_input, args.collection)
            plot_tau_jet_angles(angles, args.plot_dir, args.tau_jet_max_angle)


if __name__ == "__main__":
    main()


