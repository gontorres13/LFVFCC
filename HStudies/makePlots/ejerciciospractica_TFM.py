#!/usr/bin/env python3
"""Reconstruct Z → μμ and H → μτh directly from the TFM teaching tree.

Run with -f TREE.root -o PLOT_DIR. The plots show object counts in all
events, the best opposite-sign dimuon mass before the Z mass window,
and the visible μτh mass after the Z window. The saved Z and Higgs
candidates and generator truth labels play no role in this selection.
"""

import argparse
from itertools import combinations
from pathlib import Path

import ROOT


Z_MASS = 91.1876  # GeV
Z_MASS_WINDOW = 10.0  # GeV on either side of Z_MASS

# You could define the four_vector here and make the code more compact
def four_vector(p, theta, phi, energy):
    momentum = ROOT.TVector3()
    momentum.SetMagThetaPhi(p, theta, phi)
    return ROOT.TLorentzVector(momentum, energy)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-f", "--inputfile", required=True, type=Path, help="TFM ROOT tree")
    parser.add_argument("-o", "--plot-dir", required=True, type=Path)
    args = parser.parse_args()

    ROOT.gROOT.SetBatch(True)
    ROOT.gStyle.SetOptStat(0)
    n_muons = ROOT.TH1F("nMuons", "Lepton multiplicities;Objects per event;Events", 6, -0.5, 5.5)
    n_taus = ROOT.TH1F("nTauh", "", 6, -0.5, 5.5)
    n_electrons = ROOT.TH1F("nElectrons", "", 6, -0.5, 5.5)
    n_jets = ROOT.TH1F("nJets", "", 6, -0.5, 5.5)
    n_quarks = ROOT.TH1F("nQuarks", "", 6, -0.5, 5.5)

    jet_id = ROOT.TH1F("Jet_ID", "", 17, -0.5, 16.5)
    jet_flavors = ROOT.TH1F("Jet_Flavour", "", 6, -0.5, 5.5)

    muon_p0 = ROOT.TH1F("Muon_P0", "Muon maximum momentum;p_{#mu} [GeV];Muons / GeV", 120, 0, 120)
    muon_E0 = ROOT.TH1F("Muon_E0", "Muon maximum energy;E_{#mu} [GeV];Muons / GeV", 120, 0, 120)
    muon_p1 = ROOT.TH1F("Muon_P1", "Muon second maximum momentum;p_{#mu} [GeV];Muons / GeV", 120, 0, 120)
    muon_E1 = ROOT.TH1F("Muon_E1", "Muon second maximum energy;E_{#mu} [GeV];Muons / GeV", 120, 0, 120)
    

    muon_charge = ROOT.TH1F("Muon_Charge", "Muon charge;Charge [e];Muons", 5, -2.5, 2.5)
    muon_theta = ROOT.TH1F("Muon_Theta", "Muon #theta angle;#theta_{#mu} [rad];Muons / 0.05 rad", 63, 0, ROOT.TMath.Pi())
    muon_phi = ROOT.TH1F("Muon_Phi", "Muon #phi angle;#phi_{#mu} [rad];Muons / 0.1 rad", 63, -ROOT.TMath.Pi(), ROOT.TMath.Pi())

    trueZ_decayPDG = ROOT.TH1F("TrueZ_decayPDG", "Generator truth Z decay;Z decay PDG ID;Events", 16, 0, 16)
    selected_Zchannel = ROOT.TH1F("Selected_Zchannel", "Selected Z decay channel;Z decay PDG ID;Events", 16, 0, 16)

    GenZ_Daughter1_PDGId = ROOT.TH1F("GenZ_Daughter1_PDGId", "Generator truth Z decay;Z daughter 1 PDG ID;Events", 19, -1.5, 17.5)

    in_z_window = 0
    with ROOT.TFile.Open(str(args.inputfile)) as source:
        tree = source.Get("outtree")
        if not tree or not tree.InheritsFrom("TTree"):
            parser.error(f"{args.inputfile} has no outtree.")

        for row in tree:
            # 1. Read the parallel object vectors. Tau_* already contains hadronic taus.
            n_muons.Fill(row.nMuons)
            n_taus.Fill(row.nTaus)
            n_electrons.Fill(row.nElectrons)
            n_jets.Fill(row.nJets)
            n_quarks.Fill(row.nQuarks)
            jet_id.Fill(row.Jet_ID)
            jet_flavors.Fill(row.Jet_Flavour)
            trueZ_decayPDG.Fill(row.TrueZ_decayPDG)
            selected_Zchannel.Fill(row.selectedZChannel)
            GenZ_Daughter1_PDGId.Fill(row.GenZ_Daughter1_PDGId)

            muons = []
            for i in range(len(row.Muon_P)):
               momentum = ROOT.TVector3()
               momentum.SetMagThetaPhi(row.Muon_P[i], row.Muon_Theta[i], row.Muon_Phi[i])
               muon = ROOT.TLorentzVector(momentum, row.Muon_E[i])
               muons.append(muon)
               muon_charge.Fill(row.Muon_Charge[i])
               muon_theta.Fill(row.Muon_Theta[i])
               muon_phi.Fill(row.Muon_Phi[i])
            
            muon_p0.Fill(row.Muon_P[0])
            muon_E0.Fill(row.Muon_E[0])
            if len(row.Muon_E) > 1:
                muon_p1.Fill(row.Muon_P[1])
                muon_E1.Fill(row.Muon_E[1])
            
        
    args.plot_dir.mkdir(parents=True, exist_ok=True)
    canvas = ROOT.TCanvas("ZmumuHmutauh", "Z to mumu, H to mutauh", 900, 650)
    n_muons.SetLineColor(ROOT.kBlue + 1)
    n_taus.SetLineColor(ROOT.kOrange + 7)
    n_electrons.SetLineColor(ROOT.kGreen + 1)
    n_jets.SetLineColor(ROOT.kRed + 1)
    n_quarks.SetLineColor(ROOT.kMagenta + 1)
    n_muons.SetLineWidth(3)
    n_taus.SetLineWidth(3)
    n_electrons.SetLineWidth(3)
    n_jets.SetLineWidth(3)
    n_quarks.SetLineWidth(3)
    n_muons.SetMaximum(max(1, 1.2 * max(n_muons.GetMaximum(), n_taus.GetMaximum(), n_electrons.GetMaximum(), n_jets.GetMaximum(), n_quarks.GetMaximum())))
    n_muons.Draw("HIST")
    n_taus.Draw("HIST SAME")
    n_electrons.Draw("HIST SAME")
    n_jets.Draw("HIST SAME")
    n_quarks.Draw("HIST SAME")
    legend = ROOT.TLegend(0.25, 0.68, 0.60, 0.85)
    legend.SetBorderSize(0)
    legend.AddEntry(n_muons, "Muons", "l")
    legend.AddEntry(n_taus, "Hadronic taus", "l")
    legend.AddEntry(n_electrons, "Electrons", "l")
    legend.AddEntry(n_jets, "Jets", "l")
    legend.AddEntry(n_quarks, "Quarks", "l")
    legend.Draw()
    canvas.SaveAs(str(args.plot_dir / "Lepton_Multiplicities.png"))

    canvas2 = ROOT.TCanvas("JetID_Flavors", "Jet ID and Flavors", 900, 650)
    canvas2.Clear()
    jet_id.SetTitle("Jet ID and Flavors")
    jet_id.GetXaxis().SetTitle("Jet ID")
    jet_id.GetYaxis().SetTitle("Jets")
    jet_id.SetLineColor(ROOT.kBlue + 1)
    jet_flavors.SetLineColor(ROOT.kOrange + 7)
    jet_flavors.SetLineWidth(3)
    jet_id.SetLineWidth(3)# Deja un poco de margen arriba para que la leyenda no tape las barras
    jet_id.SetMaximum(max(1, 1.2 * max(jet_id.GetMaximum(), jet_flavors.GetMaximum())))
    jet_id.Draw("HIST")
    jet_flavors.Draw("HIST SAME")
    legend2 = ROOT.TLegend(0.62, 0.78, 0.90, 0.88)
    legend2.SetBorderSize(0)
    legend2.SetFillStyle(0)
    legend2.AddEntry(jet_id, "Jet ID", "l")
    legend2.AddEntry(jet_flavors, "Jet Flavors", "l")
    legend2.Draw()
    canvas2.SaveAs(str(args.plot_dir / "Jet_ID_Flavors.png"))

    canvas3 = ROOT.TCanvas("Z_decay_channel_PDGId", "Z channel and truth Z decay", 900, 650)
    canvas3.Clear()
    selected_Zchannel.SetTitle("Z channel and truth Z decay")
    #selected_Zchannel.GetXaxis().SetLimits(-0.5, 16.5)
    selected_Zchannel.GetYaxis().SetTitle("Events")
    selected_Zchannel.SetLineColor(ROOT.kOrange + 7)
    selected_Zchannel.SetLineWidth(3)
    selected_Zchannel.Draw("HIST")
    trueZ_decayPDG.SetLineColor(ROOT.kBlue + 1)
    trueZ_decayPDG.SetLineWidth(3)
    trueZ_decayPDG.Draw("HIST SAME")
    legend3 = ROOT.TLegend(0.62, 0.78, 0.90, 0.88)
    legend3.SetBorderSize(0)
    legend3.SetFillStyle(0)
    legend3.AddEntry(trueZ_decayPDG, "Generator truth Z decay", "l")
    legend3.AddEntry(selected_Zchannel, "Selected Z decay channel", "l")
    legend3.Draw()
    canvas3.SaveAs(str(args.plot_dir / "Z_decay_channel_PDGId.png")) 

    canvas4 = ROOT.TCanvas("Z_decays_PDGId", "True and Generator Z decay PDG ID", 900, 650)
    canvas4.Clear()
    GenZ_Daughter1_PDGId.SetTitle("True and Generator Z decay PDG ID")
    GenZ_Daughter1_PDGId.GetXaxis().SetTitle("Z decay PDG ID")
    GenZ_Daughter1_PDGId.GetYaxis().SetTitle("Events")
    GenZ_Daughter1_PDGId.SetLineColor(ROOT.kOrange + 1)
    GenZ_Daughter1_PDGId.SetLineWidth(3)
    GenZ_Daughter1_PDGId.Draw("HIST")
    trueZ_decayPDG.SetLineColor(ROOT.kBlue + 1)
    trueZ_decayPDG.SetLineWidth(3)
    trueZ_decayPDG.Draw("HIST SAME")
    legend4 = ROOT.TLegend(0.50, 0.65, 0.90, 0.88)
    legend4.SetBorderSize(0)
    legend4.SetFillStyle(0)
    legend4.SetTextSize(0.04) # Más grande que 0.03 para que no salga diminuta
    legend4.AddEntry(GenZ_Daughter1_PDGId, "Generator Z decay PDG ID", "l")
    legend4.AddEntry(trueZ_decayPDG, "True Z decay PDG ID", "l")
    legend4.Draw()
    canvas4.SaveAs(str(args.plot_dir / "True_Generator_Z_decay_PDGId.png"))

    for hist in (muon_p0, muon_E0, muon_p1, muon_E1, muon_charge, muon_theta, muon_phi, trueZ_decayPDG, selected_Zchannel):
        canvas.Clear()
        hist.SetLineColor(ROOT.kBlue + 1)
        hist.SetLineWidth(3)
        hist.Draw("HIST")
        canvas.SaveAs(str(args.plot_dir / f"{hist.GetName()}.png"))

    print(f"Input events: {n_muons.GetEntries():.0f}")


if __name__ == "__main__":
    main()