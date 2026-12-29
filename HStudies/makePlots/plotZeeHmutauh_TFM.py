"""Reconstruct Z → ee and H → μτh directly from the TFM teaching tree.

Run with -f TREE.root -o PLOT_DIR. The plots show object counts in all
events, the best opposite-sign dielectron mass before the Z mass window,
and the visible μτh mass after the Z window. The saved Z and Higgs
candidates and generator truth labels play no role in this selection.
"""

import argparse
from itertools import combinations
from pathlib import Path

from higgs_collinear import fit_collinear

import ROOT

INITIAL_STATE = ROOT.TLorentzVector(0, 0, 0, 240)  # GeV, for sqrt(s) = 240 GeV
Z_MASS = 91.1876  # GeV
Z_MASS_WINDOW = 10.0  # GeV on either side of Z_MASS

# You could define the four_vector here and make the code more compact
def four_vector(p, theta, phi, energy):
    momentum = ROOT.TVector3()
    momentum.SetMagThetaPhi(p, theta, phi)
    return ROOT.TLorentzVector(momentum, energy)

def collinear_mass(muon, tau, miss_px, miss_py):
    """Compute the collinear mass of a muon-tau pair with missing transverse momentum.

    miss_px and miss_py are the x and y components of the missing transverse momentum vector
    which leads us to the neutrinos' momenta x-y componenets.
    """
    if muon is None or tau is None:
        return 0.0

    # Compute the visible momentum
    visible = muon + tau
    
    #Creating the left side of the equation for the collinear mass
    missing_pt = ROOT.TVector3(miss_px, miss_py, 0)
    tau_pt = ROOT.TVector3(tau.Px(), tau.Py(), 0)
    tau_axe = tau_pt.Unit()
    nu_T = missing_pt.Dot(tau_axe)

    if nu_T < 0:
        return 0.0 

    #tau visible factor
    x_tau = tau_pt.Mag() / (tau_pt.Mag() + nu_T)

    if x_tau <= 0 or x_tau > 1:
        return 0.0

    m_colinear = visible.M() / (x_tau ** 0.5)
    return m_colinear
    

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-f", "--inputfile", required=True, type=Path, help="TFM ROOT tree")
    parser.add_argument("-o", "--plot-dir", required=True, type=Path)
    args = parser.parse_args()

    ROOT.gROOT.SetBatch(True)
    ROOT.gStyle.SetOptStat(0)
    n_muons = ROOT.TH1F("nMuons", "Lepton multiplicities; Objects per event;Events", 6, -0.5, 5.5)
    n_taus = ROOT.TH1F("nTauh", "", 6, -0.5, 5.5)
    n_electrons = ROOT.TH1F("nElectrons", "", 6, -0.5, 5.5)

    z_mass = ROOT.TH1F("Z_Mass", "Best opposite-sign dielectron pair;m_{ee} [GeV];Events / GeV (no cut)", 240, 0, 240)
    h_mass = ROOT.TH1F("H_VisibleMass", "Visible Higgs candidate after the Z mass cut;m_{#mu#tau_{h},vis} [GeV];Events / GeV",
                      240, 0, 240)
    h_collinear_mass = ROOT.TH1F("H_CollinearMass", "Collinear Higgs candidate after the Z mass cut;m_{#mu#tau_{h},collinear} [GeV];Events / GeV",
                      240, 0, 240)
    recoil_mass = ROOT.TH1F("Recoil_Mass", "Recoil mass after the Z mass cut;m_{recoil} [GeV];Events / GeV",
                      240, 0, 240)

    selected_events = 0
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
            # Try to see what this does

            #Filter for the searched decay channel: Z → ee and H → μτh
            if row.nElectrons<2 or row.nTaus<1:
                continue

            electrons = []
            for i in range(len(row.Electron_P)):
               electron = four_vector(row.Electron_P[i], row.Electron_Theta[i], row.Electron_Phi[i], row.Electron_E[i])
               electrons.append(electron)

            # 2. Keep the opposite-sign electron pair closest to the nominal Z mass.
            best_Z_boson = None
            best_z_distance = float("inf")
            for i, j in combinations(range(len(electrons)), 2):
                if row.Electron_Charge[i] * row.Electron_Charge[j] >= 0:
                    continue
                Z_boson = electrons[i] + electrons[j]
                distance = abs(Z_boson.M() - Z_MASS)
                if distance < best_z_distance and (electrons[i].P() > 10 and electrons[j].P() > 10):
                    best_z_pair = (i, j)
                    best_z_distance = distance
                    best_Z_boson = Z_boson

            if best_Z_boson is not None:
                z_mass.Fill(best_Z_boson.M())
            if best_z_distance > Z_MASS_WINDOW:
                continue
            in_z_window += 1

            recoil = INITIAL_STATE - best_Z_boson
            if recoil.M() >= 0:
                recoil_mass.Fill(recoil.M())

            # 3. Pair a muon with an opposite-sign hadronic tau.
            # If several pairs are possible, choose the largest scalar sum of momenta.
            muons = []
            for i in range(len(row.Muon_P)):
               muon = four_vector(row.Muon_P[i], row.Muon_Theta[i], row.Muon_Phi[i], row.Muon_E[i])
               muons.append(muon)

            taus = []
            for i in range(len(row.Tau_P)):
               tau = four_vector(row.Tau_P[i], row.Tau_Theta[i], row.Tau_Phi[i], row.Tau_E[i])
               taus.append(tau)


            best_higgs = None
            best_muon = None
            best_tau = None

            neutrino_px = row.NeutrinoSum_Px
            neutrino_py = row.NeutrinoSum_Py
            neutrino_pz = row.NeutrinoSum_Pz
            neutrino_E = row.NeutrinoSum_E

            best_higgs_momentum_sum = -1.0
            for i, muon in enumerate(muons):
                for j, tau in enumerate(taus):
                    if row.Muon_Charge[i] * row.Tau_Charge[j] >= 0:
                        continue
                    momentum_sum = muon.P() + tau.P()
                    if momentum_sum > best_higgs_momentum_sum:
                        best_higgs = muon + tau
                        best_muon = muon
                        best_tau = tau
                        best_higgs_momentum_sum = momentum_sum
            if best_higgs is not None:
                h_mass.Fill(best_higgs.M())
                h_coll_mass = collinear_mass(best_muon, best_tau, neutrino_px, neutrino_py)
                if h_coll_mass > 0:
                    h_collinear_mass.Fill(h_coll_mass)
                selected_events += 1


            #h_coll_mass = collinear_mass(best_muon, best_tau, neutrino_px, neutrino_py)
                
            #Avoiding a great peak at zero in the collinear mass histogram
        
            
    
    
    args.plot_dir.mkdir(parents=True, exist_ok=True)
    canvas = ROOT.TCanvas("ZmumuHmutauh", "Z to mumu, H to mutauh", 900, 650)
    n_muons.SetLineColor(ROOT.kBlue + 1)
    n_taus.SetLineColor(ROOT.kOrange + 7)
    n_electrons.SetLineColor(ROOT.kGreen + 3) 
    n_muons.SetLineWidth(3)
    n_taus.SetLineWidth(3)
    n_electrons.SetLineWidth(3)
    n_muons.SetMaximum(max(1, 1.2 * max(n_muons.GetMaximum(), n_taus.GetMaximum(), n_electrons.GetMaximum())))
    n_muons.Draw("HIST")
    n_taus.Draw("HIST SAME")
    n_electrons.Draw("HIST SAME")
    legend = ROOT.TLegend(0.64, 0.73, 0.88, 0.89)
    legend.SetBorderSize(0)
    legend.AddEntry(n_muons, "Muons", "l")
    legend.AddEntry(n_taus, "Hadronic taus", "l")
    legend.AddEntry(n_electrons, "Electrons", "l")
    legend.Draw()
    canvas.SaveAs(str(args.plot_dir / "Lepton_Multiplicities(tau & muon).png"))


    root_path = args.plot_dir / "histogramsZeeHmutauh.root"
    out_file = ROOT.TFile.Open(str(root_path), "RECREATE")
    out_file.cd()
    for hist in (n_muons, n_taus, n_electrons, z_mass, h_mass, h_collinear_mass, recoil_mass):
        hist.Write()
    out_file.Close()
    

    print(f"Input events: {n_muons.GetEntries():.0f}")
    print(f"Selected events: {selected_events:.0f}")
    print(f"Opposite-sign dielectron candidates: {z_mass.GetEntries():.0f}")
    print(f"Candidates within {Z_MASS_WINDOW:g} GeV of the Z mass: {in_z_window}")
    print(f"Z-window events with a visible muon–hadronic tau candidate: {h_mass.GetEntries():.0f}")


if __name__ == "__main__":
    main()
