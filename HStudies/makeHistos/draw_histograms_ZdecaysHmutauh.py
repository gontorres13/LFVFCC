import ROOT
import argparse
import os

#1. Set the terminal environment to batch mode (no graphical output)
parser = argparse.ArgumentParser()
parser.add_argument("-f", "--file", required=True, help="Archivo ROOT de entrada")
parser.add_argument("-o", "--output", required=True, help="Directorio de salida")
args = parser.parse_args()

#2. Open the input ROOT file and retrieve histograms
histograms = ROOT.TFile.Open(args.file, "READ")
histos = {}
for key in histograms.GetListOfKeys():
    name = key.GetName()
    histos[name] = histograms.Get(name)

#3. Set the destination folder enviroment and plot the histograms
os.makedirs(args.output, exist_ok=True)


name1 = "H_CollinearMass"
name2 = "H_VisibleMass"
name3 = "Recoil_Mass"

c1 = ROOT.TCanvas("c1", "Canvas", 800, 600)
# Colores
histos[name1].SetLineColor(ROOT.kBlue+1)
histos[name2].SetLineColor(ROOT.kRed+1)
histos[name3].SetLineColor(ROOT.kGreen+1)

# Grosor de las líneas
histos[name1].SetLineWidth(2)
histos[name2].SetLineWidth(2)
histos[name3].SetLineWidth(2)

# Título y ejes
histos[name1].SetTitle("Higgs Mass")
histos[name1].GetXaxis().SetTitle("m_{#mu#tau_h}")

histos[name1].Draw("HIST")
histos[name2].Draw("HIST SAME")
histos[name3].Draw("HIST SAME")

legend = ROOT.TLegend(0.65, 0.75, 0.88, 0.88)

legend.AddEntry(histos[name1], "Higss Collinear Mass", "l")
legend.AddEntry(histos[name2], "Higss Visible Mass", "l")
legend.AddEntry(histos[name3], "Recoil Mass","l")

legend.SetBorderSize(0)
legend.SetFillStyle(0)
legend.Draw()

c1.SaveAs(f"{args.output}/Higss_mass.png")

name4 = "Z_Mass"
c2 = ROOT.TCanvas("c2", "Canvas", 800, 600)
# Colores
histos[name1].SetLineColor(ROOT.kBlue + 1)
histos[name4].SetLineColor(ROOT.kRed + 1)

# Grosor de las líneas
histos[name1].SetLineWidth(2)
histos[name4].SetLineWidth(2)

# Título y ejes
histos[name1].SetTitle("ZH Mass reconstruction")
histos[name4].GetXaxis().SetTitle("m_{#mu#tau_h}")

histos[name1].Draw("HIST")
histos[name4].Draw("HIST SAME")

legend = ROOT.TLegend(0.65, 0.75, 0.88, 0.88)

legend.AddEntry(histos[name1], "Higss Collinear Mass", "l")
legend.AddEntry(histos[name4], "Z Mass", "l")

legend.SetBorderSize(0)
legend.SetFillStyle(0)
legend.Draw()

c2.SaveAs(f"{args.output}/Z&Higss_mass.png")