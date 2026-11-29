"""Collinear Higgs reconstruction with the visible event momentum balance."""

import ROOT


def fit_collinear(first, second, missing, tau_tags):
    """Fit positive invisible momentum along the selected visible daughters.

    Allow invisible momentum on the tagged hadronic tau axes. When both
    daughters are e/mu, try each as the single tau daughter and retain the
    better projection. Constrain the massless invisible energy to the
    event's available missing energy.
    """
    daughters = (first, second)
    axes = tuple(p4.Vect().Unit() for p4 in daughters)
    active = [i for i, p4 in enumerate(daughters) if p4.P() > 0 and (tau_tags[i] or not any(tau_tags))]
    target = missing.Vect()
    budget = max(missing.E(), 0.0)

    def clamp(value):
        return min(max(value, 0.0), budget)

    # Test the origin and the optima along each allowed one-axis boundary.
    trials = [(0.0, 0.0)]
    projections = [target.Dot(axis) for axis in axes]
    for i in active:
        energy = clamp(projections[i])
        trials.append((energy, 0.0) if i == 0 else (0.0, energy))

    if len(active) == 2 and all(tau_tags):
        cosine = axes[0].Dot(axes[1])
        determinant = 1.0 - cosine * cosine
        if determinant > 1e-12:
            a = (projections[0] - cosine * projections[1]) / determinant
            b = (projections[1] - cosine * projections[0]) / determinant
            if a >= 0 and b >= 0 and a + b <= budget:
                trials.append((a, b))
        # The remaining boundary is a + b = budget.
        difference = axes[0] - axes[1]
        if difference.Mag2() > 1e-12:
            a = clamp((target - budget * axes[1]).Dot(difference) / difference.Mag2())
            trials.append((a, budget - a))

    def residual(energies):
        return (target - energies[0] * axes[0] - energies[1] * axes[1]).Mag2()

    a, b = min(trials, key=lambda energies: (residual(energies), sum(energies)))
    p = a * axes[0] + b * axes[1]
    higgs = first + second + ROOT.TLorentzVector(p.X(), p.Y(), p.Z(), a + b)
    return higgs, (a, b, residual((a, b)) ** 0.5)
