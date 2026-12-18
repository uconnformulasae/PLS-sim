"""Reference data for the validation cases, with sources.

Numbers are quoted from the original papers / standard texts; where the literature spreads,
the range is given and the acceptance band covers it.
"""
import numpy as np

# --------------------------------------------------------------------------- lid-driven cavity
# Ghia, Ghia & Shin (1982), J. Comput. Phys. 48, 387-411, Tables I and II, Re = 100.
GHIA_RE100_U = np.array([  # (y, u) on the vertical centerline x = 0.5
    (1.0000, 1.00000), (0.9766, 0.84123), (0.9688, 0.78871), (0.9609, 0.73722), (0.9531, 0.68717),
    (0.8516, 0.23151), (0.7344, 0.00332), (0.6172, -0.13641), (0.5000, -0.20581), (0.4531, -0.21090),
    (0.2813, -0.15662), (0.1719, -0.10150), (0.1016, -0.06434), (0.0703, -0.04775), (0.0625, -0.04192),
    (0.0547, -0.03717), (0.0000, 0.00000)])
GHIA_RE100_V = np.array([  # (x, v) on the horizontal centerline y = 0.5
    (1.0000, 0.00000), (0.9688, -0.05906), (0.9609, -0.07391), (0.9531, -0.08864), (0.9453, -0.10313),
    (0.9063, -0.16914), (0.8594, -0.22445), (0.8047, -0.24533), (0.5000, 0.05454), (0.2344, 0.17527),
    (0.2266, 0.17507), (0.1563, 0.16077), (0.0938, 0.12317), (0.0781, 0.10890), (0.0703, 0.10091),
    (0.0625, 0.09233), (0.0000, 0.00000)])

# --------------------------------------------------------------------------- circular cylinder
# Re = 40 (steady): Dennis & Chang (1970) Cd 1.522, Lw/D 2.35; Fornberg (1980) 1.498, 2.24;
# Tritton (1959, exp.) ~1.59; Coutanceau & Bouard (1977, exp.) Lw/D 2.13; Ye et al. (1999) 1.52, 2.27;
# Taira & Colonius (2007) 1.54, 2.30; Linnick & Fasel (2005) 1.54, 2.28.
CYL_RE40_CD = (1.50, 1.59)
CYL_RE40_LW = (2.13, 2.35)
# Re = 100 (periodic shedding): Williamson (1996) St = 0.164; Braza et al. (1986) Cd 1.36;
# Liu et al. (1998) Cd 1.35, St 0.165; Calhoun (2002) 1.33, 0.175 (coarse); Russell & Wang (2003) 1.38, 0.172.
CYL_RE100_CD = (1.32, 1.38)
CYL_RE100_ST = (0.160, 0.172)

# --------------------------------------------------------------------------- sphere
# Re = 100: Schiller & Naumann correlation Cd = 24/Re (1 + 0.15 Re^0.687) = 1.087;
# Johnson & Patel (1999, J. Fluid Mech. 378) 1.08 (steady axisymmetric wake).
SPHERE_RE100_CD = 24 / 100 * (1 + 0.15 * 100 ** 0.687)

# --------------------------------------------------------------------------- Taylor-Couette
# exact: u_theta = A r + B / r, torque per unit length on the inner cylinder 4 pi mu B.

# --------------------------------------------------------------------------- aerofoil
# NACA 0012, Re 3-6e6: Abbott & von Doenhoff (1959) Fig. / Ladson (1988, NASA TM-4074):
# Cl(4 deg) ~ 0.43-0.44, Cl(8 deg) ~ 0.85-0.88; thin-aerofoil theory 2 pi alpha = 0.439 / 0.877.
NACA0012_CL = {4.0: (0.40, 0.47), 8.0: (0.80, 0.92)}

# --------------------------------------------------------------------------- flat plate
# Fully turbulent mean skin friction: Prandtl-Schlichting 0.455 / (log10 Re)^2.58 and the
# 1/5-power law 0.074 Re^-0.2 (Schlichting, Boundary-Layer Theory).
def flat_plate_cf(re):
    return 0.455 / np.log10(re) ** 2.58, 0.074 * re ** -0.2


# --------------------------------------------------------------------------- Ahmed body
# Ahmed, Ramm & Faltin (1984), SAE 840300: 25 deg slant, Cd = 0.285 (Re_L 4.3e6); Lienhart, Stoots &
# Becker (2003) measured flow fields at 40 m/s; LES/RANS literature spreads 0.25-0.33 for this case.
AHMED_25_CD = 0.285
AHMED = {"length": 1.044, "width": 0.389, "height": 0.288, "nose_radius": 0.100, "clearance": 0.050,
         "slant_length": 0.222, "stilt_diameter": 0.030}

# --------------------------------------------------------------------------- wing in ground effect
# Zerihan & Zhang (2000), J. Aircraft 37(6): single-element race-car wing, downforce rises as the
# ground is approached down to h/c ~ 0.08-0.1 (force reduction below). Used here as a trend check.
