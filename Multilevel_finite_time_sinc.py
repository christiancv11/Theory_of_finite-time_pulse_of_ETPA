import numpy as np
import mpmath as mp
from mpmath import sqrt, pi, exp, erf, erfi, quad, im
import matplotlib.pyplot as plt
import matplotlib
#from mpl_toolkits import mplot3d
matplotlib.rcParams['text.usetex'] = True
from matplotlib import cm
from matplotlib.ticker import LinearLocator, FormatStrFormatter
from typing import Sequence
mp.dps = 306; mp.pretty = True

#---------------------------------------------------#
#---------------- Physical constants ---------------#
#---------------------------------------------------#


# Speed of light
cl = 299792458  # in meters per second

#Reduced Planck constant
hbar = 1.054571817e-34 # in Joules per second

#Vacuum permittivity
eps0 = 8.8541878188e-12 # in Farads per meter ^-1


#------- Conversions ---------#
eV_to_J = 1.602176634e-19         # J/eV
eV_to_rad_s = eV_to_J / hbar        # ≈ 1.519267447e15 rad/s per eV

# Energies (in eV) from the TURBOMOLE output of ZnTPP molecule

energies_eV = np.array([
    2.27430, 2.27463, 3.20670, 3.20854, 3.35820, 3.35896,
    3.60051, 3.64221, 3.66860, 3.67025, 3.74927, 3.81114,
    3.88797, 3.92008, 3.93087, 3.99065, 3.99196, 3.99279,
    3.99426, 4.10068, 4.10397, 4.11744, 4.15585, 4.15725,
    4.15872, 4.15927, 4.19559, 4.20563, 4.21087, 4.21461
])



#From ORCA
"""
energies_eV = np.array([
    2.360603, 2.360697, 3.372830, 3.373224, 3.644006, 3.645412,
    3.664669, 3.713923, 3.782268, 3.783032, 3.821063, 3.916694,
    3.957478, 3.969559, 4.016581, 4.022650, 4.023615, 4.060453,
    4.061326, 4.109721, 4.114072, 4.167958, 4.168523, 4.183516,
    4.184092, 4.213326, 4.233700, 4.244786, 4.250166
])
"""
# Save to a .npy file
#np.save("~/TM_excitation_energies_eV_of_ZnTPP.npy", energies_eV)

# --- Angular frequency from energy in eV ---
def omega_from_eV(E_eV):
    """E_eV: energy in eV -> angular frequency ω in rad/s"""
    return E_eV * eV_to_rad_s



"""
Uploading the dipole transition matrix
"""
dipmat = np.load("~/dipoles_mu_mag.npy")


"""
Definition of the omegas for each band and the entangled photon pair
"""
N_exc = dipmat.shape[0] - 1

def energy_eV_of_state(s):
    """Energy (eV) of state index s; s=0 is ground -> 0 eV; s>=1 maps to energies_eV[s-1]."""
    if s == 0:
        return 0.0
    return energies_eV[s-1]

def omega_state(s):
    """Angular frequency (rad/s) of state index s."""
    return omega_from_eV(energy_eV_of_state(s))

#Central frequency of each photon
def omega0(E0_eV): 
    return omega_from_eV(E0_eV)


def omega_m(nu):      # nu ∈ {1..N_exc}
    return omega_state(nu)

def omega_f(alpha):   # alpha ∈ {1..N_exc}
    return omega_state(alpha)



def eV_from_omega(omega):
    """
    ω (rad/s) to  (eV).
    It can be a scalar or numpy array.
    """
    return (hbar * omega) / eV_to_J



# ---- Physical constants (SI) ----
HBAR = 1.054_571_817e-34       # J·s
C = 299_792_458.0              # m/s
EPS0 = 8.854_187_8128e-12      # F/m
eV_to_J = 1.602_176_634e-19    # J/eV

# 1 a.u. dipole = e * a0  (C·m)
e_charge = 1.602_176_634e-19   # C
a0 = 5.291_772_109_03e-11      # m
MU_AU_TO_Cm = e_charge * a0    # ≈ 8.4783536255e-30 C·m

def tau_indexed_ground_included(energies_eV: np.ndarray, dipmat_au: np.ndarray) -> np.ndarray:
    """
    Computes radiative lifetimes τ_f (s) for a 30x30 dipole matrix including the ground state (index 0).

    energies_eV : (29,) array of excited-state energies in eV (E1..E29)
    dipmat_au   : (30,30) dipole matrix in atomic units (a.u.), including ground (index 0)

    Returns:
        tau : (30,) array, tau[0]=0 (ground), tau[f] for f=1..29
    """
    N_exc = energies_eV.size
    if dipmat_au.shape != (N_exc + 1, N_exc + 1):
        raise ValueError(f"dipmat_au must be shape {(N_exc + 1, N_exc + 1)} (ground + 29 excited).")

    # Convert dipoles to SI (C·m)
    mu_Cm = dipmat_au * MU_AU_TO_Cm

    # Build full energy vector including ground (0 eV)
    E_J = np.concatenate(([0.0], energies_eV)) * eV_to_J

    tau = np.zeros(N_exc + 1, dtype=float)  # tau[0]=0 placeholder
    for f in range(1, N_exc + 1):
        dE_J = np.abs(E_J[f] - E_J[:f])     # gaps to all lower states (0..f-1)
        omega = dE_J / HBAR                 # angular frequency (rad/s)
        mu2 = np.abs(mu_Cm[f, :f])**2       # |μ_fm|² in (C·m)²

        # Einstein A (SI): Γ = ω³ |μ|² / (3π ε₀ ħ c³)
        Gamma_fm = (omega**3) * mu2 / (3 * np.pi * EPS0 * HBAR * C**3)
        Gamma_sum = np.sum(Gamma_fm)
        tau[f] = np.inf if Gamma_sum == 0.0 else 1.0 / Gamma_sum

    return tau




energies_eV_29 = energies_eV[:29]  # use the firsts 1..29 states
tau_s = tau_indexed_ground_included(energies_eV_29, dipmat)
tau_s = np.array(tau_s)


# κ_m value (s^-1)
kappa_m_value = 1.519267447e14  # from ℏ κ_m = 0.1 eV
#kappa_m_value = 1.519267447e13
# Build vector of 30 identical values
kappa_m = np.full(30, kappa_m_value)
kappa_m[0] = 0.0



# ---------- helpers ----------
def Theta(x):
    """Heaviside step with Θ(0)=1 (matches usual physics convention)."""
    return 1.0 if x >= 0 else 0.0


"""
Detunings
 , , , ,
"""

#Δ_\alpha \nu
def Delta_alphanu(alpha, nu, E0_eV):
    return (omega_f(alpha) - omega_m(nu)) - omega0(E0_eV)

#Δ_\nu
def Delta_nu(nu, E0_eV):
    return omega_m(nu) - omega0(E0_eV)

#Δγ_\alpha\nu
def Delta_gamma_alphanu(alpha, nu):
    gamma_f = (1/tau_s[alpha])
    gamma_m = kappa_m[nu]
    return gamma_f - gamma_m

#δω_\alpha \nu
def delta_alphanu(alpha, nu):
    return -(omega_f(alpha) - (2*omega_m(nu)))

#δγ_\alpha \nu
def delta_gamma_alphanu(alpha, nu):
    gamma_f = (1/tau_s[alpha])
    gamma_m = kappa_m[nu]
    return -((gamma_f / 2) - gamma_m)



# ---------- ρ^(2p)_gf ----------#
def rho_2p_gf(t, t0, Tp, Te, E0_eV, alpha, nu):
    omega0ev = omega0(E0_eV)
    gamma_fa = (1/tau_s[alpha])
    # f1^(2p)
    z_plus  = ((t * 1e-15) /(2*(Tp * 1e-15))) + 1j*(Tp * 1e-15)*(2*omega0ev - omega_f(alpha) + 1j*gamma_fa/2)
    z_minus = ((t0 * 1e-15)/(2*(Tp * 1e-15))) - 1j*(Tp * 1e-15)*(2*omega0ev - omega_f(alpha) + 1j*gamma_fa/2)
    f1 = -mp.erf(z_plus) - mp.erf(z_minus)

    # f2^(2p)
    z1 = (2*(t0 * 1e-15) - (Te * 1e-15))/(4*(Tp * 1e-15)) - 1j*(Tp * 1e-15)*(2*omega0ev - omega_f(alpha) + 1j*gamma_fa/2)
    z2 = (-2*(t * 1e-15) + (Te * 1e-15))/(4*(Tp * 1e-15)) - 1j*(Tp * 1e-15)*(2*omega0ev - omega_f(alpha) + 1j*gamma_fa/2)
    f2 = mp.erf(z1) - mp.erf(z2)
    
    delta_omega_an = delta_alphanu(alpha, nu)
    delta_gamma_an = delta_gamma_alphanu(alpha, nu)
    phase_gate = mp.exp(-1j*((Te * 1e-15)/2)*delta_omega_an - ((Te * 1e-15)/2)*delta_gamma_an)
    return f1 + f2*phase_gate*Theta((t * 1e-15) + (t0 * 1e-15) - (Te * 1e-15))




# ---------- ρ^(1p)_mf ----------#
def rho_1p_mf(t, t0, Tp, Te, E0_eV, alpha, nu):
    omega0ev = omega0(E0_eV)
    Delta_an = Delta_alphanu(alpha, nu, E0_eV)
    Delta_gamma_an = Delta_gamma_alphanu(alpha, nu)
    
    z1 = ((t0 * 1e-15)/(2*(Tp * 1e-15))) + 2j*(Tp * 1e-15)*(Delta_an - 1j*Delta_gamma_an/2)
    z2 = ((2*(t0 * 1e-15) - (Te * 1e-15))/(4*(Tp * 1e-15))) + 2j*(Tp * 1e-15)*(Delta_an - 1j*Delta_gamma_an/2)
    f1_mf = mp.erf(z1) - mp.erf(z2)

    z3 = ((2*(t0 * 1e-15) - (Te * 1e-15))/(4*(Tp * 1e-15))) + 2j*(Tp * 1e-15)*(Delta_an - 1j*Delta_gamma_an/2)
    z4 = (((t * 1e-15) - (t0 * 1e-15))/(4*(Tp * 1e-15))) - 2j*(Tp * 1e-15)*(Delta_an - 1j*Delta_gamma_an/2)
    f2_mf = mp.erf(z3) + mp.erf(z4)

    return f1_mf + f2_mf*Theta(-(t * 1e-15) - (t0 * 1e-15) + (Te * 1e-15))


# ---------- ρ^(1p)_gm ----------#
def rho_1p_gm(t, t0, Tp, Te, E0_eV, nu):
    omega0ev = omega0(E0_eV)
    Delta_n = Delta_nu(nu, E0_eV)
    gamma_mnu = kappa_m[nu]
    
    z1 = ((t * 1e-15)/(2*(Tp * 1e-15))) - 2j*(Tp * 1e-15)*(Delta_n - 1j*gamma_mnu/2)
    z2 = ((-2*(t * 1e-15) + (Te * 1e-15))/(4*(Tp * 1e-15))) + 2j*(Tp * 1e-15)*(Delta_n - 1j*gamma_mnu/2)
    f1_gm = mp.erf(z1) + mp.erf(z2)

    z3 = (((t * 1e-15) - (t0 * 1e-15))/(4*(Tp * 1e-15))) - 2j*(Tp * 1e-15)*(Delta_n - 1j*gamma_mnu/2)
    z4 = ((-2*(t * 1e-15) + (Te * 1e-15))/(4*(Tp * 1e-15))) + 2j*(Tp * 1e-15)*(Delta_n - 1j*gamma_mnu/2)
    f2_gm = mp.erf(z3) + mp.erf(z4)

    return f1_gm - f2_gm*Theta(-(t * 1e-15) - (t0 * 1e-15) + (Te * 1e-15))


#--------- Gaussian Gates -----------#

def G_2ph(Tp, E0_eV, alpha):
    omega0ev = omega0(E0_eV)
    wf_a = omega_f(alpha)
    gamma_fa = (1/tau_s[alpha])
    return mp.exp(- ((Tp * 1e-15)**2) * (2*omega0ev - wf_a + 1j*gamma_fa/2)**2 )

def G_mf(Tp, E0_eV, alpha, nu):
    Delta_an = Delta_alphanu(alpha, nu, E0_eV)
    Delta_gamma_an = Delta_gamma_alphanu(alpha, nu)
    return mp.exp(- 4*((Tp * 1e-15)**2) * (Delta_an - 1j*Delta_gamma_an/2)**2 )    

def G_gm(Tp, E0_eV, nu):
    Delta_n = Delta_nu(nu, E0_eV)
    gamma_mnu = kappa_m[nu]
    return mp.exp(- 4*((Tp * 1e-15)**2) * (Delta_n  - 1j*gamma_mnu/2)**2 )

#----------- Phases ------------------#

def phase_mf(t0, alpha, nu):
    delta_omega_an = delta_alphanu(alpha, nu)
    delta_gamma_an = delta_gamma_alphanu(alpha, nu)
    return mp.exp(-(1j*delta_omega_an + delta_gamma_an)*(t0 * 1e-15))

def phase_gm(t, alpha, nu):
    delta_omega_an = delta_alphanu(alpha, nu)
    delta_gamma_an = delta_gamma_alphanu(alpha, nu)
    return mp.exp(-(1j*delta_omega_an + delta_gamma_an)*(t * 1e-15))


MU_AU_TO_Cm = 8.4783536255e-30  # C·m per a.u.

# ---------- Ξ^(e)_α ----------#

"""
First we define the function inside the sum
"""

def xisum(t, t0, Tp, Te, E0_eV, alpha, nu):
    omega0ev = omega0(E0_eV)
    delta_omega_an = delta_alphanu(alpha, nu)
    delta_gamma_an = delta_gamma_alphanu(alpha, nu)

    MU_AU_TO_Cm = 8.4783536255e-30  # C·m per a.u.
    
    matmul = (dipmat[0, nu] * MU_AU_TO_Cm) * (dipmat[nu, alpha] * MU_AU_TO_Cm)
    denm = -delta_omega_an + 1j*delta_gamma_an
    pref = matmul/denm

    rho2 = rho_2p_gf(t, t0, Tp, Te, E0_eV, alpha, nu)
    rhomf = rho_1p_mf(t, t0, Tp, Te, E0_eV, alpha, nu)
    rhogm = rho_1p_gm(t, t0, Tp, Te, E0_eV, nu)

    G_2phf = G_2ph(Tp, E0_eV, alpha)
    G_mff = G_mf(Tp, E0_eV, alpha, nu)
    G_gmf = G_gm(Tp, E0_eV, nu)

    phase_mff = phase_mf(t0, alpha, nu)
    phase_gmf = phase_gm(t, alpha, nu)

    totfunc = (G_2phf * rho2) + (phase_mff * G_mff * rhomf) + (phase_gmf * G_gmf * rhogm)
    return pref * totfunc 

def Xi_e_alpha(t, t0, Tp, Te, E0_eV, alpha):
    """
    Sum over intermediate states ν = 1..N_exc, ν != α.
    Assumes: alpha ∈ {1..N_exc}, ground (0) NOT included as intermediate.
    """
    if not (1 <= alpha <= N_exc):
        raise ValueError(f"alpha must be in 1..{N_exc}, got {alpha}")

    s = mp.mpc(0)
    for nu in range(1, N_exc+1):
        if nu == alpha:
            continue
        s += xisum(t, t0, Tp, Te, E0_eV, alpha, nu)
    return s

#def Xi_e_alpha(t, t0, Tp, Te, E0_eV, alpha):
#    """
#    Sum over intermediate states ν = 1..N_exc, ν != α.
#    Assumes: alpha ∈ {1..N_exc}, ground (0) NOT included as intermediate.
#    """
#    if not (1 <= alpha <= N_exc):
#        raise ValueError(f"alpha must be in 1..{N_exc}, got {alpha}")

#    s = mp.mpc(0)
#    for nu in range(1, 7):
#        if nu == alpha:
#            continue
#        s += xisum(t, t0, Tp, Te, E0_eV, alpha, nu)
#    return s    

# ---------- Definition of the Amplitude A_α ----------#
def A_alpha(t, t0, Tp, Te, E0_eV, alpha, A_q):
    """
    Finite-time transition amplitude A_α(t,t0) as in Eq. (5.3.6).
    Units:
      - Use a consistent system (e.g., angular frequencies in s^-1, times in s, etc.)
      - Dipoles d in appropriate (scalar) units; the prefactor matches your normalization.
    """
    omega0ev = omega0(E0_eV)
    wf_a = omega_f(alpha)
    gamma_fa = (1/tau_s[alpha])
    n = 1
    
    pref = - (mp.sqrt(2*mp.sqrt(mp.pi))*1j*omega0ev) / (hbar*eps0*n*cl*A_q)
    phase = mp.exp(-1j*(wf_a - 1j*gamma_fa/2)*(t * 1e-15))
    gate  = mp.sqrt((Tp * 1e-15)/(Te * 1e-15))
    Xi = Xi_e_alpha(t, t0, Tp, Te, E0_eV, alpha)
    return pref * phase * gate * Xi


#----------------- Definition of the population of the final state α ---------#

def p_alpha(t, t0, Tp, Te, E0_eV, alpha, A_q):
    a1 = A_alpha(t, t0, Tp, Te, E0_eV, alpha, A_q)
    result = a1 * mp.conj(a1)
    return np.complex128(result)


"""
Cross section
"""

def sigmae(Tp, Te, E0_eV, alpha, Ae):
    t00 = 2000
    tff = 1500

    pref = 2 * mp.sqrt(mp.pi)
    pref1 = (Tp * 1e-15) / (Te * 1e-15)
    pr1 = omega0(E0_eV)
    pr2 = hbar * eps0 * cl
    prepref = (pr1 / pr2)**2

    Xi = Xi_e_alpha(tff, t00, Tp, Te, E0_eV, alpha)
    mult = Xi * mp.conj(Xi)
    rs = pref * prepref * pref1 * (1/Ae) * mult
    return np.complex128(rs) * 10000


def sigmatotal(Tp, Te, E0_eV, Ae):
    total = 0  
    for alpha in range(1, N_exc + 1):
        total += sigmae(Tp, Te, E0_eV, alpha, Ae)
    return total


#---------------- Computations ----------------------------#

import multiprocessing as mpi
import time

# get the start time
st = time.time()

def compute_subinterval(energies_sub):
    return [sigmatotal(Tp=5, Te=63, E0_eV=en/2, Ae=900e-10) for en in energies_sub]

# Define the energy interval
energies = np.linspace(3.2, 5, 420)

# Split into 4 subintervals
num_workers = 14
sub_intervals = np.array_split(energies, num_workers)

# Create a multiprocessing pool
with mpi.Pool(processes=num_workers) as pool:
    results = pool.map(compute_subinterval, sub_intervals)

# Flatten results back into a single list
sig1 = [val for sublist in results for val in sublist]

print("Computation complete!")
sig1MOnp = np.array(sig1, dtype=np.complex128)
#print(sig1MOnp)
np.save(lvl1 + )
# get the end time
et = time.time()

# get the execution time
elapsed_time = et - st

print('Execution time: ', elapsed_time, 'seconds')
print('Execution time: ', elapsed_time/60, 'minutes')
print('Execution time: ', elapsed_time/3600, 'hours')
print('Execution time: ', elapsed_time/86400, 'days')








