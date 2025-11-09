"""ODE solver

A module containing a solver for the system of ODEs that characterizes
the dynamics of the multi-body muscle model discussed in

J. A. Almonacid Paredes. On the nonlinear elastodynamics of skeletal 
muscle tissue. PhD Thesis, Department of Mathematics, Simon Fraser 
University (2025). Available at: https://www.sfu.ca/~javiera/files/thesis-javier-almonacid-2025-06-24.pdf

Author
------
Javier A. Almonacid (javiera [at] sfu.ca)
Neuromuscular Mechanics Laboratory
Date: November 2025
"""
import numpy as np
from scipy.integrate import solve_ivp
from typing import Callable
from scipy.integrate._ivp.ivp import OdeResult

# Define RHS
def system_rhs(t: float, 
               y: np.ndarray,
               FM: Callable[[float, float | np.ndarray, float | np.ndarray], float | np.ndarray], 
               segment_length: np.ndarray, 
               max_strain_rate: float, 
               muscle_length: float, 
               muscle_mass: float) -> np.ndarray:
    """Right-hand side for ODE system

    Parameters
    ----------
    t : float
        Time step (seconds)
    y : np.ndarray
        Solution vector y = [u, v] containing each mass' displacement
        (u) and velocity (v).
    FM : callable
        Function defining the muscle's force. It must be callable as
        FM(tt, lm, vm), where "tt" is the time step, "lm" is the
        normalized muscle length, and "vm" is the normalized muscle
        velocity. FM(tt, lm, vm) must return a value in Newtons.
    segment_length : np.ndarray
        An array containing the length of each segment (contractile
        unit) in the model (metres).
    max_strain_rate : float
        Maximum contractile velocity of muscle (in 1/s).
    muscle_length : float
        Muscle's length (metres).
    muscle_mass : float
        Muscle's mass (kilograms).

    Returns
    -------
    np.ndarray
        Right-hand side of system of ODEs:
            u' = v
            v' = f(t,u,v)
    """
    N = (np.asarray(y).shape[0] + 2) // 2  # Result *must* be an integer
    x = y[:N-1]
    v = y[N-1:]

    # Create vector of stretches and strain rates for each segment
    lam = np.zeros((N,), dtype=float)
    eps = np.zeros((N,), dtype=float)

    lam[0] = x[0] / segment_length[0]
    eps[0] = v[0] / (segment_length[0] * max_strain_rate)

    for i in range(1,N-1):
        lam[i] = (x[i] - x[i-1]) / segment_length[i]
        eps[i] = (v[i] - v[i-1]) / (segment_length[i] * max_strain_rate)
    
    lam[-1] = (muscle_length - x[-1]) / segment_length[-1]
    eps[-1] = -v[-2] / (segment_length[-1] * max_strain_rate)

    # First half of RHS
    out_x = v.copy()

    # Second half of RHS
    out_v = np.empty(N-1, dtype=float)

    for i in range(N-1):
        F_right = FM(t, lam[i+1], eps[i+1])
        F_left = FM(t, lam[i], eps[i])
        out_v[i] = (F_right - F_left) / muscle_mass[i]  

    return np.concatenate([out_x, out_v])

# Main solver
def main_solver(total_length: float,
                total_stretch: float,
                noise_percent: float,
                n_masses: int,
                muscle_mass: float,
                FM: Callable[[float, float | np.ndarray, float | np.ndarray], float | np.ndarray],
                segment_length: np.ndarray,
                strain_rate_naught: float,
                Tend: float,
                dt: float) -> tuple[OdeResult, np.ndarray]:
    """Main ODE solver for an isometric contraction
    
    Parameters
    ----------
    total_length : float
        Muscle's optimal length (unstretched, metres)
    total_stretch : float
        Muscle's stretch (unitless). For unstreched muscle,
        total_stretch = 1.
    noise_percent : float
        Fraction of noise in system. This would alter the initial 
        length of the segments (contractile units) so that the 
        system is not in equilibrium and dynamics occur.
    n_masses: int
        Number of masses in the system.
    muscle_mass : float
        Muscle's mass (kilograms).
    FM : callable
        Function defining the muscle's force. It must be callable as
        FM(tt, lm, vm), where "tt" is the time step, "lm" is the
        normalized muscle length, and "vm" is the normalized muscle
        velocity. FM(tt, lm, vm) must return a value in Newtons.
    segment_length : np.ndarray
        An array containing the length of each segment (contractile
        unit) in the model (metres).
    strain_rate_naught : float
        Maximum contractile velocity of muscle (in 1/s).
    Tend : float
        Simulation end time (seconds).
    dt : float
        Time step size (seconds).

    Returns
    -------
    sol : OdeResult
        Solution object returned by scipy.integrate.solve_ivp.
    stretch: np.ndarray
        Matrix of segment (contractile unit) stretches (unitless), 
        with each column denoting a different time step.
    """
    # Define muscle length once stretched
    muscle_length = total_length * total_stretch
    
    # Set initial positions
    y0 = np.linspace(0, muscle_length, n_masses + 1, endpoint=False)
    y0 = y0[1:] # Remove the initial point
    rng = np.random.default_rng(1234) # Fix random seed for reproducibility
    y0 = y0 + (noise_percent / 100) * rng.standard_normal(n_masses)

    # Add initial velocities
    y0 = np.concatenate([y0, np.zeros(n_masses,)])

    # Solve system of ODEs
    sol = solve_ivp(
        fun=system_rhs,
        method='BDF',
        t_span=(0.0, Tend),
        t_eval=np.arange(0.0, Tend, dt),
        y0=y0,
        vectorized=False,
        args=(FM, segment_length, strain_rate_naught, muscle_length, muscle_mass)
    )
    
    # Compute segment stretches
    n_elements = n_masses + 1
    nt = np.shape(sol.t)[0]
    stretch = np.zeros((n_elements, nt))
    stretch[0,:] = sol.y[0,:] / segment_length[0]
    for i in range(1,n_masses):
        stretch[i,:] = (sol.y[i,:] - sol.y[i-1,:]) / segment_length[i]
    stretch[-1,:] = (muscle_length - sol.y[-1,:]) / segment_length[-1]

    return sol, stretch
