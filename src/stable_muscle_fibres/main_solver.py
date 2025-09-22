import numpy as np
from scipy.integrate import solve_ivp

# Define RHS
def system_rhs(t, y, FM, segment_length, max_strain_rate, muscle_length, muscle_mass):
    """RHS for ODE system"""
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
def main_solver(total_length,
                total_stretch,
                noise_percent,
                n_masses,
                muscle_mass,
                FM,
                segment_length,
                strain_rate_naught,
                Tend,
                dt):
    """Main Solver"""
    muscle_length = total_length * total_stretch
    
    # Set initial positions
    y0 = np.linspace(0, muscle_length, n_masses + 1, endpoint=False)
    y0 = y0[1:] # Remove the initial point
    rng = np.random.default_rng(1234)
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

    
