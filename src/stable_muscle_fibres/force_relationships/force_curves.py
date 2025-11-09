"""Library of muscle force relationships

Provides functions for computing the muscle's active and passive
force-length relationships, as well as the force-velocity curve.
This is a Python module based on Matlab codes available at:
https://github.com/sfu-nml/force-relationships

Author
------
Javier A. Almonacid (javiera [at] sfu.ca)
Neuromuscular Mechanics Laboratory
Date: November 2025
"""
import numpy as np
from scipy.interpolate import PPoly

def force_length_active(lm: float | np.ndarray) -> float | np.ndarray:
    """Muscle's active force-length relationship
    
    Parameters
    ----------
    lm : float or np.ndarray
        Normalized muscle length (unitless).
    
    Returns
    -------
    float or np.ndarray
        Normalized active (contractile element) force (unitless).

    """
    # This force curve is a cubic-spline-version of the Bezier curve
    # used in:
    # S. A. Ross and J. M. Wakeling, Muscle shortening velocity 
    # depends on tissue inertia and level of activation during 
    # submaximal contractions, Biology letters, 12 (2016), p. 20151041
    breaks = np.array([0.4, 0.6, 0.7, 0.9, 0.95, 1.0, 1.05, 1.1, 1.2, 1.4, 1.7], dtype=float)
    coefs1 = np.array([
        [16.259503978133203,   2.735529341631617,  0.0,                 0.0],
        [-71.836425974870309, 12.491231728511549,  3.045352214028630,   0.239497205490330],
        [ 7.352394082403461,  -9.059696063949545,  3.388505780484831,   0.597108318203438],
        [11.676118591227354,  -4.648259614507474,  0.646914644793428,   0.971240784401651],
        [ 2.669947974060276,  -2.896841825823377,  0.269659572776886,   0.993425382428957]
        ], dtype=float)
    coefs2 = 1e+02 * np.array([
        [1.854077287735724,  -0.300691062000074,   0.0,                 0.01],
        [0.029583377497772,  -0.022579468839716,  -0.016163526541990,   0.009480032005967],
        [0.073333594303432,  -0.018141962215050,  -0.018199598094728,   0.008619104928955],
        [0.011628331608429,   0.003858116075980,  -0.019627982708635,   0.006691059091635],
        [0.037734323928180,   0.010835115041038,  -0.016689336485231,   0.003012813845815]
        ], dtype=float)
    coefs = np.vstack([coefs1, coefs2]) 
    pp = PPoly(c=coefs.T, x=breaks)

    lm = np.asarray(lm, dtype=float) # Ensures proper treatment if lm is an array
    vals = pp(lm)
    out = np.zeros_like(vals, dtype=float)
    idx = (lm > 0.4) & (lm < 1.7)
    out[idx] = vals[idx]
    return out

def force_length_passive(lm: float | np.ndarray) -> float | np.ndarray:
    """Muscle's passive force-length relationship

    Parameters
    ----------
    lm : float or np.ndarray
        Normalized muscle length (unitless).

    Returns
    -------
    float or np.ndarray
        Normalized passive (parallel elastic element) force (unitless).
    """
    # This force curve is a cubic-spline-version of the Bezier curve
    # used in:
    # S. A. Ross and J. M. Wakeling, Muscle shortening velocity 
    # depends on tissue inertia and level of activation during 
    # submaximal contractions, Biology letters, 12 (2016), p. 20151041
    breaks = np.array([0.7, 1.0, 1.12, 1.35, 1.47, 1.65], dtype=float)
    coefs = np.array([
        [ 0.637060830086836,  0.073923898304570,  0.000706083692037,  0.0],
        [ 1.239310246326852,  0.647278645382723,  0.217066846798224,  0.024065618367367],
        [ 7.439238099165129,  1.093430334060392,  0.425951924331398,  0.061575980582318],
        [-18.101815949507746, 6.226504622484336,  2.109536964336685,  0.307900597802876],
        [ -3.080909312121400,-0.290149119338448,  2.821899624714191,  0.619426762126303]
    ], dtype=float)
    pp = PPoly(c=coefs.T, x=breaks, extrapolate=True)
    
    # Evaluate everything below lm=1.65
    lm = np.asarray(lm, dtype=float)
    vals = pp(lm)
    out = np.zeros_like(vals, dtype=float)
    idx1 = (lm > 0.7) & (lm < 1.65)
    out[idx1] = vals[idx1]

    # Evaluate things above lm=1.65 (if any). The FL curve is assumed
    # to continue linearly with the same slope as at the end point.
    m = 2.821899624714191 # third coefficient in the last piece of the spline
    idx2 = lm >= 1.65
    out[idx2] = m * (lm[idx2]-1.65) + pp(1.65)

    return out

def force_velocity(vm: float | np.ndarray) -> float | np.ndarray:
    """Muscle's force-velocity relationship

    Parameters
    ----------
    vm : float or np.ndarray
        Normalized muscle velocity (unitless).

    Returns
    -------
    float or np.ndarray
        Normalized force due to the velocity of muscle (unitless).
    """
    # This force curve is a cubic-spline-version of the Bezier curve
    # used in:
    # S. A. Ross and J. M. Wakeling, Muscle shortening velocity 
    # depends on tissue inertia and level of activation during 
    # submaximal contractions, Biology letters, 12 (2016), p. 20151041
    breaks = np.array([
        -1.0, -0.6, -0.4, -0.3, -0.15, -0.1, -0.05, 0.0, 0.007, 0.01,
        0.015, 0.02, 0.03, 0.04, 0.07, 0.12, 0.2, 0.3, 0.4, 0.6, 1.0
    ], dtype=float)
    coefs1 = 1e2 * np.array([
        [0.002206240183587,  0.001808952006484,  0.001697987124267,  0.0],
        [0.008096422042891,  0.004456440226788,  0.004204144017575,  0.001109826542494],
        [0.013524055316728,  0.009314293452522,  0.006958290753437,  0.002193684331423],
        [0.056497706143096,  0.013371510047540,  0.009226871103444,  0.002996180396609],
        [0.338194160622275,  0.038795477811933,  0.017051919282365,  0.004871749796428],
        [0.295352581110818,  0.089524601905274,  0.023467923268225,  0.005863608725154],
        [5.087355363989903,  0.133827489071898,  0.034635527817084,  0.007297735465967],
    ], dtype=float)
    coefs2 = 1e5 * np.array([
        [ 1.437133685028023, -0.002046150764995,  0.000087451681247, 0.000010000000000],
        [-7.059052497088151,  0.028133656620594,  0.000270064222237, 0.000011004837235],
        [ 2.348188567039183, -0.035397815853200,  0.000248271744539, 0.000011877638394],
        [-0.146957339946395, -0.000174987347612,  0.000070407728535, 0.000012527575291],
        [ 0.068067324967741, -0.002379347446808,  0.000057636054563, 0.000012856869583],
        [ 0.001172391843875, -0.000337327697776,  0.000030469303117, 0.000013263362709],
        [ 0.002570614190590, -0.000302155942459,  0.000024074466714, 0.000013535495362],
        [ 0.000265516427457, -0.000070800665306,  0.000012885768482, 0.000014055195598],
        [ 0.000083310105329, -0.000030973201188,  0.000007797075157, 0.000014555671913],
        [ 0.000016991552999, -0.000010978775909,  0.000004440916989, 0.000015023864211],
        [ 0.000008421296555, -0.000005881310009,  0.000002754908397, 0.000015375159704],
        [ 0.000002993309526, -0.000003354921042,  0.000001831285292, 0.000015600258740],
        [ 0.000000839978306, -0.000001558935327,  0.000000848514018, 0.000015856265433],
    ], dtype=float)
    coefs = np.vstack([coefs1, coefs2])
    pp = PPoly(c=coefs.T, x=breaks, extrapolate=False)

    vm = np.asarray(vm, dtype=float)
    out = np.zeros_like(vm, dtype=float)

    mid = (vm > -1.0) & (vm < 1.0)
    if np.any(mid):
        out[mid] = pp(vm[mid])

    right = (vm >= 1.0)
    if np.any(right):
        out[right] = float(pp(1.0))
    
    # left remains as zero
    return out