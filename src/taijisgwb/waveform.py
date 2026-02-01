#Energy spectrum of SGWB.
import numpy as np
from scipy.special import sph_harm_y
from healpy import nside2npix, ang2pix
from .constants import PI_2

def calc_omega_powerlaw(freq, omega0, alpha, freq0=1e-3):
    """Normalized spectrum of power law SGWB.
    
    Parameters
    ----------
    freq : np.ndarray or float
        Frequency.
    omega0 : float
        Strength at reference frequency.
    alpha : float
        Exponent.
    freq0 : float
        Reference frequency.
    """
    ans = omega0 * (freq / freq0)**alpha
    return ans

def calc_omega_dbpowerlaw(freq, amp_pt, f_pt, rb, b):
    """Normalized spectrum of double broken power law SGWB.
    
    Used for phase transition.

    Parameters
    ----------
    freq : np.ndarray or float
        Frequency.
    amp_pt : float
        Amplitude at peak frequency.
    f_pt : float
        Peak frequency.
    """
    s = freq / f_pt
    rb4 = rb**4
    bplus4 = b + 4
    m = (9 * rb4 + b) / (rb4 + 1)
    ans = amp_pt * s**9 * ((1 + rb4) / (rb4 + s**4))**((9-b)/4) * (
        bplus4 / (bplus4 - m + m * s**2))**(bplus4/2)
    return ans

# def calc_mean_invsq_gbldist_pixel(ldist, longitude, latitude, nside):
#     """Mean of inverse squared luminosity distance of GB under pixel basis.
#     """
#     ngb = len(ldist)
#     pix = ang2pix(nside, PI_2-latitude, longitude)

#     ans_pix = ...
#     ans_mean = ...
#     return ans_mean, ans_pix


# def calc_mean_invsq_gbldist_sph(ldist, longitude, latitude, l, m):
#     """Conditional mean of inverse squared luminosity distance of GB in spherical harmonics.
    
#     Parameters
#     ----------
#     ldist : np.ndarray
#         Luminosity distance of GB samples.
#     longitude : np.ndarray
#         Ecliptic longitude of GB samples.
#     latitude : np.ndarray
#         Ecliptic latitude of GB samples.
#     l : int
#         Degree of the harmonic.
#     m : int
#         Order of the harmonic.

#     Returns
#     -------
#     np.ndarray    
#     """
#     theta = PI_2 - latitude
#     sph_lm_conj = np.conj(sph_harm_y(l, m, theta, longitude))
#     ans = np.mean(sph_lm_conj * ldist**-2)
#     return ans