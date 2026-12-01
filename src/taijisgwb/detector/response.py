import numpy as np
from scipy.interpolate import interp1d

from .constants import SC_LABELS, LMOSA_LABELS, MOSA_LABELS
from ..constants import PI_2, PI, TWOPI, C
from ..utils import calc_sphere_frame
from .tdi import TDI, calc_delayop_factor

class Response:
    """Basic TDI reponse to GW signal.
    
    Parameters
    ----------
    orbit : Orbit
    tdis : list of TDI
    """
    def __init__(self, orbit, tdis):
        self.orbit = orbit

        def ensure_tdi(obj):
            if isinstance(obj, dict):
                return TDI(obj)
            if isinstance(obj, TDI):
                return obj
            raise TypeError(f"Cannot convert {type(obj)} to TDI")
        
        if isinstance(tdis, (dict, TDI)):
            self.tdis = [ensure_tdi(tdis)]
        else:
            self.tdis = [ensure_tdi(tdi) for tdi in tdis]

        self.nchannel = len(self.tdis)

class NoiseResponse(Response):
    """TDI PSD of instrumental noise.
    
    Parameters
    ----------
    ifo_psd : InterferometerNoisePSD
    t : np.ndarray or float
    """
    def __init__(self, orbit, tdis, ifo_psd, f, t):
        super().__init__(orbit, tdis)
        self.ifo_psd = ifo_psd
        self._f = f
        self._t = t
        ltt = self.orbit.calc_ltt(t)
        self.delay_factor = calc_delayop_factor(f, ltt)
        self.polyop_factors = [tdi.calc_polyop_factor(f, ltt) for tdi in self.tdis]

    @property
    def acc_factor(self):
        factor =  [polyop_factor + polyop_factor.reverse * self.delayop_factor.reverse
                   for polyop_factor in self.polyop_factors]
        return factor

    def calc_acc_corr_factor(self):
        ...

    @property
    def ro_factor(self):
        return self.polyop_factors

    def calc_ro_corr_factor(self):
        ...

class SGWBResponse(Response):
    """TDI PSD of SGWB."""
    def __init__(self, orbit, tdis):
        super().__init__(orbit, tdis)

class GBFastResponse(Response):
    """TDI response to GB waveform."""
    def __init__(self, orbit, tdis, t, nsparse=512):
        super().__init__(orbit, tdis)
        self.t = t
        self.nsample = len(t)
        self.dt = t[1] - t[0]
        self.tspan = self.nsample * self.dt
        self.nsparse = nsparse

        self.t_sparse = np.linspace(t[0], t[0]+self.tspan, num=nsparse+1)
        self.t_sparse2 = self.t_sparse**2
        self.t_sparse3 = self.t_sparse**3
        self.dt_sparse = self.t_sparse[1] - self.t_sparse[0]

        ltt = orbit.calc_ltt(self.t_sparse)
        sc_pos = orbit.calc_sc_position(self.t_sparse)
        vec_arm = sc_pos - sc_pos.cyclic
        self.vec_u = {sc: vec_arm[sc] / np.linalg.norm(vec_arm[sc], axis=-1, keepdims=True)
                      for sc in SC_LABELS}

        self.delay_t = []
        self.delay_ltt = []
        self.delay_sc_s_pos = []
        self.delay_sc_r_pos = []
        for tdi in self.tdis:
            delay_t_dict = {}
            delay_ltt_dict = {}
            delay_sc_s_pos_dict = {}
            delay_sc_r_pos_dict = {}
            for mosa, poly in tdi.polynomials.items():
                delay_t_dict[mosa] = []
                delay_ltt_dict[mosa] = []
                delay_sc_s_pos_dict[mosa] = []
                delay_sc_r_pos_dict[mosa] = []
                for coef, ops in poly.polynomial:
                    delay_t_dict_ = np.zeros_like(self.t_sparse)
                    for op in ops:
                        delay_t_dict_ += ltt[op]
                    delay_t_dict[mosa].append(delay_t_dict_)
                    t_sparse_delayed = self.t_sparse - delay_t_dict_
                    delay_ltt_dict_ = orbit.ltt_interp[mosa](t_sparse_delayed)
                    delay_ltt_dict[mosa].append(delay_ltt_dict_)
                    delay_sc_s_pos_dict[mosa].append(orbit.sc_position_interp[mosa[1]](t_sparse_delayed))
                    delay_sc_r_pos_dict[mosa].append(orbit.sc_position_interp[mosa[0]](t_sparse_delayed))
            self.delay_t.append(delay_t_dict)
            self.delay_ltt.append(delay_ltt_dict)
            self.delay_sc_s_pos.append(delay_sc_s_pos_dict)
            self.delay_sc_r_pos.append(delay_sc_r_pos_dict)

    def calc_response_td(self, amp, f0, fdot0, phase0, 
                      inclination, psi, latitude, longitude):
        vec_n, vec_theta, vec_phi = calc_sphere_frame(PI_2-latitude, longitude)
        """Calculate TDI response in time domain.
        
        Parameters
        ----------
        amp : float or np.ndarray
        f0 : float or np.ndarray
        fdot0 : float or np.ndarray
        phase0 : float or np.ndarray
        inclination : float or np.ndarray
        psi : float or np.ndarray
        latitude : float or np.ndarray
        longitude : float or np.ndarray
        """
        psi2 = 2 * psi
        sin2psi = np.sin(psi2)
        cos2psi = np.cos(psi2)
        cos_inc = np.cos(inclination)
        ampp = 1 + cos_inc**2
        ampc = 2 * cos_inc

        fddot0 = 11.0 / 3.0 * fdot0 ** 2 / f0
        dddphi_gw = TWOPI * fddot0
        ddphi_gw = TWOPI * fdot0 + np.multiply.outer(self.t_sparse, dddphi_gw)
        dphi_gw = TWOPI * (f0 + np.multiply.outer(self.t_sparse, fdot0) + .5 * np.multiply.outer(self.t_sparse2, fddot0))
        phi_gw = TWOPI * np.multiply.outer(self.t_sparse, f0) + \
                    PI * np.multiply.outer(self.t_sparse2, fdot0) + PI/3 * np.multiply.outer(self.t_sparse3, fddot0) + phase0

        amp_slow = {}
        for mosa in LMOSA_LABELS:
            sc = mosa[0]
            thetadotu = np.tensordot(self.vec_u[sc], vec_theta, axes=(-1,-1))
            phidotu = np.tensordot(self.vec_u[sc], vec_phi, axes=(-1,-1))
            ndotu = np.tensordot(self.vec_u[sc], vec_n, axes=(-1,-1))
            xip = thetadotu**2 - phidotu**2
            xic = 2 * thetadotu * phidotu
            ep = -cos2psi * xip + sin2psi * xic
            ec =  sin2psi * xip + cos2psi * xic     # source frame
            numtr = .5 * (ampp * ep - 1j * ampc * ec)
            amp_slow[mosa] = numtr / (1 + ndotu)
            amp_slow[mosa[::-1]] = numtr / (1 - ndotu)
        
        ans = []
        for c in range(self.nchannel):
            slow_response = np.zeros_like(phi_gw, dtype=np.complex128)
            for mosa in MOSA_LABELS:
                sc = mosa[0]
                slow_phase = 0.j
                for i, (coef, _) in enumerate(self.tdis[c][mosa].polynomial):
                    d_s = np.moveaxis(self.delay_t[c][mosa][i] - np.tensordot(vec_n, self.delay_sc_s_pos[c][mosa][i], axes=(-1,-1)) / C + 
                                    self.delay_ltt[c][mosa][i], -1, 0)
                    d_r = np.moveaxis(self.delay_t[c][mosa][i] - np.tensordot(vec_n, self.delay_sc_r_pos[c][mosa][i], axes=(-1,-1)) / C, 
                                    -1, 0)
                    dphi_s = d_s * (-dphi_gw + .5 * d_s * (ddphi_gw - dddphi_gw * d_s / 3))
                    dphi_r = d_r * (-dphi_gw + .5 * d_r * (ddphi_gw - dddphi_gw * d_r / 3))
                    slow_phase += coef * (np.exp(1j*dphi_s) - np.exp(1j*dphi_r)) 
                slow_response += amp_slow[mosa] * slow_phase
                
            amp_sparse = amp * np.abs(slow_response)
            phase_sparse = np.unwrap(np.angle(slow_response), axis=0) + phi_gw
            amp_response = interp1d(self.t_sparse, amp_sparse, axis=0, fill_value="extrapolate")(self.t)
            phase_response = interp1d(self.t_sparse, phase_sparse, axis=0, fill_value="extrapolate")(self.t)
            ans.append(amp_response * np.cos(phase_response))
        ans = np.array(ans)
        return ans

    def calc_response_fd(self, amp, f0, fdot0, phase0, 
                      inclination, psi, latitude, longitude):
        vec_n, vec_theta, vec_phi = calc_sphere_frame(PI_2-latitude, longitude)
        """Calculate TDI response in frequency domain.
        
        Parameters
        ----------
        amp : float or np.ndarray
        f0 : float or np.ndarray
        fdot0 : float or np.ndarray
        phase0 : float or np.ndarray
        inclination : float or np.ndarray
        psi : float or np.ndarray
        latitude : float or np.ndarray
        longitude : float or np.ndarray
        """
        psi2 = 2 * psi
        sin2psi = np.sin(psi2)
        cos2psi = np.cos(psi2)
        cos_inc = np.cos(inclination)
        ampp = 1 + cos_inc**2
        ampc = 2 * cos_inc

        fddot0 = 11.0 / 3.0 * fdot0 ** 2 / f0
        dddphi_gw = TWOPI * fddot0
        ddphi_gw = TWOPI * fdot0 + np.multiply.outer(self.t_sparse, dddphi_gw)
        dphi_gw = TWOPI * (f0 + np.multiply.outer(self.t_sparse, fdot0) + .5 * np.multiply.outer(self.t_sparse2, fddot0))
        phi_gw = TWOPI * np.multiply.outer(self.t_sparse, f0) + \
                    PI * np.multiply.outer(self.t_sparse2, fdot0) + PI/3 * np.multiply.outer(self.t_sparse3, fddot0) + phase0

        amp_slow = {}
        for mosa in LMOSA_LABELS:
            sc = mosa[0]
            thetadotu = np.tensordot(self.vec_u[sc], vec_theta, axes=(-1,-1))
            phidotu = np.tensordot(self.vec_u[sc], vec_phi, axes=(-1,-1))
            ndotu = np.tensordot(self.vec_u[sc], vec_n, axes=(-1,-1))
            xip = thetadotu**2 - phidotu**2
            xic = 2 * thetadotu * phidotu
            ep = -cos2psi * xip + sin2psi * xic
            ec =  sin2psi * xip + cos2psi * xic     # source frame
            numtr = .5 * (ampp * ep - 1j * ampc * ec)
            amp_slow[mosa] = numtr / (1 + ndotu)
            amp_slow[mosa[::-1]] = numtr / (1 - ndotu)
        
        ans = []
        for c in range(self.nchannel):
            slow_response = np.zeros_like(phi_gw, dtype=np.complex128)
            for mosa in MOSA_LABELS:
                sc = mosa[0]
                slow_phase = 0.j
                for i, (coef, _) in enumerate(self.tdis[c][mosa].polynomial):
                    d_s = np.moveaxis(self.delay_t[c][mosa][i] - np.tensordot(vec_n, self.delay_sc_s_pos[c][mosa][i], axes=(-1,-1)) / C + 
                                    self.delay_ltt[c][mosa][i], -1, 0)
                    d_r = np.moveaxis(self.delay_t[c][mosa][i] - np.tensordot(vec_n, self.delay_sc_r_pos[c][mosa][i], axes=(-1,-1)) / C, 
                                    -1, 0)
                    dphi_s = d_s * (-dphi_gw + .5 * d_s * (ddphi_gw - dddphi_gw * d_s / 3))
                    dphi_r = d_r * (-dphi_gw + .5 * d_r * (ddphi_gw - dddphi_gw * d_r / 3))
                    slow_phase += coef * (np.exp(1j*dphi_s) - np.exp(1j*dphi_r)) 
                slow_response += amp_slow[mosa] * slow_phase
                
            amp_sparse = amp * np.abs(slow_response)
            phase_sparse = np.unwrap(np.angle(slow_response), axis=0) + phi_gw
            carrier_freq_idx = (dphi_gw[self.nsparse//2] / TWOPI * self.tspan).astype(np.int32)
            # carrier_phase = dphi_gw[513//2] * t_sparse
            start_idx = carrier_freq_idx - self.nsparse // 2
            carrier_phase = TWOPI / self.tspan * np.multiply.outer(self.t_sparse, carrier_freq_idx)
            heterodyne_response = amp_sparse * np.exp(1j * (phase_sparse - carrier_phase)) / 2.
            ans.append(np.fft.fftshift(np.fft.fft(heterodyne_response[:-1], axis=0), axes=0) * self.dt_sparse)
        ans = np.array(ans)
        return ans, start_idx