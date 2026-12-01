# Estimate the spectrum of SGWB with RJMCMC.
# CGB foreground is substracted in advance.
import numpy as np
from scipy.signal import windows, ShortTimeFFT
from scipy.interpolate import interp1d
import matplotlib.pyplot as plt
import logging
import h5py
from pathlib import Path
from mpi4py import MPI
import taijisgwb as tj
import tjsampler as ts
from progressbar import progressbar
from taijisgwb.utils import psd_from_omega
 
logging.basicConfig(level = logging.INFO, 
                    format = "%(asctime)s - %(levelname)s: %(message)s")
HOME_DIR = Path.home()
PROJ_DIR = HOME_DIR / "WorkSpace/taiji_gb"
PARENT_DIR = Path(__file__).parent
DATA_DIR = HOME_DIR / "WorkSpace/data/TDC-II"

# ============== MPI ================
comm = MPI.COMM_WORLD
nproc = comm.Get_size()
iproc = comm.Get_rank()

ts.random.seed(0)
seed = None
if iproc == 0:
    seed = ts.random.create_seeds(nproc)
seed = comm.scatter(seed)
ts.random.seed(seed)

# ============== Parameter settings ================
#samples
f_analow, f_anaupp = 1e-4, 5e-2
f_res = 1e-5
tperseg = 7. * 24 * 3600
#input & output
strain_file = DATA_DIR / "TDCII2-8_EQ.h5"
result_outdir = PARENT_DIR / "results/"
asd_img_name = "asd_nofg.png"
# ==============================

if iproc == 0:
    result_outdir.mkdir(parents=True, exist_ok=True)

# =============== Generate TDI variables ===============
#read and gen.
if iproc == 0:
    logging.info("Read simulation results.")
tdi_names = ["A", "E", "T"]
ntdi = len(tdi_names)
tdi_methods = tj.tdi.tdi_aet_from_tdi_x(tj.tdi.tdi_X2)

with h5py.File(strain_file, "r") as f:
    time = f["data"]["time"][()]
    strain_X2, strain_Y2, strain_Z2 = f["data"]["XYZ"][()] - f["data"]["foreground"][()] 

dt = time[1] - time[0]
fsample = 1. / dt
ndrop_points = int(2000 * fsample)

time = time[ndrop_points:-ndrop_points]
strain_AET2 = tj.tdi.aet_from_xyz(strain_X2, strain_Y2, strain_Z2)
strain_AET2 = [strain_AET2[i][ndrop_points:-ndrop_points]
              for i in range(ntdi)]

# =============== Binning & PSD estimation ===============
nperseg = int(tperseg * fsample)
nseg = len(time) // nperseg
tperseg = nperseg * dt
f_low = 1. / tperseg
nperbin = int(f_res / f_low)
f_est = np.arange(nperseg//2+1) * f_low
nbin = len(f_est) // nperbin
strain_segs = np.empty((ntdi, nseg, len(f_est)), dtype=complex)
if iproc == 0:
    logging.info(f"Cut into {nseg} segments, {tperseg/3600/24 :.1f} days per segment.")
    logging.info(f"Binning in frequency domain, {nperbin} per bin.")

win_array = windows.kaiser(M=nperseg, beta=14)
win_bw = nperseg * np.sum(win_array**2) / np.sum(win_array)**2
if iproc == 0:
    logging.info(f"Normalized equivalent noise bandwidth of window: {win_bw :.1f} bins.")

SFT = ShortTimeFFT(win_array, nperseg, fsample,
                   fft_mode="onesided", scale_to="psd")
for i, strain in enumerate(strain_AET2):
    strain_segs[i] = SFT.stft_detrend(strain, "constant",
                                        p0=0, p1=nseg, k_offset=nperseg//2).T
    # strain_chunk_analysed_[..., 1:-1 if nperseg%2 == 0 else None] *= 2

csd_est = np.conj(strain_segs[:, None, :, :]) * strain_segs[None, :, :, :]
csd_est = csd_est[..., :(nbin*nperbin)].reshape(ntdi, ntdi, nseg, -1, nperbin)
csd_est = np.mean(csd_est, axis=-1) * 2.
csd_est_sum = np.sum(csd_est, axis=2)
f_est = np.mean(f_est[:(nbin*nperbin)].reshape(-1, nperbin), axis=-1)

#choose [f_analow, f_anaupp].
mask = (f_est >= f_analow) & (f_est < f_anaupp)
f_est = f_est[mask]
f_res = f_est[1] - f_est[0]
csd_est_sum = csd_est_sum[..., mask]

#plot & notch.
def notch_mask(x, intervals):
    ans = np.ones_like(x, dtype=bool)
    for interval in intervals:
        idx = (x >= interval[0]) & (x < interval[1])
        ans[idx] = False
    return ans

f_notch = [
    # (2.85e-3, 3.3e-3),
    (2.35e-2, 2.65e-2), (4.7e-2, 5.2e-2),
]
if iproc == 0:
    for i in range(ntdi):
        plt.loglog(f_est, (csd_est_sum[i, i].real / nseg)**.5, label=tdi_names[i])
    for interval in f_notch:
        plt.axvspan(*interval, color="grey", alpha=.5)
    plt.grid()
    plt.xlabel("Frequency")
    plt.ylabel("ASD")
    plt.legend()
    plt.title("Average ASD of TDI variables")
    plt.savefig(PARENT_DIR / asd_img_name, bbox_inches="tight", dpi=300)
    plt.close()

mask = notch_mask(f_est, f_notch)
f_est = f_est[mask]
nf_est = len(f_est)
csd_est_sum = csd_est_sum[..., mask]

# ============== ORF & noise PSD ================
if iproc == 0:
    logging.info("Calculating ORF and noise PSD.")
orbit = tj.orbit.EqualArmOrbit()
taiji = tj.interferometer.Interferometer(orbit)

acc_corr_factor = np.empty((ntdi, ntdi, 6, nf_est), dtype=complex)
ro_corr_factor = np.empty((ntdi, ntdi, 6, nf_est), dtype=complex)
for i in range(ntdi):
    acc_corr_factor[i, i] = taiji.calc_noise_acc_corr_factor(f_est, 0., tdi_methods[i]).to_array
    ro_corr_factor[i, i] = taiji.calc_noise_ro_corr_factor(f_est, 0., tdi_methods[i]).to_array
    for j in range(i+1, ntdi):
        acc_corr_factor[i, j] = taiji.calc_noise_acc_corr_factor(f_est, 0., tdi_methods[i], tdi_methods[j]).to_array
        acc_corr_factor[j, i] = np.conj(acc_corr_factor[i, j])
        ro_corr_factor[i, j] = taiji.calc_noise_ro_corr_factor(f_est, 0., tdi_methods[i], tdi_methods[j]).to_array
        ro_corr_factor[j, i] = np.conj(ro_corr_factor[i, j])

spectrum_acc = tj.noise.TaijiNoisePSD.calc_psd_acc(f_est, 1.)
spectrum_ro = tj.noise.TaijiNoisePSD.calc_psd_ro(f_est, 1.)

orf = np.empty((ntdi, ntdi, nf_est), dtype=complex)
if iproc == 0:
    for i in range(ntdi):
        orf[i, i] = taiji.calc_orf(f_est, 0., tdi_methods[i])
        for j in range(i+1, ntdi):
            orf_ = taiji.calc_orf(f_est, 0., tdi_methods[i], tdi_methods[j])
            orf[i, j] = orf_ 
            orf[j, i] = np.conj(orf_)
comm.Barrier()
comm.Bcast(orf, root=0)

# ============== MCMC ================
# -------------- Priors ----------------
log_f_est = np.log10(f_est)

priors_ne = ts.prior.Prior({})
for i in range(6):
    priors_ne[f"acc_{i+1}"] = ts.prior.Uniform(.75*3e-15, 1.25*3e-15)
for i in range(6):
    priors_ne[f"ro_{i+1}"] = ts.prior.Uniform(.75*8e-12, 1.25*8e-12)
priors_ne["log_omegal"] = ts.prior.Uniform(-14, -9)
priors_ne["log_omegar"] = ts.prior.Uniform(-14, -9)
priors_ne = ts.prior.ModelPrior({"_": (1., priors_ne)})

def add_suffix_to_dict(d, suffix):
    ans = {}
    for key in d:
        ans[key+suffix] = d[key]
    return ans

def create_nested_model_prior(model, min_nnest, max_nnest, basic_prior):
    ans = {}
    prior_dict = {}
    prior_model = 1. / (max_nnest - min_nnest + 1)

    for i in range(max_nnest + 1):
        if i > 0:
            prior_dict |= add_suffix_to_dict(basic_prior, f"_{i}")
        if i >= min_nnest:
            ans[f"{model}_{i}"] = (prior_model, prior_dict.copy())

    return ts.prior.ModelPrior(ans)

basic_priors_k = {"log_f": ts.prior.Uniform(log_f_est[0], log_f_est[-1]), "log_omega": ts.prior.Uniform(-14, -9)}
priors_k = create_nested_model_prior("knots", 1, 16, basic_priors_k)

# priors = [priors_ne, priors_k]

# -------------- Likelihood ----------------
def create_omega_interp_fun(knot, edge):
    log_f_interp = np.concatenate(([np.log10(f_analow)], knot[:, 0], [np.log10(f_anaupp)]))
    log_omega_interp = np.concatenate(([edge[0]],
                                        knot[:, 1], [edge[1]]))
    interp_fun = interp1d(log_f_interp, log_omega_interp, kind="quadratic", assume_sorted=False)
    return interp_fun

class NeLikelihood:
    def calc_log_likelihood(self, state):
        a_acc = state.params[:6]
        a_ro = state.params[6:12]

        psd_acc = a_acc[:, None]**2 * spectrum_acc
        noise_csd_hypo = np.sum(psd_acc*acc_corr_factor, axis=2)
        psd_ro = a_ro[:, None]**2 * spectrum_ro
        noise_csd_hypo += np.sum(psd_ro*ro_corr_factor, axis=2)
        state.noise_csd_hypo = noise_csd_hypo

        knots = self.state_buf.params.reshape((-1, 2))
        edges = state.params[12:]
        omega_interp_fun = create_omega_interp_fun(knots, edges)
        log_omega_hypo = omega_interp_fun(log_f_est)
        if log_omega_hypo.min() < -14. or log_omega_hypo.max() > -9.:
            return -1e50

        csd_hypo = noise_csd_hypo + orf * psd_from_omega(f_est, 10**log_omega_hypo)

        csd_hypo = np.moveaxis(csd_hypo, -1, 0)
        inv_csd_hypo = np.linalg.inv(csd_hypo)
        inv_csd_hypo = np.moveaxis(inv_csd_hypo, 0, -1)
        ll_exp = -nperbin * np.sum(csd_est_sum * inv_csd_hypo).real
        ll_coef = -nperbin * nseg * np.sum(np.log(np.linalg.det(csd_hypo).real))

        ll = ll_exp + ll_coef
        ll /= win_bw
        return ll

class KLikelihood:
    def calc_log_likelihood(self, state):
        knots = state.params.reshape((-1, 2))
        edges = self.state_buf.params[12:]
        omega_interp_fun = create_omega_interp_fun(knots, edges)
        log_omega_hypo = omega_interp_fun(log_f_est)
        if log_omega_hypo.min() < -14. or log_omega_hypo.max() > -9.:
            return -1e50

        csd_hypo = self.state_buf.noise_csd_hypo + orf * psd_from_omega(f_est, 10**log_omega_hypo)

        csd_hypo = np.moveaxis(csd_hypo, -1, 0)
        inv_csd_hypo = np.linalg.inv(csd_hypo)
        inv_csd_hypo = np.moveaxis(inv_csd_hypo, 0, -1)
        ll_exp = -nperbin * np.sum(csd_est_sum * inv_csd_hypo).real
        ll_coef = -nperbin * nseg * np.sum(np.log(np.linalg.det(csd_hypo).real))

        ll = ll_exp + ll_coef
        ll /= win_bw
        return ll
        
likelihood_ne = NeLikelihood()
likelihood_k = KLikelihood()

# -------------- Move ----------------
nwalker = 32
move_ne = ts.move.StretchMove(14, nwalker, comm=comm.Dup())

def create_nested_within_move(model, min_nnest, max_nnest, basic_var):
    ans = {}
    for i in range(min_nnest, max_nnest+1):
        ans[f"{model}_{i}"] = ts.move.GaussianMHMove(np.array(basic_var*i))
    return ans

basic_var = [.01**2, .006**2]
within_move = create_nested_within_move("knots", 1, 16, basic_var)
between_move = ts.move.NestedRJMove("knots", 2, 1, 16, ts.prior.Prior(basic_priors_k))
move_k = ts.move.ModelMove(within_move, between_move)

# moves = [move_ne, move_k]
# -------------- Temp ----------------
ntemp = 8
temp = ts.temp.Temperature(comm, nwalker, betas=np.logspace(0, -(ntemp-1)*np.log10(1.5), ntemp))

# -------------- Sampler ---------------
class MySampler(ts.sampler.SerialSamplers):
    def draw_sample(self, states0, nstep, thin):
        if thin < 1:
            raise ValueError("thin must be greater than 0.")
        states = states0

        step_iter = range(nstep)
        if self.iproc == 0:
            step_iter = progressbar(step_iter)

        for _ in step_iter:
            for _ in range(thin):
                for i, sampler in enumerate(self.samplers):
                    log_posterior = states[i].log_prior + self.temp.calc_temp_log_likelihood(states[i].log_likelihood)
                    states[i], _, _ = sampler.move.propose(states[i], log_posterior, sampler)
                    states[(i+1)%self.nsampler].log_likelihood = states[i].log_likelihood
                    self.samplers[(i+1)%self.nsampler].likelihood.state_buf = states[i]
                self.temp.swap(states[i].log_likelihood)
            yield states

sampler_ne = ts.sampler.Sampler(priors_ne, likelihood_ne, move_ne, temp, outfile=result_outdir/"rj_nofg_ne.h5")
sampler_k = ts.sampler.Sampler(priors_k, likelihood_k, move_k, temp, outfile=result_outdir/"rj_nofg_k.h5")
sampler = MySampler([sampler_ne, sampler_k])

# -------------- Initial State ----------------
state0_ne = priors_ne.draw_sample()
state0_k = priors_k.draw_sample()
likelihood_ne.state_buf = state0_k
likelihood_k.state_buf = state0_ne
states0 = [state0_ne, state0_k]

# -------------- Run ----------------
nstep = 600
nburn = 2500
thin = 35

sampler.run(states0, nstep, nburn, thin)