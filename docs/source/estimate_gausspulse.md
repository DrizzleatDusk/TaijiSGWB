# Estimate Gaussian Pulse

```python
from pathlib import Path
import numpy as np
import h5py
from mpi4py import MPI
from taijisgwb.constants import TWOPI
from taijisgwb.inference.prior import Uniform, PriorDict
from taijisgwb.inference.move import GaussianMHMove
from taijisgwb.inference.likelihood import ParallelLikelihood
from taijisgwb.inference.sampler import Sampler
from taijisgwb import random

PROJ_DIR = Path("/home/yang/WorkSpace/taiji_data_challenge_sgwb")   # Replace with your work directory
PARENT_DIR = Path(__file__).parent
```

In this tutorial, we treat the amplitude of noise as a known value and estimate gaussian pulses only.
Firstly, let's define some useful variables and read dataset.

```python
# ============== Parameters ===============
nsample = 1000
npulse = 4

noise_sigma_inj = 1.
pulse_amps_inj = np.array([2., 3., 4., 5.])
pulse_mus_inj = 250. * np.arange(npulse) + 125.
pulse_sigmas_inj = np.array([20., 30., 40., 50.])

dataset_filepath = PROJ_DIR / "data/gauss_pulses.h5"
result_filepath = PARENT_DIR / "results/mcmc_bin_mpi.h5"

nproc = MPI.COMM_WORLD.Get_size()
procid = MPI.COMM_WORLD.Get_rank()

random.seed(procid)

# ============== Read dataset ===============
with h5py.File(dataset_filepath, "r") as f:
    noise = f["strain"]["noise"][()]
    signal = f["strain"]["signal"][()]

idxs = np.arange(nsample)
strain = noise + signal

my_idxs = np.arange(250) + 250 * procid
my_strain = strain[my_idxs]

# ============== MCMC ===============
# -------------- Prior ---------------
priors = PriorDict({
    "amp": Uniform(1.5, 5.5),
    "mu": Uniform(10., 990),
    "sigma": Uniform(10., 60.)
})

# -------------- Likelihood ---------------
def calc_signal(my_idxs, amp, mu, sigma):
    ans = amp * np.exp(-(my_idxs - mu)**2 / 2 / sigma**2)
    return ans

class PulseLikelihood(ParallelLikelihood):
    def __init__(self, my_idxs, my_strain, comm):
        self.my_idxs = my_idxs
        self.my_strain = my_strain
        super(PulseLikelihood, self).__init__(comm)

    def calc_log_likelihood(self, sample):
        amp, mu, sigma = sample
        signal_hypo = calc_signal(self.my_idxs, amp, mu, sigma)
        residual = self.my_strain - signal_hypo
        ll_exp = -.5 * np.sum(residual**2) / noise_sigma_inj**2
        ll_coef = -250 * np.log(TWOPI**.5 * noise_sigma_inj)
        ans = ll_exp + ll_coef
        return ans 
    
pulse_likelihood = PulseLikelihood(my_idxs, my_strain, MPI.COMM_WORLD)

# -------------- Move ---------------
move = GaussianMHMove(np.array([0.1, 2., 0.5]))

# -------------- Run pipeline ---------------
nburn = 3000
nstep = 5000
thin  = 15
sample0 = np.array([pulse_amps_inj[procid] + .5, 
                    pulse_mus_inj[procid] + 15., 
                    pulse_sigmas_inj[procid] + 2.
                    ])

sampler = Sampler(pulse_likelihood, priors, move, result_filepath)
sampler.run(sample0, nstep, nburn, thin)
```

Gather the code named with and in commandline

```bash
mpirun -np 4 python *.py
```
