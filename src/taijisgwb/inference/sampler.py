import numpy as np
import h5py
from tqdm import tqdm

class Sampler:
    """Parallel sampler class.
    
    Parameters
    ----------
    lilelihood : Likelihood
    priors : PriorDict
    move : Move
    out_filename : str
    temp_kwargs : dict
        settings transfer to Temperature
    """
    def __init__(self, global_comm, 
                 likelihood, priors, 
                 move,
                 outfile, 
                 temp_kwargs=None):
        self.likelihood = likelihood
        self.global_comm = global_comm
        self.priors = priors
        self.move = move
        self.outfile = outfile

        self.name = likelihood.name
        self.comm = likelihood.comm

    def draw_sample(self, sample0, nstep, thin):
        """Yield sample.

        Parameters
        ----------
        sample0 : np.ndarray
        nstep: int
        thin : int
        """
        if thin < 1:
            raise ValueError("thin must be greater than 0.")

        sample = sample0
        log_prior = self.priors.calc_logprob(sample)
        log_likelihood = self.likelihood.calc_log_likelihood(sample)
        log_posterior = log_prior + log_likelihood

        nstep_bar = range(nstep)
        if self.global_comm.Get_rank() == 0:
            nstep_bar = tqdm(nstep_bar)
        for _ in nstep_bar:
            for _ in range(thin):
                (sample, 
                #  log_prior, log_likelihood, 
                 log_posterior) = self.move.propose(sample, 
                                                    log_posterior, 
                                                    self.priors.calc_logprob,
                                                    self.likelihood.calc_log_likelihood)
            yield sample
            # if self.global_comm.Get_rank() == 0: nstep_bar.refresh()
        
    def run(self, sample0, nstep, nburn, thin):
        """Run sampler.
        
        Parameters
        ----------
        sample0 : np.ndarray
            Initial sample.
        nstep : int
        nburn : int
        thin : int
        savefile : str
        """
        if nstep < 1:
            raise ValueError("nstep must be greater than 0.")

        # shape = (nstep,) + sample0.shape
        h5file, sample_grp = self.create_hdf5_dset(nstep)

        for sample in self.draw_sample(sample0, nburn, 1):
            pass

        for i, sample in enumerate(self.draw_sample(sample, nstep, thin)):
            sample_grp[self.name][i] = sample

        h5file.close()

    def create_hdf5_dset(self, nstep):
        """Create a .h5 file and construct the structure.

        Parameters
        ----------
        """
        names = self.global_comm.allgather(self.name)
        maxdims = self.global_comm.allgather(self.priors.maxdim)
        h5file = h5py.File(self.outfile, "w", driver="mpio", comm=self.global_comm)
        sample_grp = h5file.create_group("sample")
        for name, maxdim in zip(names, maxdims):
            if name not in sample_grp:
                sample_grp.create_dataset(name, shape=(nstep, maxdim), fillvalue=np.nan) #WARNING: support variant dimension.
                # dset.attrs["parameters"] = self.priors.keys()
        return h5file, sample_grp

class SamplerChain:
    """Gibbs sampling.
    
    Parameters
    ----------
    samplers : tuple
        Tuple of sampler.
    """
    def __init__(self, samplers):
        self.samplers = samplers

    def draw_sample():
        """"""

    def run(self, sample0, nstep, nburn, thin, savefile):
        """Run sampler.
        
        Parameters
        ----------
        sample0 : tuple
            Initial state.
        """
        
