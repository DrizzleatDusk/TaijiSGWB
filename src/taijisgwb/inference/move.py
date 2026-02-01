import numpy as np
from .. import random
from .state import State

class Move:
    """Move base class."""
    def __init__(self):
        pass

class MHMove(Move):
    """Metropolis-Hastings move.
    """
    def __init__(self):
        super(MHMove, self).__init__()

    def draw_proposal(self, sample):
        raise NotImplementedError("The proposal method is not implemented.")
    
class GaussianMHMove(MHMove):
    """Metropolis-Hastings move with Gaussian proposal.
    
    covariance : array_like
    """
    def __init__(self, covariance):
        self.covariance = covariance
        super(GaussianMHMove, self).__init__()

    def draw_proposal(self, sample):
        """Draw a new state.
        
        Parameters
        ----------
        state : State
            Old state
        """
        new_sample = sample + np.einsum("i,i...->i...",
                                        self.covariance,
                                        random.rng.standard_normal(size=sample.shape))
        return new_sample

    def propose(self, sample, 
                log_posterior, 
                calc_log_prior, calc_log_likelihood):
        """Propose a state.
        
        Parameters
        ----------
        state : State
            Old state.

        Returns
        -------
        State
        """
        new_sample = self.draw_proposal(sample)
        new_log_prior = calc_log_prior(new_sample)
        new_log_likelihood = calc_log_likelihood(new_sample)
        new_log_posterior = new_log_prior + new_log_likelihood

        logaccept_ratio = new_log_posterior - log_posterior
        r = np.log(random.rng.uniform(0., 1.))
        if r < logaccept_ratio:
            return new_sample, new_log_posterior
        return sample, log_posterior
