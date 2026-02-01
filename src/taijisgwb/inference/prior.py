from collections import UserDict
import numpy as np
from .. import random

class Prior:
    """Prior of a continuous real random variable

    Parameters
    ----------
    name : str
    minimum : float
        Minimum of the domain.
    maximum : float
        Maximum of the domain.
    """
    def __init__(self, minimum, maximum):
        self.minimum = minimum
        self.maximum = maximum

    def _rescale(self, sample):
        "Rescale from Uniform[0, 1] distribition."
        pass

    def draw_sample(self, size=None):
        """Draw sample.

        Parameters
        ----------
        size : int or tuple of int
        """
        return self._rescale(random.rng.uniform(0, 1, size))

class Uniform(Prior):
    """Uniform prior.
    """
    def __init__(self, minimum, maximum):
        super(Uniform, self).__init__(minimum, maximum)

    def _rescale(self, sample):
        """Rescale from Uniform[0, 1] distribution.
        
        Parameters
        ----------
        sample : np.ndarray
        """
        return self.minimum + sample * (self.maximum - self.minimum)

    def calc_prob(self, val):
        """Calculate prior probability.
        
        Parameters
        ----------
        val : np.ndarray
        """
        return ((val >= self.minimum) & (val <= self.maximum)) / (self.maximum - self.minimum)

    def calc_logprob(self, val):
        """Calculate log prior probability.
        
        Parameters
        ----------
        val : np.ndarray
        """
        with np.errstate(divide="ignore"):
            return np.log((val >= self.minimum) & (val <= self.maximum)) - np.log(self.maximum - self.minimum)

class PriorDict(UserDict):
    """Dictionary wrapping Prior.
    
    Parameters
    ----------
    """
    def calc_prob(self, val):
        """Calculate joint prior probability.
        
        Parameters
        ----------
        val : np.ndarray
        """
        prob = np.prod([prior.calc_logprob(val_) for prior, val_ in zip(self.values(), val)], 
                      axis=0)
        return prob

    def calc_logprob(self, val):
        """Calculate joint log prior probability.
        
        Parameters
        ----------
        val : np.ndarray
        """
        logprob = np.sum([prior.calc_logprob(val_) for prior, val_ in zip(self.values(), val)], 
                      axis=0)
        return logprob

    def draw_sample(self, size=None):
        """Draw sample.

        Parameters
        ----------
        size : int or tuple of int
        """
        sample = np.stack([prior._rescale(random.rng.uniform(0, 1, size))
                           for prior in self.values()])
        return sample
    
    @property
    def dim(self):
        return len(self)
    
    @property
    def maxdim(self):
        return len(self)

class ModelPrior:
    """Prior of a model.
    
    Parameters
    ----------
    prior_model : float
    prior_params : PriorDict
    """
    def __init__(self, prior_params, prior_model):
        self.prior_model = prior_model
        self.log_prior_model = np.log(prior_model)
        self.prior_params = prior_params

    def calc_logprob(self, val):
        logprob = self.log_prior_model + self.prior_params.calc_logprob(val)
        return logprob
    
    @property
    def dim(self):
        return self.prior_model.dim
    
class ModelPriorDict(UserDict):
    """Dictionary wrapping ModelPrior.
    
    Parameters
    ----------
    """
    def calc_logprob(self, model_name, val):
        logprob = self[model_name].calc_logprob(val)
        return logprob
    
    @property
    def dim(self):
        return {name: prior.dim for name, prior in self.items()}
    
    @property
    def maxdim(self):
        return max(self.dim.values())