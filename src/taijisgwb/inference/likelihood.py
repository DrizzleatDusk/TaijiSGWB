import numpy as np

class Likelihood:
    """Parallel likelihood base class.
    
    Parameters
    ----------
    """
    def calc_log_likelihood(self, state=None):
        raise NotImplementedError