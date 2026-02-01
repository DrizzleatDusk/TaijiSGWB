import numpy as np

class State:
    """State of sample.
    
    Parameters
    ----------
    sample : array_like
    model_name : str
    """
    def __init__(self, sample, model_name=None):
       self.sample = sample
       self.model_name = model_name

    def swap(self, other):
        ...