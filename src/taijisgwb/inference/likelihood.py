import numpy as np
# from mpi4py import MPI

class Likelihood:
    """Parallel likelihood base class.
    
    Parameters
    ----------
    name : str
    """
    def __init__(self, name, comm=None):
        self.name = name
        self.comm = comm if comm is None else comm.Dup()

    def calc_log_likelihood(self, sample=None):
        return np.nan
    
class ParallelLikelihood(Likelihood):
    """Parallel likelihood implemented by mpi."""
    def __init__(self, comm, global_comm=None):
        self.comm = comm.Dup()
        if global_comm is None:
            self.global_comm = self.comm
        else:
            self.global_comm = global_comm.Dup()
        super(ParallelLikelihood, self).__init__()

    