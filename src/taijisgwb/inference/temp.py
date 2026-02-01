# Parallel tempering
class Temperature:
    """Class of temperature control for parallel tempering.

    Parameters
    ----------
    comm : Communicator
        Cartisan topology communicator.
    """
    def __init__(self, ntemp, comm):
        self.ntemp = ntemp
        self.comm = comm.Dup()

    def swap(self, sample):
        ...