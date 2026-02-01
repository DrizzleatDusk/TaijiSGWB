import numpy as np
from progressbar import progressbar
from mpi4py import MPI
from .prior import Prior, ModelPrior
from .move import Move, ModelMove
from .state import State
from .temp import Temperature
from .result import Result

class Sampler:
    """Parallel sampler class.
    
    Parameters
    ----------
    lilelihood : Likelihood
    prior : Prior or ModelPrior
    move : Move
    out_filename : str
    temp_kwargs : dict
        settings transfer to Temperature
    """
    def __init__(self, 
                 prior, likelihood, move,
                 nwalker,
                 ntemp,
                 outfile, 
                 comm=None):
        if isinstance(prior, Prior):
            self.prior = ModelPrior({"": (1., prior)})
        elif isinstance(prior, ModelPrior):
            self.prior = prior
        else:
            raise TypeError("Unsupported type of prior.")
        self.likelihood = likelihood
        self.nwalker = nwalker
        if isinstance(move, Move):
            self.move = ModelMove({"": move})
        elif isinstance(move, dict):
            self.move = ModelMove(move)
        elif isinstance(move, tuple):
            self.move = ModelMove(*move)
        elif isinstance(move, ModelMove):
            self.move = move
        else:
            raise TypeError("Unsupported type of move.") #TODO: compare "model_name" in prior and rj_move.
        
        self.comm = MPI.COMM_WORLD if comm is None else comm
        self.outfile = outfile

        self.temp = Temperature(ntemp, self.comm)
        self.result = Result(outfile, comm)

    def draw_sample(self, state0, nstep, thin):
        """Yield sample.

        Parameters
        ----------
        state0 : State
        nstep: int
        thin : int
        """
        if thin < 1:
            raise ValueError("thin must be greater than 0.")    
        state = state0
        log_posterior = state.log_prior + self.temp.calc_temp_log_likelihood(state.log_likelihood)

        step_iter = range(nstep)
        if self.comm.Get_rank() == 0:
            step_iter = progressbar(step_iter)

        for _ in step_iter:
            for _ in range(thin):
                state, log_posterior = self.move.propose(state, 
                                                        log_posterior,
                                                        self.prior.calc_logprob,
                                                        self.likelihood.calc_log_likelihood,
                                                        self.temp.calc_temp_log_likelihood)
                self.temp.swap(state.log_likelihood)
            yield state
        
    def run(self, state0, nstep, nburn, thin):
        """Run sampler.
        
        Parameters
        ----------
        state0 : np.ndarray or State
            Initial sample.
        nstep : int
        nburn : int
        thin : int
        savefile : str
        """
        if nstep < 0:
            raise ValueError("nstep must be non-negative.")
        if not isinstance(state0, State):
            state0 = State(state0)
        if state0.log_prior is None:
            state0.log_prior = self.prior.calc_logprob(state0)
        if state0.log_likelihood is None:
            state0.log_likelihood = self.likelihood.calc_log_likelihood(state0)

        self.result.reset(nstep, self) 

        for state in self.draw_sample(state0, nburn, 1):
            pass
        try:
            for i, state in enumerate(self.draw_sample(state, nstep, thin)):
                file = self.result.save_step(i, self.temp.iwalker, self.temp.itemp, state)
        finally:
            self.result.close()