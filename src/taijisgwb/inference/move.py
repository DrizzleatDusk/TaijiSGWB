import numpy as np
from .state import State
from .. import random

_identity_fun = lambda x : x

class Move:
    """Move base class.
    
    Parameters
    ----------
    comm : communicator
    """
    def __init__(self):
        pass

class MHMove(Move):
    """Metropolis-Hastings move.
    """
    def draw_proposal(self, state, calc_log_prior, calc_log_likelihood):
        """Draw a new state.
        
        Parameters
        ----------
        state : State
            Previous state.
        
        Returns
        -------
        new_state : State
            New state
        factor : float
            Factors to calculate accept ratio.

        """
        raise NotImplementedError
    
    @staticmethod
    def accept_proposal(log_posterior, new_log_posterior, factor):
        log_accept_ratio = new_log_posterior - log_posterior + factor
        r = np.log(random.rng.uniform(0., 1.))
        if r < log_accept_ratio:
            return True
        return False
    
    def propose(self, state,
                log_posterior, 
                calc_log_prior, calc_log_likelihood,
                calc_temp_log_likelihood=_identity_fun):
        """Propose a state.
        
        Parameters
        ----------
        state : State
            Old state.

        Returns
        -------
        State
        """
        new_state, factor = self.draw_proposal(state, calc_log_prior, calc_log_likelihood)
        new_log_posterior = new_state.log_prior + calc_temp_log_likelihood(new_state.log_likelihood)

        if self.accept_proposal(log_posterior, new_log_posterior, factor):
            return new_state, new_log_posterior
        return state, log_posterior
    
class GaussianMHMove(MHMove):
    """Metropolis-Hastings move with Gaussian proposal.

    Parameters
    ---------- 
    cov: np.ndarray
    """
    def __init__(self, cov):
        self.cov = np.asarray(cov)

        if self.cov.ndim == 1:
            self._draw_proposal = _diag_gaussian_rng(np.sqrt(self.cov))
        elif self.cov.ndim == 2:
            self._draw_proposal = _non_diag_gaussian_rng(self.cov)
        else:
            raise ValueError("Invalid dimensions of covariance.")

        super().__init__()

    def draw_proposal(self, state, calc_log_prior, calc_log_likelihood):
        """Draw a new state.
        
        Parameters
        ----------
        state : State
        """
        # new_sample = sample + np.einsum("i,i...->i...",
        #                                 self.cov,
        #                                 random.rng.standard_normal(size=sample.shape))
       
        new_state = State(self._draw_proposal(state.params), model=state.model)
        new_state.log_prior = calc_log_prior(new_state)
        new_state.log_likelihood = calc_log_likelihood(new_state)
        return new_state

    @staticmethod 
    def accept_proposal(log_posterior, new_log_posterior):
        log_accept_ratio = new_log_posterior - log_posterior
        r = np.log(random.rng.uniform(0., 1.))
        if r < log_accept_ratio:
            return True
        return False

    def propose(self, state,
                log_posterior, 
                calc_log_prior, calc_log_likelihood,
                calc_temp_log_likelihood=_identity_fun):
        """Propose a state.
        
        Parameters
        ----------
        state : State
            Old state.

        Returns
        -------
        State
        """
        new_state = self.draw_proposal(state, calc_log_prior, calc_log_likelihood)
        new_log_posterior = new_state.log_prior + calc_temp_log_likelihood(new_state.log_likelihood)

        if self.accept_proposal(log_posterior, new_log_posterior):
            return new_state, new_log_posterior
        return state, log_posterior
    
class StretchMove(Move):
    """Stretch move. https://arxiv.org/pdf/1202.3665
    
    Parameters
    ----------
    nwalker : int
    comm : communicator
    scale : float
        Adjustable scale of random variable.
    """
    def __init__(self, nwalker, ndim, comm, scale=2):
        if nwalker % 2 == 1:
            raise ValueError("Even number of walkers are needed for parallel move.")
        if nwalker < 2 * ndim:
            raise ValueError("The number of walkers is not recommended to be less than twice of dimenson.")
        self.comm = comm
        self.a = scale

    def _gen_rand(self):
        """Generate a random number g(z^-1) = zg(z)."""
        r = random.rng.uniform(0., 1.)
        z = ((self.a - 1) * r + 1)**2 / self.a
        return z

    def draw_proposal(self, state, calc_log_prior, calc_log_likelihood):
        # divide walkers, communicate
        new_params = ...
        new_state = State(new_params, state.model)
        new_state.log_prior = calc_log_prior(new_state)
        new_state.log_likelihood = calc_log_likelihood(new_state)
        return new_state

    def propose(self, state,
                log_posterior,
                calc_log_prior, calc_log_likelihood,
                calc_temp_log_likelihood=_identity_fun):
        new_state = self.draw_proposal(state, calc_log_prior, calc_log_likelihood)
        new_log_posterior = new_state.log_prior + calc_temp_log_likelihood(new_state.log_likelihood)

        z = self._gen_rand()
        log_accept_ratio = new_log_posterior - log_posterior + np.log(z) * (new_state.dim - 1.)
        r = np.log(random.rng.uniform(0., 1.))
        if r < log_accept_ratio:
            return new_state, new_log_posterior
        return state, log_posterior


class RJMove(MHMove):
    """Reverse jump move.
    
    Parameters
    ----------
    trans_model : list of str
    trans_prob : list of float
    add_params : list of Prior
        Random number generator of previous state.
    trans_fun : list of callable
    log_jacob : list of float or callable
    """
    def __init__(self, trans_model, trans_prob=None, 
                 add_params=None,
                 trans_fun=None, log_jacob=None):
        self.trans_model = trans_model
        self.ntrans_model = len(self.trans_model)
        self.model_int = dict(enumerate(self.trans_model)) | \
                              dict(map(reversed, enumerate(self.trans_model)))

        if trans_prob is None:
            trans_prob = [1./self.ntrans_model] * self.ntrans_model
        self.trans_prob = np.atleast_1d(trans_prob)
        self.trans_logprob = np.log(self.trans_prob)
        if trans_fun is None:
            trans_fun = [None] * self.ntrans_model
        self.trans_fun = trans_fun
        if add_params is None:
            add_params = [None] * self.ntrans_model
        self.add_params = add_params
        if log_jacob is None:
            log_jacob = [0.] * self.ntrans_model
        self.log_jacob = log_jacob

    def calc_factor(self, new_model, params_added):
        new_model_int = self.model_int[new_model]
        logprob = self.trans_logprob[new_model_int] 
        if (add_params := self.add_params[new_model_int]) is not None:
            logprob += add_params.calc_logprob(params_added)
        return logprob

    def draw_proposal(self, state, calc_log_prior, calc_log_likelihood):
        new_model_int = random.rng.choice(self.ntrans_model, p=self.trans_prob)
        if (add_params := self.add_params[new_model_int]) is not None: 
            params_added = add_params.draw_sample()
            params = np.hstack([state.params, params_added])
        else:
            params_added = np.array([], dtype=np.float64)
            params = state.params
        if (trans_fun := self.trans_fun[new_model_int]) is not None:
            new_params = trans_fun(params)
        else:
            new_params = params
        new_state = State(new_params, model=self.model_int[new_model_int])
        new_state.log_prior = calc_log_prior(new_state)
        new_state.log_likelihood = calc_log_likelihood(new_state)
        return new_state, params_added

class ModelMove:
    """Move supporting multiple models.
    
    Parameters
    ----------
    within_move : dict
        Move within model.
    between_move : dict
        Move between models.
    """
    def __init__(self, within_move, between_move=None):
        self.within_move = within_move
        self.between_move = between_move
    
    def propose_within(self, state,
                log_posterior, 
                calc_log_prior, calc_log_likelihood,
                calc_temp_log_likelihood=_identity_fun):
        """Propose a state.
        
        Parameters
        ----------
        state : State
            Old state.

        Returns
        -------
        State
        """
        return self.within_move[state.model].propose(state, 
                                                    log_posterior,
                                                    calc_log_prior, calc_log_likelihood,
                                                    calc_temp_log_likelihood)
    
    def propose_between(self, state,
                log_posterior, 
                calc_log_prior, calc_log_likelihood,
                calc_temp_log_likelihood=_identity_fun):
        """Propose a state.
        
        Parameters
        ----------
        state : State
            Old state.

        Returns
        -------
        State
        """
        model = state.model
        move_fwd = self.between_move[model]
        new_state, params_added = move_fwd.draw_proposal(state, calc_log_prior, calc_log_likelihood)
        new_model = new_state.model
        move_bkd = self.between_move[new_model]
        log_jacob = move_fwd.log_jacob[move_fwd.model_int[new_model]]
        if callable(log_jacob):
            log_jacob = log_jacob(np.hstack([state.params, params_added]), 
                                  new_state.params)
        if (add_params_bkd := move_bkd.add_params[move_bkd.model_int[model]]) is not None:
            idx = -add_params_bkd.dim 
            new_params_added = new_state.params[idx:]
            new_state.params = new_state.params[:idx]
        else:
            new_params_added = np.array([], dtype=np.float64)

        new_log_posterior = new_state.log_prior + calc_temp_log_likelihood(new_state.log_likelihood)
        factor = log_jacob + (move_bkd.calc_factor(model, new_params_added) -
                             move_fwd.calc_factor(new_model, params_added))

        if MHMove.accept_proposal(log_posterior, new_log_posterior, factor):
            return new_state, new_log_posterior
        return state, log_posterior

    def propose(self, state,
                log_posterior, 
                calc_log_prior, calc_log_likelihood,
                calc_temp_log_likelihood=_identity_fun):
        
        state, log_posterior = self.propose_within(state, log_posterior,
                                                   calc_log_prior, calc_log_likelihood,
                                                   calc_temp_log_likelihood)
        if self.between_move is not None:
            state, log_posterior = self.propose_between(state, log_posterior,
                                                        calc_log_prior, calc_log_likelihood,
                                                        calc_temp_log_likelihood)
        return state, log_posterior     #TODO: whether to choose between within and between move?
        # if self.between_move is None:
        #     return self.propose_within(state, log_posterior, 
        #                               calc_log_prior, calc_log_likelihood,
        #                               calc_temp_log_likelihood)
        # else:
        #     r = random.rng.uniform(0., 1.)
        #     if r > .5:
        #         return self.propose_within(state, log_posterior, 
        #                               calc_log_prior, calc_log_likelihood,
        #                               calc_temp_log_likelihood)
        #     return self.propose_between(state, log_posterior, 
        #                                calc_log_prior, calc_log_likelihood,
        #                                calc_temp_log_likelihood) 
        
class _diag_gaussian_rng:
    def __init__(self, sigma):
        self.sigma = sigma

    def __call__(self, params):
        new_params = params + self.sigma * random.rng.standard_normal(size=params.shape)
        return new_params

class _non_diag_gaussian_rng:
    def __init__(self, cov):
        if not np.allclose(cov, cov.T):
            raise ValueError("Covariance is not symmetry.")
        eigs = np.linalg.eigvalsh(cov)
        if not np.all(eigs > 0.):
            raise ValueError("Covariance is not positive definite.")

        self.cov = cov

    def __call__(self, params):
        new_params = random.rng.multivariate_normal(params, self.cov, check_valid="ignore")
        return new_params