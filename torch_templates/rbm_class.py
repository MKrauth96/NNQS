import torch
import math
import numpy as np
from torch import nn

class RBM(nn.Module):
    def __init__(self, n_v: int, n_h: int, ref: int, b_init, c_init, W_init):
        super().__init__()
        '''
           n_v = no of visible units = no of lattice sites
           n_h = no of hidden units
        '''
        # Index i labels visible units, j hidden units
        self.n_v = n_v
        self.n_h = n_h

        if (ref == 0):
            self.W = nn.Parameter(1 / math.sqrt(n_v) * (-2 * torch.rand(n_v, n_h) + 1),
                                  requires_grad=True)  # initialized with random value in range [-a,a], a = 1/sqrt(n_v)

            self.c = nn.Parameter(1 / math.sqrt(n_v) * (-2 * torch.rand(n_h) + 1),
                                  requires_grad=True)  # b_i, initialize with random value in range [-a,a]

            self.b = nn.Parameter(1 / math.sqrt(n_v) * (-2 * torch.rand(n_v) + 1),
                                  requires_grad=True)  # c_j, initialize with random value in range [-a,a]
        else:
            self.W = nn.Parameter(W_init, requires_grad=True)
            self.c = nn.Parameter(c_init, requires_grad=True)
            self.b = nn.Parameter(b_init, requires_grad=True)

    def forward(self, sigmas: torch.Tensor) -> torch.float:
        """
            Forwards the results upon calling the (samples)
        """
        return self.log_p(self.W, self.c, self.b, sigmas)

    @staticmethod
    def log_p(W, c, b, sigmas):
        """
            ~~~ You should implement this function! ~~~
            Compute psi for current parametrization of RBM (see Carleo and Troyer)
            Input: (Nsamples,Nsites) matrix where samples[i,:] is the i^th spin configuration
            Output: Nsamples vector where out[i]=log(Psi(samples[i,:])) given the current RBM params
        """

        return torch.sum(b*sigmas,1) + torch.sum(2*log_cosh(c+torch.tensordot(sigmas,W,dims=([1],[0]))),1)


    def p_ratio(self, site_index, spin_value, new_phi, old_phi):
        """
            ~~~ You should implement this function! ~~~
            Compute p(sigma')/p(sigma) = p(phi')/p(phi) where sigma' differs by a spin flip at site i = site_index
            Input: (int) index of site which was flipped
                   (int) value of spin after flipping
                   (n_h,) array - updated phi_j after spin flip
                   (n_h,) array - old phi_j before spin flip
            Output: (float)
        """
        return torch.exp(2*spin_value*self.b[site_index])*torch.prod(torch.cosh(new_phi)/torch.cosh(old_phi))

    def init_phi(self, sigma):
        """
            ~~~ You should implement this function! ~~~
            Compute phi_j = c_j + \sum_i sigma_i W_ij
            Input: (n_v,) array = sigma_i
            Output: (n_h,) array
        """

        return self.c+self.W.T@sigma

    def update_phi(self, current_phi, site_index, site_value):
        """
            ~~~ You should implement this function! ~~~
            Compute phi_j' = phi_j + 2sigma_i'W_i'j after flipping spin at index i'
            Input: current_phi - (n_h,) array which is current value of phi_j
                   site_index - (int) index of site where spin flipped
                   site_value - (-1,1) new value of spin after flipping
            Output: (n_h,) array
        """

        return current_phi + 2*self.W[site_index].T*site_value


def log_cosh(x):
    """
      Compute logarithm of the hyperbolic cosine, implemented in a more stable way.
    """
    sgn_x = -2 * torch.signbit(x.real) + 1
    x = x * sgn_x
    return x + torch.log1p(torch.exp(-2.0 * x)) - torch.log(torch.tensor(2.0))
