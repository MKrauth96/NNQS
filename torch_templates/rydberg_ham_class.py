import torch
import numpy as np

## Rydberg Hamiltonian 
# Be mindful of the mapping from {-1,1} -> {0,1} between RBM and Hamiltonian 
class rydberg_ham:
    def __init__(self, n_sites, delta, V):
        self.n_sites = n_sites
        self.delta = delta
        self.V = V

    @torch.no_grad()
    def E1(self, sigma):
        """
            ~~~ You should implement this function! ~~~
            Compute the diagonal energy of a sample sigma
            Input: (n_sites,) array = spin configuration
            Output: (float) = <sigma|H|sigma>
        """
        return ...

    @torch.no_grad()
    def new_E1(self, current_E1, site_index, sigma):
        """
            Compute the diagonal energy after flipping a spin new_E1 = current_E1 + sigma_i*local_field(i,sigma)
            Input: current_E1 - (float) current diagonal energy
                   site_index - (int) index of site which was flipped
                   sigma - (nsites,) array of spin configuration *after* flipping spin
        """
        return current_E1 + self.local_field(site_index, sigma) * sigma[site_index]

    @torch.no_grad()
    def local_field(self, site_index, sigma):
        """
            Compute the local field of site at site i, m_i = -Delta + V(n_(i-1)+n_(i+1))
            Input: site_index - (int) index of site i
                   sigma - (n_sites) array = spin configuration
            Output: (float)
        """
        # i-1 term
        if site_index > 0:
            n_m = 0.5 * (sigma[site_index - 1] + 1)
        else:
            n_m = 0
        # i+1 term
        if site_index == self.n_sites - 1:
            n_p = 0
        else:
            n_p = 0.5 * (sigma[site_index + 1] + 1)

        return -self.delta + self.V * (n_m + n_p)

    @torch.no_grad()
    def E2(self, sigma, model_, current_phi):
        """
            ~~~ You should implement this function! ~~~
            Compute the off diagonal energy for the sample sigma
            Input: sigma - (n_sites) array = spin configuration
                   model_ - rbm class instance with functions update_phi(...) and p_ratio(...)
                   current_phi - (n_h,) array of phi_i values
            Output: (float)
        """

    @torch.no_grad()
    def E_total(self, E1_, E2_):
        return E1_ + E2_

    @torch.no_grad()
    def OP(self, samples):
        """
            ~~~ You should implement this function! ~~~
            Compute the expectation value of the order parameter on all samples
            Input: samples - (n_samples, n_sites) array of spin configurations
            Output: (n_samples) array 
        """
        return ...