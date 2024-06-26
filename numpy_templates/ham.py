import numpy as np

class rydberg_ham:
    def __init__(self,n_sites,delta,V):
        self.n_sites = n_sites
        self.delta = delta
        self.V = V

    def E1(self,sigma):
        '''
            Compute the diagonal energy of a sample sigma, see eq. 15 of the instructions
            It concerns the delta and V part of that Hamiltonian
            Input: sigma - (n_sites) array = spin configuration
            Output: E1 - (float) = <sigma|H|sigma> = E1(sigma)
        '''
    
<<<<<<< HEAD
        # we want 0 and 1 values for the spin, not -1 and 1 so we switch them
        config = (sigma + 1)/2
    
        # we compute the first term: - Delta * sum(n_i)
        term1 = - self.delta * np.sum(config)
    
        # we compute the second term: V * sum(n_i * n_{i+1})
        term2 = self.V * np.sum(config[:-1] * config[1:])
    
        # and add them up to the total diagonal energy
=======
        # compute the first term: - Delta * sum(n_i)
        term1 = - self.delta * np.sum(sigma)
        
        # compute the second term: V * sum(n_i * n_{i+1})
        term2 = self.V * np.sum(sigma[:-1] * sigma[1:])
        
        # total diagonal energy
>>>>>>> accb7525de4c43540d9d520d8623ea1c71f2a4f0
        E1_ = term1 + term2
        return E1_
    
    def new_E1(self,current_E1,site_index,sigma)
        '''
            Compute the diagonal energy after flipping a spin new_E1 = current_E1 + sigma_i*local_field(i,sigma)
            Input: current_E1 - (float) current diagonal energy
                   site_index - (int) index of site which was flipped
                   sigma - (n_sites) array of spin configuration *after* flipping spin
        '''
                
        return current_E1 + self.local_field(site_index,sigma)*sigma[site_index]
    
    def local_field(self,site_index,sigma):
        '''
            Compute the local field of site at site i, m_i = -Delta + V(n_(i-1)+n_(i+1))
            Input: site_index - (int) index of site i
                   sigma - (n_sites) array = spin configuration
            Output: (float)
        '''
        #i-1 term
        if site_index > 0:
            n_m = 0.5*(sigma[site_index-1]+1)
        else:
            n_m = 0
        #i+1 term
        if site_index == self.n_sites-1:
            n_p = 0
        else:
            n_p = 0.5*(sigma[site_index+1]+1)
        
        return -self.delta+self.V*(n_m+n_p)
        
    def E2(self,sigma,model_,current_phi):
        '''
            Compute the off diagonal energy for the sample sigma
            Input: sigma - (n_sites) array = spin configuration
                   model_ - rbm class instance with functions update_phi(...) and p_ratio(...)
                   current_phi - (n_h,) array of phi_i values
            Output: (float)
        '''
        
        result = 0
        i = 0
        
        while i <= self.n_sites:
            sigma_prime = sigma
            # we flip the spin in one place at a time
            sigma_prime [i] *= -1
            
            new_phi = model_.update_phi(self,current_phi,i,sigma_prime[i])
            # and calculate the contribution to the energy, which corresponds to the p_ratio from rbm.py
            result = model_.p_ratio(self,i,sigma_prime[i],new_phi,current_phi) + result
            
        return result
    
    def E_total(self,E1_,E2_):
        '''
            The total energy per site, E_t = (E1+E2)/n_sites
        '''
        return (E1_ + E2_)/self.n_sites
    
    def o_param(self,sigmas):
        '''
            Compute order parameter to detect phase transition, see eq. 16 of instructions.
            This should be vectorized over the samples.
            Input: sigmas - (n_samples,n_sites) array, sigmas[k,:] is k^th spin configuration
            Output: (nsamples,) array where out[k] = 1/(2*(n_sites-1)) \sum_{i=0}^{n_sites-1} (-1)^i(sigma_i-sigma_i+1)
        '''
        
        k = 0
        i = 0
        configs = (sigmas + 1)/2

        while k <= n_samples :
            out [k] = 0
            while i <= (self.n_sites-1) :
                out [k] = (1/(2*(self.n_sites-1))) * ((-1)^i) * (configs[k,i]-configs[k,i+1]) + out [k]
                i+=1
            k+=1
            
        return out