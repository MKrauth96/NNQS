#Template for creating an RBM class without ML libraries
#Fill in the functions where indicated

import numpy as np
import math

class RBM():
    def __init__(self,n_v,n_h):
        '''
           n_v = no of visible units = no of lattice sites
           n_h = no of hidden units
        '''
        #Index i labels visible units, j hidden units
        self.n_v = n_v
        self.n_h = n_h
        self.W = 1/math.sqrt(n_v)*(-2*np.random.rand(n_v,n_h)+1) #W_ij, initialized with random value in range [-a,a], a = 1/sqrt(n_v)
        self.b = 1/math.sqrt(n_v)*(-2*np.random.rand(n_v)+1)     #b_i, initialize with random value in range [-a,a]
        self.c = 1/math.sqrt(n_v)*(-2*np.random.rand(n_h)+1)     #c_j, initialize with random value in range [-a,a]
    
    def p_ratio(self,site_index,spin_value,new_phi,old_phi):
        '''
            Compute psi(sigma')/psi(sigma) = psi(phi')/psi(phi) where sigma' differs by a spin flip at site i = site_index
            Input: site_index (int) index of site which was flipped
                   spin_value (int) value of spin after flipping
                   new_phi (n_h,) array - updated phi_j after spin flip
                   old_phi (n_h,) array - old phi_j before spin flip
            Output: (float)
            **Hint: The expression of the ratio can be simplified analytically 
                    as the sigmas only differ at a single site**
        '''

        print(np.exp(2*spin_value*self.b[site_index]))
        print(np.prod(2*np.cosh(new_phi)/np.cosh(old_phi)))
        print(old_phi)
        print(new_phi)
        return np.exp(2*spin_value*self.b[site_index])*np.prod(2*np.cosh(new_phi)/np.cosh(old_phi)) # should be correct signs now, i rechecked
    
    def init_phi(self,sigma):
        '''
            Compute phi_i = c_i + \sum_j W_ij sigma_j, see eq. 14 of instructions
            Input: (n_v,) array = sigma_j
            Output: (n_h,) array = phi_i        
        '''

        return self.c+self.W.T@sigma
    
    def update_phi(self,current_phi,site_index,site_value):
        '''
            Update the value of phi_i after changing sigma by flipping a single spin:
            Compute phi_i' = phi_i + 2W_ij'sigma_j' after flipping spin at index j'
            Input: current_phi - (n_h,) array which is current value of phi_i
                    site_index - (int) index of site where spin flipped
                    site_value - (-1,1) new value of spin after flipping       
            Output: (n_h,) array
        '''

        return current_phi + 2*self.W[site_index].T*site_value
    
    def b_loggrad(self,sigma):
        '''
            Compute d(log(psi))/db_i = sigma_i vectorized over samples
            Input: (Nsamples,n_v) array where sigmas[k,:] is the k^th spin configuration
            Output: (Nsamples,n_v) array where out[k,i] is the d(log(psi))/db_i of the k^th spin configuration
        '''
        return sigma
    
    def c_loggrad(self,phis):
        '''
            Compute d(log(psi))/dc_j = tanh(phi_j) vectorized over samples
            Input: (Nsamples,n_h) array where phis[k,:] is phi_j corresponding to the k^th spin configuration
            Output: (Nsamples,n_h) array where out[k,j] is the d(log(psi))/dc_j of the k^th spin configuration
        '''

        return np.tanh(phis)
    
    def w_loggrad(self,samples,dcs):
        '''
            Compute d(log(psi))/dw_ij = sigma_i tanh(phi_j) vectorized over samples
            Input: (Nsamples,n_v) array where sigmas[k,:] is k^th spin config
                   (Nsamples,n_h) array where dcs[k,j] = d(log(psi))/dc_j computed from phis[k,:]
            Output: (Nsamples,n_v,n_h) array where out[k,i,j] is d(log(psi))/dw_ij for the k^th spin configuration
        '''

        return np.expand_dims(samples,2)@np.expand_dims(dcs,1)
    
    def update_params(self,f_b,f_c,f_w,learning_rate):
        '''
            Update the RBM parameters using gradient descent such that theta_l <- theta_l - learning_rate*f_l 
            where f_l = 2/Nsamples \sum_k d(log(psi_k))/d(theta_l)*(E_k-mean(E_k)), see eq. 9 of instructions.
            Input: (n_v), array where f_b[i] = 2/Nsamples \sum_k d(log(psi_k))/d(b_i)*(E_k-mean(E_k))
                   (n_h), array where f_c[j] = 2/Nsamples \sum_k d(log(psi_k))/d(c_j)*(E_k-mean(E_k))
                   (n_v,n_h), array where f_w[i,j] =  2/Nsamples \sum_k d(log(psi_k))/d(w_ij)*(E_k-mean(E_k))
            Updates internal RBM variables self.b, self.c and self.w
        '''
        lr=learning_rate
        self.b = self.b-lr*f_b
        self.c = self.c-lr*f_c
        self.w = self.W-lr*f_w
        return None