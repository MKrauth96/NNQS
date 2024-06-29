import numpy as np

class VMC:
    def __init__(self,n_sites):
        self.n_sites=int(n_sites)
        self.config = - 2*np.random.randint(0,2,size=n_sites)+1 #initialize with random spin configuration,config[i]=+-1
    
    def metropolis(self,P):
        '''
            Whether to accept proposed move according to the metropolis algorithm
            Input: (float), P = P2/P1 where P2,P1 are probability of new and old configurations respectively
            Output: True if accepting the move, else false
        '''
        if P > 1:
            return True
        elif np.random.rand(1)[0] < P:
            return True
        else:
            return False
    
    def mc_sweep(self,sample_,model_,ham_,current_phi,current_E1):
        '''
            Perform an mc sweep by attempting a spin flip on every site sequentially, update sample, phi and E1
            when updates are accepted
            Input: sample_ - (n_sites,) array of current spin configuration
                model_ - model of wavefunction with model_.p_ratio(),model_.update_phi() defined
                ham_ - hamiltonian with ham_.new_E1() defined
                current_phi - (n_hidden,) array of phi values corresponding to current sample
                current_E1 - (float) of current local energy corresponding to current sample
            Output: sample - (nsites,) array of updated spin configuration
                    new_phi - (n_hidden,) array of phi_j
                    new_E1 - (float) of E1 energy for current spin configuration
                    acc_rate - (float) fraction of updates accepted
        '''
        step_count,n_accepted = 0,0
        for j in range(self.n_sites):
            step_count+=1
            sample_[j]*=-1 #flip spin
            new_phi = model_.update_phi(current_phi,j,sample_[j])
            p = (model_.p_ratio(j,sample_[j],new_phi,current_phi))**2
            print(p)
            if self.metropolis(p): #accept
                current_phi = new_phi
                current_E1 = ham_.new_E1(current_E1,j,sample_)
                n_accepted+=1
            else: #reject
                sample_[j]*=-1 #flip spin back
            
        return sample_,current_phi,current_E1,n_accepted/step_count
    
    def gen_samples(self,model_,ham_,n_therm,n_samples):
        '''
            Generate n_samples samples starting from current MC configuration, filling arrays of phi_kj, E1_k and v_ki
            as we go, where k enumerates the samples
            Input: model_ - model of wavefunction with appropriate methods (see VMC.mc_sweep())
                   ham_ - hamiltonian with ham.new_E1() defined
                   n_therm - (int) no. of thermalization sweeps
                   n_samples - (int) no. of samples to generate
            Output: v_ki - (n_samples,n_sites) array where v_ki[k,:] is k^th spin configuration
                    phi_kj - (n_samples,n_hidden) array where phi_kj[k,:] is phi_j for k^th spin configuration
                    E1_k - (n_samples,) array where E1[k] is E1 energy of k^th spin configuration
                    acc_rate - (float) acceptance rate of updates
        '''
        #Initialize arrays of results
        phi_kj = np.zeros((n_samples,model_.n_h))
        E1_k = np.zeros((n_samples))
        v_ki = np.zeros((n_samples,model_.n_v))
        sum_acc_rate = 0
        n_sweeps=n_therm+n_samples
        #Compute quantities from scratch (stops accumulations of errors)
        current_phi = model_.init_phi(self.config)
        current_E1 = ham_.E1(self.config)
        #Thermalize
        for k in range(n_therm):
            self.config,current_phi,current_E1,acc_rate = self.mc_sweep(self.config,model_,ham_,current_phi,current_E1)
            sum_acc_rate+= acc_rate
        #Generate samples
        for k in range(n_samples):
            self.config,current_phi,current_E1,acc_rate = self.mc_sweep(self.config,model_,ham_,current_phi,current_E1)
            sum_acc_rate+= acc_rate
            phi_kj[k,:]=current_phi
            E1_k[k] = current_E1
            v_ki[k,:] = self.config
            
        return v_ki,phi_kj,E1_k,sum_acc_rate/n_sweeps