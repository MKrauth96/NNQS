#Template for optimizing rbm and then computing energy and order parameter exp. values

import argparse as ap
import sys
import os
import numpy as np
sys.path.append(os.path.dirname(sys.path[0])+'/instructions') #relative path to directory containing Rydberg
from rbm import RBM
from vmc import VMC
from ham import rydberg_ham
import Rydberg as ed
import time
import matplotlib.pyplot as plt
import math

#Functions
def compute_mean(grads,Es,E_mean):
    '''
        Compute 2/Nsamples \sum_k (dl log psi)_k E_k
        Input: grads - (n_samples,n_grads) array of log gradients
               Es - (n_samples) array of energies
    '''
    return (2/(Es.shape[0]))*np.tensordot((Es-E_mean),grads,axes=1)

def initialize(n_v,n_h):
    return RBM(n_v,n_h),VMC(n_v),[],[],[],[]

def ed_results(n_v,delta,V):
    #ED results
    ed_res=ed.Rydberg_ed(n_v,delta,V) #TO DO: Change Rydberg_ed to only give energy
    ed_energy,ed_mag = ed_res[0]/n_v,ed_res[1]
    return ed_energy, ed_mag

def training_loop(n_v,n_h,delta,lr,n_samples,n_therm=10,V=10,conv_crit=1e-3,max_iterations = 10000,evaluate_every=500): #feel free to modify the function arguments as necessary
    print("Training...")
    start = time.time()
    #Initialize
    ham=rydberg_ham(n_v,Delta,V)
    real_e, real_mag = ed_results(n_v,delta,V)
    rbm,vmc,energies,energy_errs,mags,mag_errs=initialize(n_v,n_h)
    converged=False
    iteration = 0
    lrs = [lr,lr/10]
    
    while not converged:
        #You should implement the training loop, making use of the functions in vmc_class.py, rbm_class.py and ham.py
        #energies, energy_errs,mags,mag_errs can be used to store the energies, order parameter and respective 
        #errors for each epoch
        #You may use the exact diagonalization energy from ed_results to verify convergence
        lr = lrs[0]#lrs[math.floor(1.6*iteration/(max_iterations+1))]
        sigma,phi,E1,acc_rate = vmc.gen_samples(rbm,ham,n_therm,n_samples)
        E2 = np.array([ham.E2(sigma[i],rbm,phi[i]) for i in range(n_samples)])

        Es = E1+E2
        E_mean = np.mean(Es)
        #E_diff = np.expand_dims((E1+E2)-e_mean,1)
        
        dlog_b, dlog_c = rbm.b_loggrad(sigma),rbm.c_loggrad(phi)
        dlog_w = rbm.w_loggrad(sigma,dlog_c)

        #f_b, f_c, f_w = 2*np.mean(dlog_b*E_diff,0), 2*np.mean(dlog_c*E_diff,0), compute_mean(dlog_w,E1+E2,e_mean)#2*np.mean(np.expand_dims(E_diff,1)*dlog_w,0)
        f_b, f_c, f_w = compute_mean(dlog_b,Es,E_mean),compute_mean(dlog_c,Es,E_mean),compute_mean(dlog_w,Es,E_mean)

        rbm.update_params(f_b,f_c,f_w,lr)

        if (iteration%evaluate_every)==0:
            
            eval_sample_size=50
            sigma,phi,E1,acc_rate = vmc.gen_samples(rbm,ham,20,eval_sample_size)
            E2 = np.array([ham.E2(sigma[i],rbm,phi[i]) for i in range(eval_sample_size)])

            Es = E1+E2
            E_mean = np.mean(Es)

            mags.append(ham.o_param(sigma).mean())
            mag_errs.append(real_mag-mags[-1])
            energies.append(E_mean/ham.n_sites)
            energy_errs.append(real_e-E_mean/ham.n_sites)

            if (np.abs(real_e-E_mean/ham.n_sites) <= conv_crit):
                converged=False

            if iteration>=max_iterations-5:
                print("Basically reached maximum iterations")
                break
        
        if iteration>=max_iterations:

            eval_sample_size=50
            sigma,phi,E1,acc_rate = vmc.gen_samples(rbm,ham,10,eval_sample_size)
            E2 = np.array([ham.E2(sigma[i],rbm,phi[i]) for i in range(eval_sample_size)])

            Es = E1+E2
            E_mean = np.mean(Es)

            mags.append(ham.o_param(sigma).mean())
            mag_errs.append(real_mag-mags[-1])
            energies.append(E_mean/ham.n_sites)
            energy_errs.append(real_e-E_mean/ham.n_sites)
            print("Reached maximum iterations")
            break
        
        iteration+=1

    end = time.time()
    print("Done, time taken = {:.0f}s".format(end-start))
    return ham,rbm,vmc,energies,energy_errs,mags,mag_errs,iteration,real_e,real_mag, end-start

def comp_expectation(rbm,ham,n_therm,n_samples):
    '''Compute the expectation values of energy and order parameter once rbm has been trained
    
    '''
    # Still missing: Expectation value of Energy
    real_e, real_mag = ed_results(rbm.n_v,ham.delta,ham.V)
    vmc_instance = VMC(rbm.n_v)
    sigma,phi,E1,acc_rate = vmc_instance.gen_samples(rbm,ham,n_therm,n_samples)
    magnetization = np.mean(ham.o_param(sigma))

    E2 = np.array([ham.E2(sigma[i],rbm,phi[i]) for i in range(n_samples)])

    energy = np.mean(E1+E2)/ham.n_sites
    
    return energy, energy - real_e, magnetization, magnetization - real_mag

############################
#The below script optimizes the rbm for given hyperparameters and then computes the 
#energy and magnetization once converged, saving the results to a file
if __name__ == "__main__": #when running as script
    #Process command line arguments, should be passed in order added below, i.e from terminal:
    #python3 RydbergRBM_numpy.py n_v alpha lr n_samples n_therm max_iterations evaluate_every save_base -D D1 D2 D3 ...
    #D1,D2, ... are different delta values, the optimization will be run for all deltas specified
    parser = ap.ArgumentParser(description="Optimize RBM and calculate order parameter")
    parser.add_argument('n_v',type=int,help="Number of lattice sites/visible units")
    parser.add_argument('alpha',type=float,help="Number of hidden units = alpha*n_v")
    parser.add_argument('lr',type=float,help="Learning rate for SGD")
    parser.add_argument('n_samples',type=int,help="Number of samples to generate for each parameter set")
    parser.add_argument('n_therm',type=int,help="Thermalization number before sampling")
    parser.add_argument('max_iterations',type=int,help='The maximum number of iterations the network should train')
    parser.add_argument('evaluate_every',type=int,help='Evaluate every evaluate_every iterations')
    parser.add_argument('save_base',help="Base name to which results are saved")
    parser.add_argument('-D',nargs="+",type=float,help="Delta_1 in Rydberg Hamiltonian",required=True)

    args = parser.parse_args()
    n_v,alpha,lr,n_samples,n_therm,max_iterations,evaluate_every,save_base,Deltas=args.n_v,args.alpha,args.lr,args.n_samples,args.n_therm,args.max_iterations,args.evaluate_every,args.save_base,args.D
    n_h = int(alpha*n_v)
    
    V=10
    n_exp = int(1e5) #number of samples to take after convergence

    #Save to file, if you want to specify it here make your own line and comment the others out
    #save_base = "C:/Users/janis/Documents/nnqs/numpy_templates/more_sites"
    save_base = "C:/Users/janis/Documents/007/Studium/Master Physik/ai_lab/mnqs/numpy_templates/more_sites"

    final_energies=[]
    final_energy_errs = []
    final_mags=[]
    final_mag_errs=[]
    training_times=[]

    for Delta in Deltas:
        print("Running for Delta = {}".format(Delta))
        #Optimize RBM for given parameter
        ham,rbm,mc,energies,energy_errs,mags,mag_errs,n_reset,ed_energy,ed_mag,training_time=training_loop(n_v,n_h,Delta,lr,n_samples,n_therm,V,max_iterations=max_iterations,evaluate_every=evaluate_every)
        #Compute energy and order parameter expectation values after convergence
        final_energy,final_energy_err,final_mag,final_mag_err=comp_expectation(rbm,ham,20,1000)
        
        save_path = save_base + "/n_v={},Delta={:.3f},alpha={},n_samples={},n_therm={},lr={:.6f}.npz".format(n_v,Delta,alpha,n_samples,n_therm,lr)
        print("Saving to {}".format(save_path))
        np.savez(save_path,energies=energies,energy_errs=energy_errs,mags=mags,mag_errs=mag_errs,final_energy=final_energy,
                final_energy_err=final_energy_err,final_mag=final_mag,final_mag_err=final_mag_err,ed_energy=ed_energy,ed_mag=ed_mag,Delta=Delta,n_v=n_v,alpha=alpha,n_samples=n_samples,lr=lr,t_train=training_time)
        final_energies.append(final_energy)
        final_energy_errs.append(final_energy_err)
        final_mags.append(final_mag)
        final_mag_errs.append(final_mag_err)
        training_times.append(training_time)

        plt.figure()
        plt.subplot(221)
        plt.plot(energies)
        plt.title("Energy")
        plt.xlabel("eval_step")
        plt.ylabel("E")
        plt.grid(True)

        plt.subplot(222)
        plt.plot(mags)
        plt.title("Magnetization")
        plt.xlabel("eval_step")
        plt.ylabel("M")
        plt.grid(True)

        plt.subplot(223)
        plt.plot(energy_errs)
        plt.title("Energy Error")
        plt.xlabel("eval_step")
        plt.ylabel("E_err")
        plt.grid(True)

        plt.subplot(224)
        plt.plot(mag_errs)
        plt.title("Magnetization Error")
        plt.xlabel("eval_step")
        plt.ylabel("M_err")
        plt.grid(True)

        plt.tight_layout()
        #plt.suptitle("Nv={},Delta={:.3f},alpha={},n_samples={},n_therm={},lr={:.6f}.npz".format(n_v,Delta,alpha,n_samples,n_therm,lr))
        #plt.subplots_adjust(top=0.85)

        filename = os.path.basename(save_path).replace('.npz', '.png')
        plot_save_path = os.path.join(save_base, filename)
        plt.savefig(plot_save_path)
        plt.close()

    plt.figure()
    plt.subplot(221)
    plt.title("E_final vs Delta")
    plt.plot(Deltas,final_energies)
    plt.xlabel("Delta")
    plt.ylabel("E")
    plt.grid(True)

    plt.subplot(222)
    plt.title("M_final vs Delta")
    plt.plot(Deltas,final_mags)
    plt.xlabel("Delta")
    plt.ylabel("M")
    plt.grid(True)

    plt.subplot(223)
    plt.title("E_final_err vs Delta")
    plt.plot(Deltas,final_energy_errs)
    plt.xlabel("Delta")
    plt.ylabel("E_err")
    plt.grid(True)

    plt.subplot(224)
    plt.title("M_final_err vs Delta")
    plt.plot(Deltas,final_mag_errs)
    plt.xlabel("Delta")
    plt.ylabel("M_err")
    plt.grid(True)

    plt.tight_layout()
    plt.suptitle("Nv={},alpha={},n_samples={},n_therm={},lr={:.6f}.npz, t_train_total={}s".format(n_v,alpha,n_samples,n_therm,lr,sum(training_times)))
    plt.subplots_adjust(top=0.6)

    summary_plot_save_path = save_base + "/n_v={},alpha={},n_samples={},n_therm={},lr={:.6f}.png".format(n_v,alpha,n_samples,n_therm,lr)
    plt.savefig(summary_plot_save_path)
    plt.close()

    print("Completed")