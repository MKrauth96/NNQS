### Sample code given to students to fill and work with
## Template for AI-Lab course on Neural Networks for Quantum Many-Body Physics

## Various lattice sizes and Hamiltonian parameters can be investigated
## Using this code one can choose between tuning or running the RBM by setting the "mode" variable
## Parameter tuning is done by fixing a specific learning rate
## Parameters from a previous tuning run can be loaded by setting the "ref" variable to 1 for further tuning
## An auxiliary code "Rydberg.py" implements exact diagonalization and is used to compare the convergence of the RBM 
## RBM parameters are stored and called in/from the "b_tensors" , "c_tensors" and "W_tensors" folders
## Results from the sampling runs are stored in the "sample_avgs" folder
## The core structure of the code should be kept untouched. Lines marked with "~~~ ~~~" indicate what you should focus on.
import torch
import numpy as np
import math
from torch import nn
import matplotlib.pyplot as plt
import sys
import os
import multiprocessing
from joblib import Parallel, delayed
from tqdm import tqdm

from rbm_class import RBM
from vmc_class import VMC
from rydberg_ham_class import rydberg_ham

import Rydberg as ed

# Fix saving/loading directories
b_tensors_dir = "../b_tensors"
c_tensors_dir = "../c_tensors"
W_tensors_dir = "../W_tensors"
sample_avgs_dir = "../sample_avgs"
try:
    os.makedirs(b_tensors_dir)
    os.makedirs(c_tensors_dir)
    os.makedirs(W_tensors_dir)
    os.makedirs(sample_avgs_dir)
except:
    pass

L = 5
alpha = 1.5
n_v = L
n_h = int(n_v * alpha)

Deltas = np.linspace(-3, 5, 8)
V = 10

lr = 0.05

ref = 0
# ref = 0 for random RBM initialization; ref = 1 to load previous RBM parameters

adv = 0
# adv = 0 uses the standard pytorch optimizers for backpropagation; adv = 1 uses a more advanced vjp calculation


def extract_weights(mod):
    """
        This function removes all the Parameters from the model and
        return them as a tuple as well as their original attribute names.
        The weights must be re-loaded with `load_weights` before the model
        can be used again.
        Note that this function modifies the model in place and after this
        call, mod.parameters() will be empty.
        Only used for the more advanced evaluation of the vjp
    """
    orig_params = tuple(mod.parameters())
    names = []
    for name, p in list(mod.named_parameters()):
      names.append(name)

    # Make params regular Tensors instead of nn.Parameter
    params = tuple(p.detach().requires_grad_() for p in orig_params)
    return names, params




# Function to find/tune the estimates of the RBM hyper parameters
def training(n_v, n_h, g, n_therm=20, n_samples=1000):
    """
        Trains the RBM to identify the correct hyperparameters
        which will be used in the sampling run
    """
    # ED results
    E_ed, M_ed = ed.Rydberg_ed(n_v, g, V)

    # Initialize RBM, sampler and model Hamiltonian
    b_ref, c_ref, W_ref = [], [], []
    if ref != 0:
        W_ref = torch.load(W_tensors_dir + "/W-L=%s_g=%s.pt" % (L, g))
        c_ref = torch.load(c_tensors_dir + "/c-L=%s_g=%s.pt" % (L, g))
        b_ref = torch.load(b_tensors_dir + "/b-L=%s_g=%s.pt" % (L, g))
    model = RBM(n_v, n_h, ref, b_ref, c_ref, W_ref)
    sampler = VMC(n_v)
    hamiltonian = rydberg_ham(n_v, g, V)
    # Initialize optimizer for Autodifferentiation
    if adv == 0:
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    else:
        names, params = extract_weights(model)
        params = list(params)

    Es, E_errs, Ms, M_errs = [], [], [], []
    n_epochs = 100
    converged = False

    with tqdm(total=n_epochs) as pbar:
        for epoch in tqdm(range(n_epochs), "epochs"):
            # ~~~ Decide the number of sweeps used in each epoch ~~~
            n_therm = n_therm 
            n_samples = n_samples

            #1. Generate samples, compute energies and OP
            samples, phis, E1s, acc = sampler.gen_samples(model, hamiltonian, n_therm, n_samples)
            E2s = np.zeros(E1s.shape)
            for k in range(n_samples):
                E2s[k] = hamiltonian.E2(samples[k, :], model, phis[k, :])
            Evec = hamiltonian.E_total(E1s, E2s)
            Mvec = hamiltonian.OP(samples)

            #2. Store values
            Es.append(torch.mean(Evec))
            E_errs.append(torch.std(Evec) / np.sqrt(n_samples))
            Ms.append(torch.mean(Mvec))
            M_errs.append(torch.std(Mvec) / np.sqrt(n_samples))

            #3. Update RBM parameters
            if adv == 0:
                optimizer.zero_grad()
                log_psis = model(samples)
                log_psis.backward(2 / n_samples * (Evec - Es[-1]))
                optimizer.step()
            else:
                # need function that goes (parameters) --> model(parameters, sigmas) to do vjp
                # for real valued parameters, gradients are twice the real part of forces
                f = lambda *parameters: model.log_p(*parameters, samples)
                results, forces = torch.autograd.functional.vjp(f, tuple(params), (Evec - Es[-1]) / n_samples)
                gradients = [2 * force.real for force in forces]
                with torch.no_grad():
                    for j in range(len(params)):
                        params[j] -= lr * gradients[j]

            pbar.update()  # update progress bar
            pbar.set_postfix(energy=Es[-1].item(), std_dev_energy=E_errs[-1].item(), energy_ed=E_ed)

            # Check convergence (decide a stopping criterion)
            if epoch > 30:
                if (abs(Es[-1] - E_ed) < 0.01) & (abs(Es[-5] - E_ed) < 0.01):
                    converged = True
                    print("(L= %s, g=%s)finised at %s" % (L, g, epoch))
                    plt.errorbar(np.linspace(0, len(Es), len(Es)), Es, E_errs)
                    plt.plot(np.linspace(0, len(Es), 2), [E_ed, E_ed])
                    plt.show()
                    break


    torch.save(model.W, W_tensors_dir + "/W-L=%s_g=%s.pt" % (L, g))
    torch.save(model.c, c_tensors_dir + "/c-L=%s_g=%s.pt" % (L, g))
    torch.save(model.b, b_tensors_dir + "/b-L=%s_g=%s.pt" % (L, g))

    return converged


def sampling(n_v,g):
    """
        Generates n_samples samples using the RBM parameters stored from 
        previous tuning runs
    """
    print(L,g)
    E_ed, M_ed = ed.Rydberg_ed(n_v, g, V)
    E_ed, M_ed = ed.Rydberg_ed(n_v, g, V)

    b_ref = torch.load(b_tensors_dir + "/b-L=%s_g=%s.pt" % (L, g))
    c_ref = torch.load(c_tensors_dir + "/c-L=%s_g=%s.pt" % (L, g))
    W_ref = torch.load(W_tensors_dir + "/W-L=%s_g=%s.pt" % (L, g))

    sampler = VMC(n_v)
    hamiltonian = rydberg_ham(n_v, g, V)
    model = RBM(n_v, n_h, 1, b_ref, c_ref, W_ref)
    n_therm = 1000
    n_samples = 1000

    samples, phis, E1s, acc = sampler.gen_samples(model, hamiltonian, n_therm, n_samples)
    E2s = np.zeros(E1s.shape)
    for k in range(n_samples):
        E2s[k] = hamiltonian.E2(samples[k, :], model, phis[k, :])
    Es = hamiltonian.E_total(E1s, E2s)
    Ms = hamiltonian.OP(samples)

    E = torch.mean(Es)
    E_err = torch.std(Es) / np.sqrt(n_samples)
    M = torch.mean(Ms)
    M_err = torch.std(Ms) / np.sqrt(n_samples)

    torch.save([E, E_err, M, M_err, E_ed, M_ed], sample_avgs_dir + "/L=%d_g=%.3f_Nsamples=%d.pt" % (L, g, n_samples))


## Run the RBM for the desired Lattice size and Deltas 
n_cores = multiprocessing.cpu_count()
Parallel(n_jobs=n_cores)(delayed(training)(n_v,n_h,g) for g in Deltas)
Parallel(n_jobs=n_cores)(delayed(sampling)(n_v,n_h,g) for g in Deltas)
#training(n_v, n_h, Deltas[0])
