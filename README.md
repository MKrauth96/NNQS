Neural networks for quantum many-body physics
=============================================================

Abstract
-----------------
Finding the ground state of many-body Hamiltonians is a notoriously hard task due to the exponential growth of the Hilbert space with system size. Among the many approaches developed to tackle this problem in recent years, neural network quantum states offer a framework in which energy minimization can be performed via well-developed machine learning (ML) tools.
In this AI lab students will implement a simple neural network state ansatz, the restricted Boltzmann machine, which will be used to study an interacting quantum Hamiltonian. This Hamiltonian is a model for Rydberg atom quantum simulators, which in recent state of the art experiments have been used to probe quantum many-body physics in the laboratory. This will first be implemented without the use of ML libraries to allow students to understand what is happening "under the hood", before using ML libraries to implement the method in a way which can more easily be generalized to other neural network architectures.

Project structure
-----------------

All necessary information regarding the preparation for the course and the implementation of the neural network can be found in [Instructions](./instructions). Students will first be given a [numpy template](./numpy_templates) for the implementation of a Restricted Boltzmann Machine. There are 3 main classes which the students will have to construct:
* ['rbm.py'](./numpy_templates/rbm.py) : initializes a RBM with n_v visible units and n_h hidden units. All functions using or acting on the hyperparameters of the neural network will be defined within this class; this includes calculation of gradients for the stochastic gradient descent and wavefunction coefficients that will be used for generating samples.
* ['vmc.py'](./numpy_templates/vmc.py) : uses the current RBM hyperparameters to generate a set of samples using Variational Monte Carlo.
* ['ham.py'](./numpy_templates/ham.py) : calculates the energy and the value of the order parameter for a given sample state according to the Rydberg Hamiltonian for a specified set of interaction parameters (Delta,V).
These classes will be used to write the training loop in ['run.py'](./numpy_templates/run.py) where, during each epoch, a set of samples is generated according to the RBM hyperparameters and . On top of the variables associated to the Hamiltonian and the RBM, this will also require a learning rate, the number of thermalization sweeps before sampling and the number of samples used for each epoch. Once the training function is ready, it can be used to learn the set of hyperparameters corresponding to the ground state wavefunction of the Rydberg Hamiltonian. These are then used to generate a final set of samples to evaluate the expectation values of the energy and the order parameter.

An additional code carrying out exact diagonalization is provided in ['Rydberg.py'](./numpy_templates/Rydberg.py). This can be used to test whether the RBM has converged to the right ground state.

In the same spirit of the numpy code, a [pytorch template](./torch_templates) is also provided: while most of the functions within each class can be transposed from numpy by substituting 'np.' with 'torch.', the major difference is that the training routine found in ['run.py'](./torch_templates/run.py) makes use of automatic differentiation instead of analytic expressions for the gradient. With this version of the code one can play around with different optimizers and, if desired, different architectures for the neural network and compare its efficiency to the numpy version.
