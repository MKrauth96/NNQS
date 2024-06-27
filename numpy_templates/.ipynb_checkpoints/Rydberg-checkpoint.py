import os
os.environ["MKL_NUM_THREADS"] = "1" 
os.environ["NUMEXPR_NUM_THREADS"] = "1" 
os.environ["OMP_NUM_THREADS"] = "1" 

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl
import matplotlib.pyplot as plt 
from functools import reduce

### L = CHAIN LENGTH
### Note : OBC and ODD L are necessary to get a non-zero orderparameter withouth explicit symmetry breaking in the Hamiltonian 
### (the symmetry is explicitly broken by the choice of L odd)

V = 10  ### VdW interaction

run = 0  
# Set to run=0 if you only want to call the functions;
# Set to run=1 if you want to run the full code;

def Rydberg_ed(L,g,V):      ## Returns energy and order parameter for a given set of parameters

    ## Defining the Hamiltonian given the parameters 

    sigmaX = sp.csc_matrix([[0,1],[1,0]])
    n = sp.csc_matrix([[0,0],[0,1]])
    Hnn = 0
    for i in range(L-1):
        Hnn += reduce( sp.kron , [sp.eye(2**i)] + [n,n] + [sp.eye(2**(L-2-i))] )
    Hn = 0
    for i in range(L):
        Hn += reduce( sp.kron , [sp.eye(2**i)] + [n] + [sp.eye(2**(L-1-i))] )
    Hx = 0
    for i in range(L):
        Hx += reduce( sp.kron , [sp.eye(2**i)] + [sigmaX] + [sp.eye(2**(L-1-i))] )

    ni = [ reduce( sp.kron , [sp.eye(2**i)] + [n] + [sp.eye(2**(L-1-i))] ) for i in range(L) ]
    H = Hx - g * Hn + V * Hnn

    ### DIAGONALIZE HAMILTONIAN
    vals,vecs = spl.eigsh( H , which = 'SA' , k = 1 , v0 = None , tol = 1e-10 )
    gs = vecs[:,0]
    order_par = np.sum( [ (-1)**i * ( np.vdot(gs,ni[i].dot(gs)) - np.vdot(gs,ni[i+1].dot(gs))  )for i in range(L-1) ] )/(L-1)
    return vals[0] , order_par

def Rydberg_energy(L,g,V): 
    E = Rydberg_ed(L,g,V)[0]
    return E

def Rydberg_op(L,g,V):
    OP = Rydberg_ed(L,g,V)[1]
    return OP


if (run==1):
    for L in [5,7,9,11,13]:
        print('######### L = ' , L )

        Deltas = np.arange(-3,5,0.2)

        energy_plot = []
        op_plot = []
        for Delta in Deltas:
            energy, order_par = Rydberg_ed(L,Delta,V)
            energy_plot += [energy]
            op_plot += [order_par]

        plt.figure("Energy")
        plt.plot(  Deltas , energy_plot , 'o-' , label='$L=%i$' % L  )
        plt.ylabel('$E$')
        plt.xlabel('$\\Delta$')
        plt.legend()

        plt.figure("Order Parameter")
        plt.plot(  Deltas , op_plot , 'o-' , label='$L=%i$' % L  )
        plt.ylabel('$M$')
        plt.xlabel('$\\Delta$')
        plt.legend()
        plt.savefig('Rydberg_M.pdf')
    plt.show()
