import time, warnings
import numpy as np
from scipy.optimize import minimize
import pyscf
from pyscf import gto, scf, dft, df
from kspies import util
from opt_einsum import contract
from util import compute_fitting_results_fast, numint_3c2b, numint_4c1b, build_1c1e_helper_mol, get_jaux, int1c1e_nuc_analytical, int1c1e_int_analytical, get_rho_auxbasis_jfit_coeff, prepare_magic_fitting 

kf_imported=False

def RI_J_ext(mol, dm, rhobas, mf):
    auxmol = pyscf.df.addons.make_auxmol(mol, auxbasis=rhobas)
    R_mat = prepare_magic_fitting(mol, auxmol)
    rho_coeff, norm_factor, j_error, vext_error = compute_fitting_results_fast(dm, R_mat, real_j=mf.scf_summary['coul'])
    return rho_coeff, norm_factor, j_error, vext_error

def numint_3c2b(mol, pbas, level=5):
    """Summary: Three-center overlap integral with different atomic- and potential- basis sets with numerical integration

    Args:
        mol : an instance of :class:`Mole`
        pbas (list) : potential basis set for WY, given as a list of functions 
        level (int 0~9) : PySCF preset mesh grid used for numerical integration. Default is 5

    Returns:
        (ndarray): **Sijt** three-center overlap integral with shape ((n1, n1, n2))
        where n1 is the length of atomic orbital basis set defined in mol,
        and n2 is the length of potential basis set

    """
    grids = dft.gen_grid.Grids(mol)
    grids.level = level
    grids.build()
    coords = grids.coords
    weights = grids.weights
    ao1 = dft.numint.eval_ao(mol, coords, deriv=0)
    ao2 = []
    n1 = mol.nao_nr()
    n2 = 0

    for vr_generator in pbas:
       n2 += 1
       ao2.append(vr_generator(coords))
    ao2=np.array(ao2).T

    t0 = time.time()

    Sijt = contract('ri, rj, rk, r->ijk', ao1, ao1, ao2, weights)
    n1 = mol.nao_nr()
    t = (time.time()-t0)/60.
    print("Three-center overlap integral by numerical integration")
    print("n1  : %4i"%n1)
    print("n2  : %4i"%n2)
    print("time: %.1f min"%t)
    return Sijt

def time_profile(mw):
    """Summary: Print to terminal a collection of time data in seconds

    Terminal prints:
    * initialize : time for initialization
    * total_opt  : total elasped time
    * solve_eig  : time to construct fock matrix and diagonalize it
    * Ws_eval    : time to evaluate objective function Ws
    * Gd_eval    : time to evaluate gradient of objective function
    * Hs_eval    : time to evaluate hessian of objective function

    """
    print("*********Time Profile*********")
    print("initialize : %15.3f"%mw.t_init)
    print("total_opt  : %15.3f"%mw.t_opt)
    print("solve_eig  : %15.3f"%mw.t_eig)
    print("Ws_eval    : %15.3f"%mw.t_ws)
    print("Gd_eval    : %15.3f"%mw.t_gd)
    print("Hs_eval    : %15.3f"%mw.t_hs)

def run(mw, xbas=None):
    """Summary: Minimize an objective function -Ws

    Args:
        mw : RWY or UWY object

    """
    mw.initialize(xbas)
    t = time.time()
    if mw.method.lower()=='cg' or mw.method.lower()=='bfgs':
        mw.res = minimize(mw.eval_Ws, x0=mw.b, method=mw.method, jac=mw.eval_Gd,
                          tol=mw.tol, options={'disp': False})
    else:
        mw.res = minimize(mw.eval_Ws, x0=mw.b, method=mw.method, jac=mw.eval_Gd, hess=mw.eval_Hs,
                          tol=mw.tol, options={'disp': False})
    mw.b = mw.res.x
    mw.converged = mw.res.success
    mw.t_opt += time.time()-t

def wyscf(mw, ddmtol=1e-6):
    """Summary: Run WY until its self-consistent. This is required for hybrid guiding potentials

    .. note::
        This function performs very simplied generalization of WY for non-local guiding potential, mimicking [GNGK2020]_.
        There is no theoretical proof that the result of this function can be trusted.
        The optimization of WY objective functional is only theoretically proven for local multiplicative potentials, not non-local potential.

    Args:
        mw : RWY or UWY object
        ddmtol (float, optional) : Convergence criteria of density matrix.

    """
    mw.totnit = 0
    mw.run()
    mw.totnit += mw.res.nit
    mw.scfcycle = 0

    for i in range(40):
        mw.scfcycle = i+1
        dm_old = mw.dm
        mw.dm_aux = dm_old
        mw.run(xbas=mw.mol.basis)
        mw.totnit += mw.res.nit
        mw.ddm = np.max(np.abs(np.array(dm_old)-np.array(mw.dm)))
        if mw.ddm < ddmtol:
            break

def info(mw):
    """Summary: Print summary of minimization

    Args:
        mw : RWY or UWY object

    """
    grd = mw.res.jac
    maxgrd = np.max(abs(grd))
    if mw.converged == False:
        print(" *****Optimization Failed*****")
        print("      after %i iterations "%mw.res.nit)
    else:
        print("****Optimization Completed****")
        if hasattr(mw, 'scfcycle'):
            print("      after %i scf cycles "%mw.scfcycle)
            print("      and %i iterations "%mw.totnit)
            print("max(ddm)   : %15.8f"%mw.ddm)
        else:
            print("      after %i iterations "%mw.res.nit)
    print("func_value : %15.8f"%mw.res.fun)
    print("max_grad   : %15.8f"%maxgrd)

def basic(mw, mol, pbas, Sijt, tbas, rhobas):
    """Summary: Common basic initialization function for RWY and UWY objects

    Args:
        mw : RWY or UWY object
        mol : an instance of :class:`Mole`
        pbas (dict or str) : potential basis set for WY
        Sijt (ndarray) : three-center overlap integral with shape ((no, no, np))
          where no is the length of atomic orbital basis set defined in mol,
          while np is the length of potential basis set
          Only effective for model systems and molecular systems with user-defined pbs.
          Otherwise, this is ignored and analytical integration is performed.
        tbas (dict or str) : basis set of target density matrix
                (Removed) Smnt: smnt-related support has been removed.
    """

    mw.mol = mol
    mw.guide = 'faxc'
    mw.reg = 0.
    mw.tol = 1e-6
    mw.method = 'trust-exact'
    mw.verbose = mw.mol.verbose
    mw.stdout = mw.mol.stdout

    mw.Sijt = None
    mw.Tp = None
    mw.pbas = pbas
    mw.tbas = tbas
    mw.rhobas = rhobas

    is_model1 = len(mw.mol._atm) == 0
    is_model2 = len(mw.mol._bas) == 0
    mw.model = is_model1 and is_model2
    if mw.model: #Check if defined mol is a molecule or model
        mw.guide = None
        if Sijt is None:
            raise AssertionError("Three-center overlap integeral should be given for model system")
        if kf_imported:
            mw.Sijt = np.array(Sijt, order='F')
        else:
            mw.Sijt = np.array(Sijt, order='C')
        return

    mw.S = mw.mol.intor_symmetric('int1e_ovlp')
    mw.T = mw.mol.intor_symmetric('int1e_kin')
    mw.Vne = mw.mol.intor_symmetric('int1e_nuc')

    if tbas is None:
        mw.tbas = mol.basis

    if pbas is not None and callable(pbas[0]):
        #potential basis is given as a list of user-defined functions
        #In this case, mw.Tp should be given by the user to use regularization
        mw.Sijt = Sijt
        if Sijt is None:
            mw.Sijt = numint_3c2b(mol, pbas)

    else:
        #potential basis is given as a pyscf-supported format
        if pbas is None:
            mw.pbas = mol.basis

        mw.pmol = df.make_auxmol(mol, auxbasis=mw.pbas)

        mw.Tp = mw.pmol.intor_symmetric('int1e_kin')
        mw.Sijt = df.incore.aux_e2(mol, mw.pmol, intor='int3c1e')

        # smnt-related code removed; only AO-based three-center integrals are used.
    
    # calc the overlap matrix between potential basis functions and rho basis functions for later use in grad calc
    if mw.auxmol is None:
        mw.auxmol = df.make_auxmol(mol, auxbasis=mw.rhobas)
    mw.Sij_rho = pyscf.gto.mole.intor_cross('int1e_ovlp', mw.auxmol, mw.pmol)

    mw.nbas = len(mw.Sijt[:, 0, 0])
    mw.npot = len(mw.Sijt[0, 0, :])

    if mw.verbose >= 4:
        print("Preparing Magic Fitting tensors for Density Fitting... (Only runs once)")
    mw.R_magic_tensors = prepare_magic_fitting(mol, mw.auxmol)

class RWY_RI:
    """Summary: Perform WY calculation in restricted scheme

    .. _restrictedwy:

    Attributes:
        mol (object) : an instance of :class:`Mole`
        dm_tar (ndarray) : Density matrix of target density in atomic orbital basis representation
        pbas (dict or str or list) : Potential basis set for WY. If not given, same with atomic orbital basis. 
                                     If this is given as a list of function, those functions are recognized as potential basis set.
        Sijt (ndarray) : Three-center overlap integral. Ignored (calculated analitically) when pbas is given as dict or str.
        dm_aux (ndarray) : Auxilary density matrix to construct density-dependent part of guiding potential. Default is dm_tar
        guide (str) : Guiding potential. Can be set as

            |  None : no guiding potential except external potential
            |  'faxc' : Exchange-correlation part of Fermi-Amaldi potential
            |  xc   : ks.xc attribute in pyscf DFT

        reg (float) : strength of regularization. Default is 0
        tol (float) : tolarance of optimization (maximum gradient element). Default is 1e-6
        method (str) : optimization algorithm used in SciPy. Can be (case insensitive) 'cg', 'bfgs', 'newton-cg',
                       'dogleg', 'trust-ncg', 'trust-krylov', 'trust-exact'. Defult is 'trust-exact'

    :ivar:
        * **converged** (bool) – optimization converged or not
        * **mo_energy** (ndarray) –  molecular orbital energies
        * **mo_occ** (ndarray) –  molecular orbital occupation numbers
        * **mo_coeff** (ndarray) – molecular orbital coefficients
        * **dm** (ndarray) – density matrix in atomic orbital basis representation
        * **b** (ndarray) – optimized linear combination coefficients

    """
    def __init__(self, mol, pbas=None, Sijt=None, tbas=None, dm_aux=None, rhobas=None, auxmol=None, tar_rhocoeff=None):
        t = time.time()
        self.auxmol = auxmol
        self.tar_rhocoeff = tar_rhocoeff
        basic(self, mol, pbas, Sijt, tbas, rhobas)

        self.nbas = len(self.Sijt[:, 0, 0])
        self.npot = len(self.Sijt[0, 0, :])
        self.b = np.zeros(self.npot)
        self.internal_b = np.ones_like(self.b)
        self.dm_aux = dm_aux
        self.t_eig = self.t_ws = self.t_gd = self.t_hs = self.t_opt = 0.
        self.t_init = time.time()-t

    get_occ = scf.hf.get_occ
    make_rdm1 = scf.hf.SCF.make_rdm1

    run = run
    time_profile = time_profile
    info = info
    wyscf = wyscf

    def initialize(self, xbas=None):
        """Summary: Construct a fixed part of fock matrix F0

        .. math::

            F_{0} = T + V_{ext} + V_{h} + V_{g}

        """
        self.get_ovlp = lambda *args: self.S
        self.internal_b = np.ones_like(self.b)

        if xbas is None:
            xbas = self.tbas

        if self.guide is None:
            nao = self.mol.nao
            self.V0 = np.zeros((nao, nao))
        else:
            fac_faxc, dft_xc = util.parse_guide(self.guide)

            if self.dm_aux is None:
                if self.verbose >= 3:
                    print("Warning: dm_aux is not provided. Using 'minao' guess to build guide potential.")
                self.dm_aux = scf.hf.get_init_guess(self.mol, key='minao')
            N = self.mol.nelectron

            self.xmol = df.make_auxmol(self.mol, auxbasis=xbas)
            dm_aux_ao = scf.addons.project_dm_nr2nr(self.xmol, self.dm_aux, self.mol)

            J_tar = scf.hf.get_jk(self.mol, dm_aux_ao)[0]
            VFA = -(1./N)*(J_tar)

            mydft = dft.RKS(self.mol)
            mydft.xc = dft_xc
            Vxcdft = mydft.get_veff(self.mol, dm=dm_aux_ao)

            self.V0 = fac_faxc * VFA + Vxcdft

        self.F0 = self.T+self.Vne+self.V0

    def solve(self, b):
        """Summary: Under a given b vector, construct a fock matrix and diagonalize it

        F = F0 + V(b)

        FC = SCE

        resulting mo_coeff(C), mo_energy(E), and density matrix are stored as instance attributes
        """
        if not np.allclose(b, self.internal_b, rtol=1e-12, atol=1e-12):
            t = time.time()
            self.internal_b = b.copy()
            self.fock = self.F0 + np.einsum('t,ijt->ij', b, self.Sijt)
            self.mo_energy, self.mo_coeff = scf.hf.eig(self.fock, self.S)
            self.mo_occ = self.get_occ(self.mo_energy, self.mo_coeff)
            self.dm = self.make_rdm1(self.mo_coeff, self.mo_occ)
            vj = scf.hf.get_jk(self.mol, self.dm, hermi=1)[0]
            real_j = 0.5 * np.sum(self.dm * vj)

            # Do density fitting
            rho_coeff, norm_factor, j_error, vext_error = compute_fitting_results_fast(
                self.dm, self.R_magic_tensors, real_j=real_j
            )

            self.t_eig += time.time()-t
            
            t = time.time()
            #self.grad = contract('ij,ijt->t', (self.dm-self.dm_tar), self.Sijt)  origin WY grad
            delta_c = rho_coeff - self.tar_rhocoeff
            self.grad = self.Sij_rho.T @ delta_c

            self.t_gd += time.time()-t

    def eval_Ws(self, b):
        """Summary: Calculate objective function Ws under given b vector

        When mw.reg > 0, regularization is added
        """
        self.solve(b)
        t = time.time()

        Ws = np.einsum('ij,ji', self.F0, self.dm)
        Ws += np.dot(b, self.grad)
        self.Ws = Ws

        penelty = 0.
        if self.reg > 0:
            penelty = self.reg*self.Dvb(b)

        self.t_ws += time.time()-t
        return -(Ws-penelty)

    def eval_Gd(self, b):
        """Summary: -d(Ws)/b_t
        """
        self.solve(b)
        t = time.time()
        self.Gd = self.grad

        if self.reg > 0:
            self.Gd -= 4*self.reg*np.einsum('st,t->s', self.Tp, b)
        self.t_gd += time.time()-t
        return -self.Gd

    """
    def eval_Hs(self, b):
        #Summary: -d^2(Ws)/(b_t)(b_u)
        #
        self.solve(b)
        t = time.time()

        nocc = self.mol.nelectron//2
        eia = self.mo_energy[:nocc, None] - self.mo_energy[None, nocc:]

        tol_zero = 1e+15
        with np.errstate(divide='ignore'):
            eia = np.nan_to_num(eia**-1, posinf=tol_zero, neginf=-tol_zero)**-1

        Siat = contract('mi,va,mvt->iat', self.mo_coeff[:,:nocc], self.mo_coeff[:,nocc:], self.Sijt)
        self.Hs= 4*contract('iau,iat,ia->ut', Siat, Siat, eia**-1)

        if self.reg > 0:
            self.Hs -= 4*self.reg*self.Tp
        self.t_hs += time.time()-t
        return -self.Hs
    """

    def eval_Hs(self, b):
        self.solve(b)
        t = time.time()

        nocc = self.mol.nelectron // 2
        eia = self.mo_energy[:nocc, None] - self.mo_energy[None, nocc:]

        tol_zero = 1e+15
        with np.errstate(divide='ignore'):
            eia = np.nan_to_num(eia**-1, posinf=tol_zero, neginf=-tol_zero)**-1

        # C_occ: (nao, nocc), C_vir: (nao, nvir)
        C_occ = self.mo_coeff[:, :nocc]
        C_vir = self.mo_coeff[:, nocc:]
        
        # Siat 形状: (nocc, nvir, npot)
        Siat = contract('mi,va,mvt->iat', C_occ, C_vir, self.Sijt)
        
        # ========================================================
        # 【修改 4】: 推导带有 R_magic 的全新黑塞矩阵
        # ========================================================
        # 1. 计算密度矩阵对每个势参数 b_u 的导数: dP_db
        # 形状: (nao, nao, npot)
        dP_db = 4 * contract('mi,na,iat,ia->mnt', C_occ, C_vir, Siat, eia**-1)
        
        # 2. 将 AO 维度展平: (nao**2, npot)
        dP_db_flat = dP_db.reshape(self.nbas**2, self.npot)
        
        # 3. 将密度导数投影到 \Omega 辅助基组上: dc_db
        # R_magic 形状为 (naux, nao**2)
        # dc_db 形状为 (naux, npot)
        dc_db = self.R_magic_tensors['R_magic'] @ dP_db_flat
        
        # 4. 最后乘上重叠矩阵 Sij_rho.T 得到最终的 Hessian
        # (npot, naux) @ (naux, npot) -> (npot, npot)
        self.Hs = self.Sij_rho.T @ dc_db

        if self.reg > 0:
            self.Hs -= 4*self.reg*self.Tp
            
        self.t_hs += time.time()-t
        return -self.Hs

    def Dvb(self, b=None):
        """Summary: Calcuate the norm of the correction potential derivative

        .. math::

            \\| \\nabla v_C ( \\textbf{r} ) \\|^2 = \\int v_C ( \\textbf{r} ) \\nabla^2 v_C ( \\textbf{r} ) d \\textbf{r}

        """
        if b is None:
            b = self.b
        Dvb = 2*np.einsum('s,st,t', b, self.Tp, b, optimize=True)
        return Dvb
