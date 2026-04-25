import numpy as np
import time
import pyscf
from pyscf import dft, df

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
    Sijt = np.einsum('ri, rj, rk, r->ijk', ao1, ao1, ao2, weights)
    n1 = mol.nao_nr()
    t = (time.time()-t0)/60.
    print("Three-center overlap integral by numerical integration")
    print("n1  : %4i"%n1)
    print("n2  : %4i"%n2)
    print("time: %.1f min"%t)
    return Sijt

def numint_4c1b(mol, level=5):
    """Summary: Four-center overlap integral with atomic-basis sets with numerical integration

    Args:
        mol : an instance of :class:`Mole`
        pbas (list) : potential basis set for WY, given as a list of functions 
        level (int 0~9) : PySCF preset mesh grid used for numerical integration. Default is 5

    Returns:
        (ndarray): **F_munulambdasigma** four-center overlap integral with shape ((n1, n1, n2, n2))
        where n1 is the length of atomic orbital basis set defined in mol,
        and n2 is the length of potential basis set

    """
    grids = dft.gen_grid.Grids(mol)
    grids.level = level
    grids.build()
    coords = grids.coords
    weights = grids.weights
    nao = mol.nao_nr()
    ao1 = dft.numint.eval_ao(mol, coords, deriv=0)

    mu_idx, nu_idx = np.triu_indices(nao)
    n_pairs = len(mu_idx)
    ao_pairs = ao1[:, mu_idx] * ao1[:, nu_idx]

    t0 = time.time()
    F_matrix = np.einsum('gi,g,gj->ij', ao_pairs, weights, ao_pairs)
    F_inv = np.linalg.inv(F_matrix)
    t = (time.time()-t0)
    print("Four-center overlap integral by numerical integration")
    print("time: %.1f sec"%t)
    return F_inv, mu_idx, nu_idx

# Density fitting related functions
import functools
import warnings
S_ORBITAL_COMMON_FACTOR = 0.282094791773878143

@functools.lru_cache(1)
def build_1c1e_helper_mol(mol):
    # Build a helper mol with an invalid basis.
    # That is, the helper mol will have only 1 AO for each atom, which is an S orbital with exp=0.
    # (so that the ao will have values of 1 everywhere in space.)
    old_config = pyscf.gto.mole.NORMALIZE_GTO
    pyscf.gto.mole.NORMALIZE_GTO = False
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', '.*divide by zero.*')
        helper_mol = pyscf.M(atom=mol.atom, basis={'default': [[0, (0.0, 1.0)]]})
    pyscf.gto.mole.NORMALIZE_GTO = old_config
    # helper_mol will have a coeff of 0.0, which need the following fix.
    for bas_id in range(helper_mol.nbas):
        nprim = helper_mol.bas_nprim(bas_id)
        nctr = helper_mol.bas_nctr(bas_id)
        ptr = helper_mol._bas[bas_id, pyscf.gto.mole.PTR_COEFF]
        helper_mol._env[ptr:ptr+nprim*nctr] = 1 / S_ORBITAL_COMMON_FACTOR
    return helper_mol

def get_jaux(mol, auxmol, dm):
    ti = np.tril_indices(mol.nao)
    tw = (np.ones(mol.nao) * 2 - np.eye(mol.nao))[ti]

    dml = dm[ti] * tw

    # int_3c2e = pyscf.df.incore.aux_e2(mol, auxmol, intor='int3c2e', aosym='s2ij')
    # jaux = dml @ int_3c2e

    pmol = pyscf.gto.mole.conc_mol(mol, auxmol)
    jaux_pieces = []
    for l in range(auxmol.nbas):
        shls_slice = (0, mol.nbas, 0, mol.nbas, mol.nbas + l, mol.nbas + l + 1)
        int3c2e = pmol.intor('int3c2e', aosym='s2ij', shls_slice=shls_slice)
        jaux_pieces.append(dml @ int3c2e)
        del int3c2e
    jaux = np.concatenate(jaux_pieces, axis=-1)
    return jaux

@functools.lru_cache(1)
def int1c1e_nuc_analytical(auxmol):
    helper_mol = build_1c1e_helper_mol(auxmol)
    intor = pyscf.gto.mole.intor_cross('int1e_nuc', helper_mol, auxmol)
    idx = [
        auxmol.bas_atom(ibas)
        for ibas in range(auxmol.nbas) for _ in range(auxmol.bas_angular(ibas) * 2 + 1)
    ]
    intor = intor[idx, range(auxmol.nao)]
    intor = intor / 2  # NOTE: not sure why we need this
    return intor

@functools.lru_cache(1)
def int1c1e_int_analytical(auxmol: pyscf.gto.Mole):
    helper_mol = build_1c1e_helper_mol(auxmol)
    intor = pyscf.gto.mole.intor_cross('int1e_ovlp', helper_mol, auxmol)
    intor = intor[0]
    return intor

def compute_coulumb(coeffs, auxao_2c2e):
    dm = coeffs[None] * coeffs[:, None]
    j = (dm * auxao_2c2e).sum() / 2
    return j

def compute_vext(coeffs, auxao_1c1e_nuc):
    return coeffs @ auxao_1c1e_nuc

def get_rho_auxbasis_jfit_coeff(mol, auxmol, dm, scf_summary):
    int_2c2e = auxmol.intor('int2c2e')

    jaux = get_jaux(mol, auxmol, dm)
    real_vext = (dm * mol.intor('int1e_nuc')).sum()

    int_1c1e_nuc = int1c1e_nuc_analytical(auxmol)
    a = np.concatenate([int_2c2e, int_1c1e_nuc[None]], axis=0)
    b = np.concatenate([jaux, real_vext[None]])
    rho_coeff = np.linalg.lstsq(a, b, rcond=None)[0]

    int_1c1e_int = int1c1e_int_analytical(auxmol)
    real_j = scf_summary['coul'] if scf_summary is not None else float('nan')
    rho_aux_j = compute_coulumb(rho_coeff, int_2c2e)
    rho_aux_vext = compute_vext(rho_coeff, int_1c1e_nuc)
    nelec_int = rho_coeff @ int_1c1e_int
    fit_record = {
        'j_error': rho_aux_j - real_j,
        'vext_error': rho_aux_vext - real_vext,
        'norm_factor': mol.nelectron / nelec_int,
    }

    return rho_coeff, fit_record

def prepare_magic_fitting(mol, auxmol):
    """
    预先计算 R_magic 投影算子及评估误差所需的各种辅助积分张量。
    """
    nao = mol.nao
    naux = auxmol.nao
    
    # 1. 组装左侧系数矩阵 A (完全独立于 dm)
    int2c2e = auxmol.intor('int2c2e') # (N_aux, N_aux)
    int1c1e_nuc = int1c1e_nuc_analytical(auxmol) # (N_aux,)
    
    # A 的形状: (N_aux + 1, N_aux)
    A = np.concatenate([int2c2e, int1c1e_nuc[None, :]], axis=0) 
    
    # 2. 组装右侧映射矩阵 B (完全独立于 dm)
    int3c2e_raw = df.incore.aux_e2(mol, auxmol, intor='int3c2e', aosym='s1')
    
    # 【修复维度问题】：无论 raw 是 (nao, nao, naux) 还是 (nao**2, naux)，
    # reshape(-1, naux) 都会将其安全展平为二维，然后再转置。
    int3c2e = int3c2e_raw.reshape(-1, naux).T # 形状保证为 (N_aux, N_ao**2)
    
    int1e_nuc_ao = mol.intor('int1e_nuc').reshape(1, -1) # (1, N_ao**2)
    
    # B 的形状: (N_aux + 1, N_ao**2)
    B = np.concatenate([int3c2e, int1e_nuc_ao], axis=0) 
    
    # 3. 计算统一投影算子 R_magic
    A_pinv = np.linalg.pinv(A, rcond=1e-8)
    R_magic = A_pinv @ B # 形状: (N_aux, N_ao**2)
    
    # 4. 预计算用于评估误差的积分张量
    int_1c1e_int = int1c1e_int_analytical(auxmol) # (N_aux,) 用于计算电子数
    
    # 把用于计算真实 V_ext 的矩阵展平，方便循环里直接算内积
    int1e_nuc_ao_flat = mol.intor('int1e_nuc').flatten()
    
    return {
        'R_magic': R_magic,
        'int2c2e': int2c2e,
        'int_1c1e_int': int_1c1e_int,
        'int1c1e_nuc': int1c1e_nuc,
        'int1e_nuc_ao_flat': int1e_nuc_ao_flat,
        'nelectron': mol.nelectron
    }

def compute_fitting_results_fast(dm, tensors, real_j=float('nan')):
    """
    使用预计算的张量，极速计算拟合系数及各项误差指标。
    
    参数:
    dm: 当前迭代的密度矩阵, 形状 (nao, nao)
    tensors: 由 prepare_magic_fitting 预先生成的字典
    real_j: 真实的库仑能 (推荐直接从 SCF summary 中获取传入)
    
    返回:
    rho_coeff: 辅助基系数向量 c_P
    norm_factor: 电子数归一化因子
    j_error: 库仑能拟合误差
    vext_error: 核吸引能拟合误差
    """
    # 展平密度矩阵
    dm_flat = dm.reshape(-1)
    
    # ---------------------------------------------------------
    # 1. 极速计算拟合系数 (只需一次矩阵乘法！)
    # ---------------------------------------------------------
    rho_coeff = tensors['R_magic'] @ dm_flat
    
    # ---------------------------------------------------------
    # 2. 计算 norm_factor (电子数守恒因子)
    # ---------------------------------------------------------
    nelec_int = rho_coeff @ tensors['int_1c1e_int']
    norm_factor = tensors['nelectron'] / nelec_int
    
    # ---------------------------------------------------------
    # 3. 计算 j_error (库仑能误差)
    # ---------------------------------------------------------
    # 计算拟合出的库仑能 J_aux = 1/2 * c^T * int2c2e * c
    rho_aux_j = 0.5 * (rho_coeff @ tensors['int2c2e'] @ rho_coeff)
    
    # 直接使用传入的 real_j 计算误差
    j_error = rho_aux_j - real_j
    
    # ---------------------------------------------------------
    # 4. 计算核吸引能误差 vext_error
    # ---------------------------------------------------------
    rho_aux_vext = rho_coeff @ tensors['int1c1e_nuc']
    real_vext = dm_flat @ tensors['int1e_nuc_ao_flat']
    vext_error = rho_aux_vext - real_vext
    
    return rho_coeff, norm_factor, j_error, vext_error

def etb_basis_and_auxmol(mol):
    reference_mol = pyscf.M(atom='H 0 0 0; C 0 -0.5 0.5; N 0 0.5 1; O 0 0.5 -0.5; F 0.5 0 0; Be 1.0 0. 0.', basis=mol.basis, spin=1)
    auxbasis = df.aug_etb(reference_mol, 2.5)
    auxmol = df.addons.make_auxmol(mol, auxbasis=auxbasis)
    return auxbasis, auxmol

def pbas_from_auxmol(pmol):
    """把 PySCF 的 aux-mol 转成 numint_3c2b 需要的 pbas 列表"""
    naux = pmol.nao_nr()

    def make_vr(idx):
        def vr(coords, idx=idx):
            # ao_aux: (n_grid, naux)
            ao_aux = dft.numint.eval_ao(pmol, coords, deriv=0)
            return ao_aux[:, idx]  # (n_grid,)
        return vr

    return [make_vr(i) for i in range(naux)]

