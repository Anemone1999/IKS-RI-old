from util import etb_basis_and_auxmol
import pyscf
from pyscf import gto, scf, dft, df
from util import numint_3c2b
from prepare_data import pyscf_CCSD_calculation, gpu4pyscf_dft_calculation, get_rho_auxbasis_j_ne_fit_coeff
import cupy as cp
import numpy as np
import sys, os
import lmdb, pickle
import pdb
from wy_rho import RWY_RI
from kspies import util

au2kcal_mol = 627.5094740631

def calculate_deltaTs_deltaRho(mw, dm_tar, grid, rho_tar=None):
    ao_values=pyscf.dft.numint.eval_ao(mw.mol, grid.coords, deriv=0)
    if rho_tar is None:
        rho_tar = np.einsum('pi,ij,pj->p', ao_values, dm_tar, ao_values)
    rho_conv = np.einsum('pi,ij,pj->p', ao_values, mw.dm, ao_values)
    delta_N = np.sum(abs(rho_tar-rho_conv)*grid.weights)
    max_diff_rho = np.max(abs(rho_tar-rho_conv))
    delta_Ts = abs(np.trace(mw.T@dm_tar) - np.trace(mw.T@mw.dm))

    print(f'WY inverse done,\n delta_N = {delta_N:.7f},\n delta_Ts = {delta_Ts*au2kcal_mol:.7f} kcal/mol,\n max_diff_rho = {max_diff_rho:.7f}')
    return delta_N, delta_Ts, max_diff_rho

def calculate_grad_Ts(mw, bp, mol, dm_tar):
    Veff_ref = get_scf_Veff(mol, dm_tar)
    Veff_WY = mw.Vne + mw.V0 + np.einsum('t,ijt->ij', bp, mw.Sijt)
    S = mw.S
    V_diff = Veff_WY - Veff_ref
    numerator = np.sum(V_diff * S)
    denominator = np.sum(S * S)
    C = numerator / denominator
    # Delta = V_WY - V_ref - C * S
    # 对应文档 Eq. 54 括号内的部分
    V_aligned_diff = V_diff - C * S
    norm_delta_grad_Ts = np.linalg.norm(V_aligned_diff)
    norm_delta_Veff = np.linalg.norm(V_diff)

    print(f"Alignment Constant C: {C:.6f}")
    print(f"|Delta(grad Ts)|_F : {norm_delta_grad_Ts*au2kcal_mol:.6f} kcal/mol")
    print(f"|Delta(Veff)|_F : {norm_delta_Veff*au2kcal_mol:.6f} kcal/mol")

    return norm_delta_grad_Ts, Veff_ref, Veff_WY

def get_scf_Veff(mol, dm_tar):
    mf= dft.RKS(mol, xc='GGA_X_PBE, GGA_C_PBE')
    mf.grids.level=2
    mf.conv_tol=1e-8
    mf.max_cycle = 500
    #mf.kernel(dm0=dm_tar)
    nelec, exc, Vxc = dft.numint.nr_vxc(mol, mf.grids, mf.xc, dm_tar)
    Vext = mol.intor('int1e_nuc')
    J=mf.get_j(mol, dm_tar)
    veff_e = mf.get_veff(mol, dm_tar)
    assert np.allclose(veff_e, J + Vxc)
    return veff_e + Vext

def WuYang_rho_Fitted_Run(mol,pbas, tar_rhocoeff, auxmol, rhobas, grid, opt_method='cg', reg=1e-5, guide='LDA'):
    # __init__(self, mol, pbas=None, Sijt=None, tbas=None, rhobas=None, auxmol=None, tar_rhocoeff=None)
    mywy_df = RWY_RI(mol, pbas=pbas, tar_rhocoeff=tar_rhocoeff, rhobas=rhobas, auxmol=auxmol, tbas=None)
    mywy_df.guide=guide
    mywy_df.method = opt_method
    mywy_df.reg=reg
    mywy_df.run()
    mywy_df.info()
    mywy_df.solve(mywy_df.b)
    ao_values=pyscf.dft.numint.eval_ao(mol, grid.coords, deriv=0)
    rho_conv = np.einsum('pi,ij,pj->p', ao_values, mywy_df.dm, ao_values)

    return mywy_df.b, mywy_df.dm, rho_conv, mywy_df.converged, mywy_df.t_opt, mywy_df.res.nit, mywy_df

def main(inp_lmdb_path, out_data_lmdb_folder, dataname, guide='LDA', reg=1e-5, opt_method='cg', pbasis=None, rhobas = 'def2-tzvp-jfit'):
    env = lmdb.open(
        inp_lmdb_path,
        map_size=int(1e9),
        subdir=True,
        readonly=True,
        lock=False
    )
    with env.begin() as txn:
        # 2. 获取LMDB的总索引数量（键值对总数）
        total_index = txn.stat()['entries']
        print(f'lmdb has total {total_index} points of data')
    env.close()

    for i in range(0,total_index,1):
        data = load_wydata_from_lmdb(inp_lmdb_path, i)
        dm_tar = data.get('dm')
        mol = data.get('mol')
        auxmol = data.get('auxmol')
        rho_coeff = data.get('rho_coeff')
        
        print(f'loaded index_{i} mol')

        grid = pyscf.dft.gen_grid.Grids(mol)
        grid.level = 2
        grid.build()
        auxao_values = pyscf.dft.numint.eval_ao(auxmol, grid.coords, deriv=0)
        rho_tar = auxao_values @ rho_coeff

        """
        bp, dm_conv, rho_conv, conv_flag, time_opt, n_iter, mywy=\
            WuYang_rho_run(mol, rho_tar, rho_coeff, auxmol, grid, opt_method=opt_method, reg=reg, guide=guide)
        """
        
        bp, dm_conv, rho_conv, conv_flag, time_opt, n_iter, mywy= None, None, None, None, 0.0, None, None
    
        print(f'total_time_consumed: {time_opt:.7f} secs')

        bp1, dm_conv1, rho_conv1, conv_flag1, time_opt1, n_iter1, mw1=\
            WuYang_rho_Fitted_Run(mol, pbas=pbasis, tar_rhocoeff=rho_coeff, auxmol=auxmol, rhobas=rhobas, grid=grid, opt_method=opt_method, reg=reg, guide=guide)

        print(f'total_time_consumed: {time_opt1:.7f} secs')

        #delta_N, delta_Ts, max_diff_rho = calculate_deltaTs_deltaRho(mywy, dm_tar, grid, rho_tar)
        delta_N, delta_Ts, max_diff_rho = None, None, None
        delta_N1, delta_Ts1, max_diff_rho1 = calculate_deltaTs_deltaRho(mw1, dm_tar, grid)
        
        # norm_delta_grad_Ts_wy, Veff_ref_wy, Veff_WY = calculate_grad_Ts(mywy, bp, mol, dm_tar)
        norm_delta_grad_Ts_wy, Veff_ref_wy, Veff_WY = None, None, None
        norm_delta_grad_Ts_mw1, Veff_ref_mw1, Veff_MW1 = calculate_grad_Ts(mw1, bp1, mol, dm_tar)

        dict_WYDM ={
            'id': i,
            'mol': mol,
            'bp': bp1,
            'dm_conv': dm_conv1,
            'rho_conv': rho_conv1,
            'conv_flag': conv_flag1,
            'time_opt': time_opt1,
            'n_iter': n_iter1,
            'delta_N': delta_N1,
            'delta_Ts': delta_Ts1,
            'max_diff_rho': max_diff_rho1,
            'norm_delta_grad_Ts': norm_delta_grad_Ts_mw1,
            'Veff_ref': Veff_ref_mw1,
            'Veff_WY': Veff_MW1,
        }
        dump_lmdb_data_key_value(out_data_lmdb_folder+f'{dataname}_WYDM_'+f'{opt_method}_'+f'{reg}'+f'{pbasis}'+'.lmdb', dict_WYDM)
        #dump_lmdb_data_key_value(out_data_lmdb_folder+f'{dataname}_WYRHO_'+f'{opt_method}_'+f'{reg}'+'.lmdb', dict_WYRHO)
        
    return 

def load_wydata_from_lmdb(lmdb_path, key_index):
    env = lmdb.open(
        lmdb_path,
        map_size=int(1e9),
        subdir=True,
        readonly=True,
        lock=False
    )
    
    with env.begin() as txn:
        # 1. 转换key格式（与写入时的4字节大端序保持一致）
        key_bytes = key_index.to_bytes(4, byteorder='big')
        # 2. 快速获取值 + 反序列化
        value_bytes = txn.get(key_bytes)
        if not value_bytes:
            return None  # 键不存在返回None，简洁容错
        data = pickle.loads(value_bytes)
    env.close()
    return data

def dump_lmdb_data_key_value(lmdb_path, dict_to_save):
    env = lmdb.open(lmdb_path, map_size=int(1e9), subdir=True, create=True)
    with env.begin(write=True) as txn:
        current_count = txn.stat()['entries']
        new_key = current_count.to_bytes(4, byteorder='big')
        txn.put(new_key, pickle.dumps(dict_to_save))
    env.close()

    return 

if __name__=="__main__":
    inp_lmdb_path1 = "/home/pepe/data/2026313_test_datas/wydata_pbe_631G(2df,p)_H2OHFCH4_ground_state.lmdb"
    #inp_lmdb_path10 = "/home/pepe/data/wydata_pbe_3-21g_H2OHFCH4_ground_state.lmdb"
    inp_lmdb_path2 = "/home/pepe/data/2026313_test_datas/wydata_pbe_631G(2df,p)_QH9_ground_state.lmdb"
    out_data_lmdb_folder = "/home/pepe/post_datas/2026_4_26_test/"
    # main(f"{inp_lmdb_path1}", out_data_lmdb_folder, 'pbe_631G(2df,p)_H2OHFCH4_ground_state', \
    #      guide='LDA', reg=0.0, opt_method='newton-cg', pbasis='cc-pVTZ')
    
    #________________________________________________________________________________________
    
    # main(f"{inp_lmdb_path1}", out_data_lmdb_folder, 'pbe_631G(2df,p)_H2OHFCH4_ground_state', \
    #      guide='LDA', reg=2e-5, opt_method='newton-cg', pbasis='6-31G(2df,p)')
    # 
    # main(f"{inp_lmdb_path1}", out_data_lmdb_folder, 'pbe_631G(2df,p)_H2OHFCH4_ground_state', \
    #      guide='LDA', reg=2e-5, opt_method='newton-cg', pbasis='6-311G(d,p)')
    # 
    # main(f"{inp_lmdb_path1}", out_data_lmdb_folder, 'pbe_631G(2df,p)_H2OHFCH4_ground_state', \
    #      guide='LDA', reg=2e-5, opt_method='newton-cg', pbasis='cc-pVTZ')
    # 
    main(f"{inp_lmdb_path1}", out_data_lmdb_folder, 'pbe_631G(2df,p)_H2OHFCH4_ground_state_RHODF_RIJ_20260425', \
         guide='LDA', reg=0, opt_method='newton-cg', pbasis='aug-cc-pvtz', rhobas='aug-cc-pvtz')
    #main(f"{inp_lmdb_path2}", out_data_lmdb_folder, 'pbe_631G(2df,p)_QH9_ground_state', guide='LDA', reg=0.0, opt_method='newton-cg')

    

    


