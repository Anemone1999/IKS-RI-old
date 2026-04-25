import numpy as np
import torch
import pyscf
import pdb

from prepare_data import inspect_lmdb_data_key_value
au2kcal_mol = 627.5094740631


def post_process_lmdb(wy_out_lmdb_path):
    re1=inspect_lmdb_data_key_value(f'{wy_out_lmdb_path}')
    id_list=[]
    conv_flag_list=[]
    opt_t_list=[]
    delta_N_list=[]
    delta_Ts_list=[]
    max_diff_rho_list=[]
    norm_delta_grad_Ts_list=[]
    norm_delta_Veff_list=[]
    for i, result in enumerate(re1):
        data=result[1]
        # keys:
        # 'id', 'mol', 'bp', 'dm_conv', 
        # 'rho_conv', 'conv_flag', 'time_opt', 
        # 'n_iter', 'delta_N', 'delta_Ts', 
        # 'max_diff_rho', 'norm_delta_grad_Ts', 'Veff_ref', 'Veff_WY'
        id=data['id']
        conv_flag=data['conv_flag']
        opt_wall_time=data['time_opt']
        delta_N=data['delta_N']
        delta_Ts=data['delta_Ts']
        max_diff_rho=data['max_diff_rho']
        norm_delta_grad_Ts=data['norm_delta_grad_Ts']
        id_list.append(id)
        conv_flag_list.append(conv_flag)
        if conv_flag:
            opt_t_list.append(opt_wall_time)
            delta_N_list.append(delta_N)
            delta_Ts_list.append(delta_Ts)
            max_diff_rho_list.append(max_diff_rho)
            norm_delta_grad_Ts_list.append(norm_delta_grad_Ts)
            norm_delta_Veff_list.append(np.linalg.norm(data['Veff_WY'] - data['Veff_ref']))
    sample_num=len(id_list)
    conv_num=sum(conv_flag_list)
    mean_opt_t=np.mean(opt_t_list)
    mean_delta_N=np.mean(delta_N_list)
    mean_delta_Ts=np.mean(delta_Ts_list)
    mean_max_diff_rho=np.mean(max_diff_rho_list)
    mean_norm_delta_grad_Ts=np.mean(norm_delta_grad_Ts_list)
    print("Post-processing results:")
    print(f"Total samples: {len(id_list)}")
    print(f"Converged samples: {sum(conv_flag_list)}")
    print(f"Average optimization time (s): {np.mean(opt_t_list)}")
    print(f"Average delta_N: {np.mean(delta_N_list)}")
    print(f"Average delta_Ts: {np.mean(delta_Ts_list)*au2kcal_mol} kcal/mol")
    print(f"Average max_diff_rho: {np.mean(max_diff_rho_list)}")
    print(f"Average norm_delta_grad_Ts: {np.mean(norm_delta_grad_Ts_list)*au2kcal_mol} kcal/mol")
    print(f"Average norm_delta_Veff: {np.mean(norm_delta_Veff_list)*au2kcal_mol} kcal/mol")
    return sample_num, conv_num, mean_opt_t, mean_delta_N, mean_delta_Ts*au2kcal_mol, mean_max_diff_rho, mean_norm_delta_grad_Ts*au2kcal_mol,\
        np.mean(norm_delta_Veff_list)*au2kcal_mol

def check_data_lmdb(wy_out_lmdb_path):
    re1=inspect_lmdb_data_key_value(f'{wy_out_lmdb_path}')
    conv_flag_list=[]
    for i, result in enumerate(re1):
        data=result[1]
        conv_flag=data['conv_flag']
        conv_flag_list.append(conv_flag)
    sample_num=len(conv_flag_list)
    conv_num=sum(conv_flag_list)
    print("Checking WY output lmdb data:")
    print(f"Total samples num: {len(conv_flag_list)}")
    print(f"Converged samples num: {sum(conv_flag_list)}")
    print(f"Not Converged samples num: {sample_num - conv_num}")
    return sample_num - conv_num
    

if __name__=='__main__':
    wyrho_out_lmdb_path='/home/pepe/data/wyrun_outs/pbe_631G(2df,p)_H2OHFCH4_ground_state_WYDM_newton-cg_1e-05.lmdb'
    wydm_out_lmdb_path='/home/pepe/data/wyrun_outs/pbe_631G(2df,p)_H2OHFCH4_ground_state_WYRHO_newton-cg_1e-05.lmdb'

    wydm_QH9_out_lmdb_path='/home/pepe/data/wyrun_outs/pbe_631G(2df,p)_QH9_ground_state_WYRHO_newton-cg_1e-05.lmdb'
    wyrho_QH9_out_lmdb_path='/home/pepe/data/wyrun_outs/pbe_631G(2df,p)_QH9_ground_state_WYDM_newton-cg_1e-05.lmdb'

    wydm_cg_small='/home/pepe/data/wyrun_outs/pbe_631G(2df,p)_H2OHFCH4_ground_state_WYRHO_cg_1e-05.lmdb'
    wyrho_cg_small='/home/pepe/data/wyrun_outs/pbe_631G(2df,p)_H2OHFCH4_ground_state_WYDM_cg_1e-05.lmdb'

    wyrho_noreg_small='/home/pepe/data/wyrun_outs/pbe_631G(2df,p)_H2OHFCH4_ground_state_WYDM_newton-cg_0.0.lmdb'
    wydm_noreg_small='/home/pepe/data/wyrun_outs/pbe_631G(2df,p)_H2OHFCH4_ground_state_WYRHO_newton-cg_0.0.lmdb'

    wydm_noreg_qh9='/home/pepe/data/wyrun_outs/pbe_631G(2df,p)_QH9_ground_state_WYRHO_newton-cg_0.0.lmdb'

    rho321='/home/pepe/data/wyrun_pbasis_6-311G_dp/pbe_3-21g_H2OHFCH4_ground_state_WYDM_newton-cg_0.0.lmdb'
    dm321='/home/pepe/data/wyrun_pbasis_6-311G_dp/pbe_3-21g_H2OHFCH4_ground_state_WYRHO_newton-cg_0.0.lmdb'

    dm321_321='/home/pepe/data/wyrun_pbasis_3-21G/pbe_3-21g_H2OHFCH4_ground_state_WYDM_newton-cg_0.0.lmdb'
    rho321_321='/home/pepe/data/wyrun_pbasis_3-21G/pbe_3-21g_H2OHFCH4_ground_state_WYRHO_newton-cg_0.0.lmdb'

    augcctz_dm='/home/pepe/data/wy_test_basis/wyrun_pbasis_augccpVTZ/pbe_631G(2df,p)_H2OHFCH4_ground_state_WYDM_newton-cg_0.0.lmdb'

    sample_num, conv_num, mean_opt_t, mean_delta_N, mean_delta_Ts,\
    mean_max_diff_rho, mean_norm_delta_grad_Ts, mean_norm_delta_Veff=post_process_lmdb(augcctz_dm)

    #lm1="/home/pepe/data/wydata_pbe_3-21g_H2OHFCH4_ground_state.lmdb"
    #lm2="/home/pepe/data/wydata_pbe_631G(2df,p)_H2OHFCH4_ground_state.lmdb"
    #not_conv_num2=check_data_lmdb(lm2)
    #not_conv_num1=check_data_lmdb(lm1)
    #re1=inspect_lmdb_data_key_value(f'/home/pepe/data/wydata_pbe_631G(2df,p)_H2OHFCH4_ground_state.lmdb')
    #re2=inspect_lmdb_data_key_value(f'/home/pepe/data/wydata_pbe_3-21g_H2OHFCH4_ground_state.lmdb')
    pdb.set_trace()