'''
This file is an example script about how to make your dataset suitable for SPHNet model.
This script will finally output a mdb format file.
You can modify the data reading part according to your data format.
'''
import ase
from ase.io import read,write
import torch
import os

import lmdb
import pickle
import sys
import numpy as np
import cupy as cp
import pdb
from tqdm import tqdm
from sklearn.cluster import KMeans, SpectralClustering

from pyscf import gto, scf, cc, dft

from argparse import Namespace
from apsw import Connection

path='/home/pepe/codebench'
sys.path.append(path)
from FCNN_XC_Potential.relaxed_ccsd import cc_rrdm1
import random


path='/home/pepe/codebench/mofdft_private/datagen_test'
sys.path.append(path)
from datagen import SCFRecorder, scf, get_jaux, build_1c1e_helper_mol,\
      int1c1e_nuc_analytical, int1c1e_int_analytical, compute_coulumb, compute_vext

BOHR2ANG = 1.8897259886

GoogleDriveLink = 'https://drive.google.com/drive/u/0/folders/1LXTC8uaOQzmb76FsuGfwSocAbK5Hshfj'

def _to_cpu(x):
    return cp.asnumpy(x) if cp is not None and hasattr(x, "device") else np.asarray(x)

def get_mol_gpu4pyscf(pos, atomic_numbers, charge=0, multiplicity=1, basis='def2-svp'):
    mol = gto.Mole()
    mol.atom = ''.join([f"{gto.mole._std_symbol(atomic_numbers[i])} {pos[i,0]} {pos[i,1]} {pos[i,2]}\n" for i in range(pos.shape[0])])
    mol.basis = basis
    mol.verbose = 0
    mol.charge = charge
    mol.spin = multiplicity - 1
    mol.build()
    return mol

def gpu4pyscf_dft_calculation(mol, xc='PBE'):
    from gpu4pyscf.dft import rks
    mf = rks.RKS(mol, xc=xc).density_fit()
    mf.kernel()
    dm = mf.make_rdm1()
    e_tot = mf.e_tot

    # 动能（CPU 一电子积分）
    T = mol.intor('int1e_kin')
    dm_cpu = cp.asnumpy(dm) if cp is not None and hasattr(dm, "device") else np.asarray(dm)
    e_kin = np.einsum('ij,ji', dm_cpu, T)

    # CPU 评估 xc 能量，避免 GPU eval_xc 的 NotImplemented
    coords = mf.grids.coords
    weights = mf.grids.weights
    coords_cpu = cp.asnumpy(coords) if cp is not None and hasattr(coords, "device") else np.asarray(coords)
    weights_cpu = cp.asnumpy(weights) if cp is not None and hasattr(weights, "device") else np.asarray(weights)
    ao_cpu = dft.numint.eval_ao(mol, coords_cpu, deriv=1)           # (4, ngrids, nao)
    rho_cpu = dft.numint.eval_rho(mol, ao_cpu, dm_cpu, xctype='GGA')
    exc_cpu = dft.numint.NumInt().eval_xc(mf.xc, rho_cpu, deriv=0)[0]
    e_xc = float(np.sum(exc_cpu * rho_cpu[0] * weights_cpu))

    # Fock 矩阵（GPU 返回 cupy；如需 CPU 可转）
    fock = mf.get_fock(dm=dm)
    fock = cp.asnumpy(fock) if cp is not None and hasattr(fock, "device") else np.asarray(fock)

    return {
        'dm': dm,
        'e_tot': e_tot,
        'e_kin': e_kin,
        'e_xc': e_xc,
        'fock': fock,
        'mf': mf,
    }

def pyscf_CCSD_calculation(mol):
    """
    Run RHF (with DF) + CCSD, return density matrix, total energy,
    kinetic energy, and HF Fock matrix.
    """
    # RHF（用 DF 加速；如需全积分可去掉 density_fit）
    mf = scf.RHF(mol).density_fit()
    mf.kernel()

    # CCSD
    mycc = cc.CCSD(mf)
    mycc.kernel()

    # CCSD 一阶密度矩阵与总能
    dm1_mo = mycc.make_rdm1() #for cc, density matrix is according to mo
    dm1_ao = mycc.mo_coeff @ dm1_mo @ mycc.mo_coeff.T
    dm_ccsd_r = cc_rrdm1(mycc)
    e_tot = mycc.e_tot

    # 动能
    T = mol.intor('int1e_kin')
    e_kin = np.einsum('ij,ji', dm1_ao, T)

    return {
        'dm': dm1_ao,
        'dm_mo': dm1_mo,
        'dm_ccsd_r': dm_ccsd_r,
        'e_tot': e_tot,
        'e_kin': e_kin,
        'mycc': mycc
    }

def build_label(g, num_labels = 16,method = 'kmeans'):
    if num_labels == g.pos.shape[0]:
        g.labels = torch.arange(g.pos.shape[0]).long()
    elif num_labels == 1:
        g.labels = torch.zeros(g.pos.shape[0]).long()
    else:
        try:
            if method == 'kmeans':
                g.labels = torch.tensor(KMeans(n_clusters=num_labels, random_state=0).fit_predict(g.pos.numpy())).long()
            elif method == 'spectral':
                g.labels = torch.tensor(SpectralClustering(
                                                    n_clusters=num_labels,
                                                    eigen_solver="arpack",
                                                    affinity="nearest_neighbors",
                                                ).fit_predict(g.pos.numpy())).long()
        except:
            # Except for # nodes < num_labels
            g.labels = torch.arange(g.num_nodes).long()
    g.num_labels = num_labels

def get_psycf_obj_from_xyz(file_name: str, basis: str='def2-svp', xc: str='b3lyp5',):
    """
    Create a PySCF Mole and DFT object from an XYZ file.

    Args:
        file_name (str): The path to the XYZ file.
        basis (str, optional): The basis set to use. Defaults to 'def2-svp'.
        xc (str, optional): The exchange-correlation functional to use. Defaults to 'b3lyp5'.

    Returns:
        tuple: A tuple containing the PySCF Mole object and the DFT object.
    """
    with open(file_name, 'r') as f:
        lines = f.readlines()

    num_atoms = int(lines[0])
    charge, multiplicity = map(int, lines[1].split())

    atom_lines = lines[2:2+num_atoms]
    atom_info = [line.split() for line in atom_lines]

    mol = gto.Mole()
    mol.atom = ''.join([f"{info[0]} {info[1]} {info[2]} {info[3]}\n" for info in atom_info])
    mol.basis = basis
    mol.verbose = 4
    mol.charge = charge
    mol.spin = multiplicity - 1
    mol.build()
    mf = dft.KS(mol, xc=xc)
    
    return mol, mf

def get_rho_auxbasis_j_ne_fit_coeff(mol, auxmol, dm, scf_summary):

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

def get_grad_from_mol(mol, dm):
    return

def cord2xyz(atom_types, atom_cords):
    xyz = ""
    for i in range(len(atom_cords)):
        xyz += f"{atom_types[i]} {' '.join([str(j) for j in atom_cords[i]])}\n"
    return xyz

def check_spin_multiplicity(xyz_file):
    total_electrons = 0
    try:
        with open(xyz_file, 'r') as f:
            lines = f.readlines()
            # 跳过前两行（原子数和注释行）
            for line in lines[2:]:
                parts = line.split()
                if not parts: continue
                element = parts[0]
                
                # 处理可能带有数字的元素符号 (如 C1, O2)
                element_symbol = ''.join([i for i in element if not i.isdigit()])
                
                if element_symbol in periodic_table:
                    total_electrons += periodic_table[element_symbol]
                else:
                    print(f"Warning: Unknown element {element} in {xyz_file}")
                    
        # 判断奇偶
        if total_electrons % 2 == 0:
            return "Pass (Even)", total_electrons
        else:
            return "FAIL (Odd - Radical?)", total_electrons
            
    except Exception as e:
        return f"Error: {str(e)}", 0

def create_lmdb(file_path, data):  
    # create LMDB environment
    env = lmdb.open(file_path, map_size=80 * 1024 * 1024 * 1024)  
  
    with env.begin(write=True) as txn:   
        txn.put("length".encode("ascii"), pickle.dumps(len(data)))  
  
        for idx, data_dict in enumerate(data):  
            key = idx.to_bytes(length=4, byteorder='big')  
            value = pickle.dumps(data_dict)  
            txn.put(key, value)  
  
    env.close()  

def merge_lmdb_dirs(src_dirs, dst_dir, map_size=None):
    """
    Merge multiple LMDB directories into one LMDB directory.

    Args:
        src_dirs (list[str] or str): list of LMDB directory paths (each containing data.mdb), or a single path.
        dst_dir (str): destination LMDB directory path (will be created if not exists).
        map_size (int, optional): map_size for destination LMDB in bytes. If None, estimate from source sizes.
    Returns:
        dst_dir (str)
    """
    import math
    if isinstance(src_dirs, str):
        src_dirs = [src_dirs]

    # normalize paths
    src_dirs = [str(s) for s in src_dirs]
    os.makedirs(dst_dir, exist_ok=True)

    # estimate map_size if not provided: sum of source data.mdb sizes * 2 (safety)
    if map_size is None:
        total_bytes = 0
        for s in src_dirs:          # s in src_dirs is a folder path containing data.mdb
            data_mdb = os.path.join(s, "data.mdb")
            if os.path.exists(data_mdb):
                total_bytes += os.path.getsize(data_mdb)
        # fallback to 20GB if nothing found
        if total_bytes <= 0:
            total_bytes = 20 * 1024**3
        else:
            total_bytes = int(total_bytes * 2.1)  # safety factor
        map_size = total_bytes

    # open destination env
    dst_env = lmdb.open(dst_dir, map_size=map_size)

    cur_idx = 0
    orig_info = []  # list of (src_dir, count, start_idx, end_idx)

    for s in src_dirs:
        if not os.path.isdir(s):
            print(f"skip non-dir {s}")
            continue
        # open source env readonly
        try:
            src_env = lmdb.open(s, readonly=True, lock=False)
        except Exception as e:
            print(f"failed open {s}: {e}")
            continue

        count = 0
        with src_env.begin() as src_txn:
            cursor = src_txn.cursor()
            # prepare a write txn for this source (commit per source)
            with dst_env.begin(write=True) as dst_txn:
                for k, v in cursor:
                    # skip length or metadata keys if present
                    if k == b"length" or k == b"orig_dbs" or k == b"length".decode("ascii").encode("ascii"):
                        continue
                    # store under new sequential key
                    dst_key = cur_idx.to_bytes(length=4, byteorder='big')
                    dst_txn.put(dst_key, v)
                    cur_idx += 1
                    count += 1
        src_env.close()
        if count > 0:
            orig_info.append({"src": s, "count": count, "start_idx": cur_idx - count, "end_idx": cur_idx - 1})
        print(f"merged {count} entries from {s}")

    # write final metadata: length and orig_dbs mapping
    with dst_env.begin(write=True) as txn:
        txn.put(b"length", pickle.dumps(cur_idx))
        txn.put(b"orig_dbs", pickle.dumps(orig_info))

    dst_env.close()
    print(f"merge complete -> {dst_dir}, total {cur_idx} entries")
    return dst_dir

def inspect_lmdb_data_key_value(lmdb_folder):
    """
    Simplified function to inspect LMDB data and return a list of tuples.
    Each tuple contains a dictionary key and its deserialized value.

    Args:
        lmdb_folder (str): Path to the LMDB folder.

    Returns:
        list: A list of tuples, where each tuple contains a dictionary key and its deserialized value.
    """
    lmdb_folder = os.path.expanduser(lmdb_folder)
    if not os.path.exists(lmdb_folder):
        raise FileNotFoundError(f"Path not found: {lmdb_folder}")

    env = lmdb.open(lmdb_folder, readonly=True, lock=False)
    result = []

    with env.begin() as txn:
        cursor = txn.cursor()
        for k, v in cursor:
            if k in (b"length", b"orig_dbs"):
                continue
            try:
                value = pickle.loads(v)
                result.append((k, value))
            except Exception as e:
                print(f"Failed to deserialize value for key {k}: {e}")

    env.close()
    return result

def make_subset_lmdb(inp_lmdb_folder, out_lmdb_folder, sub_index):
    """
    Create a subset LMDB from an existing LMDB by selecting specific indices.

    Args:
        inp_lmdb_folder (str): Path to the input LMDB folder.
        out_lmdb_folder (str): Path to the output LMDB folder.
    """
    # Open the input LMDB
    inp_env = lmdb.open(inp_lmdb_folder, readonly=True, subdir=True, map_async=True)
    out_env = lmdb.open(out_lmdb_folder, map_size=1048576000000, subdir=True, map_async=True)

    count = 0
    write_count = 0
    with inp_env.begin() as inp_txn:
        cursor = inp_txn.cursor()
        for k, v in tqdm(cursor):
            # 跳过 length 统计键
            if k == b"length":
                count += 1
                continue
            if count not in sub_index:
                count += 1
                continue
            obj = pickle.loads(v)

            cid=obj['id']
            atomic_numbers=obj['atoms']
            pos=obj['pos']
            dm=obj['DM'].type(torch.float64).cpu().numpy()
            fock=obj['Ham']

            mol = get_mol_gpu4pyscf(pos, atomic_numbers)
            mf = rks.RKS(mol, xc='b3lyp5').density_fit()
            dm0 = cp.asarray(dm) if cp is not None else dm
            mf.kernel(dm0=dm0)
            dm_sp = mf.make_rdm1()
            e_tot = mf.e_tot
            T = mol.intor('int1e_kin')
            dm_cpu = cp.asnumpy(dm_sp) if cp is not None else dm_sp
            e_kin = np.einsum('ij,ji', dm_cpu, T)

            # xc 能量（用 CPU numint 评估，避免 GPU eval_xc 限制）
            coords = mf.grids.coords
            weights = mf.grids.weights
            coords_cpu = cp.asnumpy(coords) if cp is not None else coords
            weights_cpu = cp.asnumpy(weights) if cp is not None else weights
            ao_cpu = dft.numint.eval_ao(mol, coords_cpu, deriv=1)
            rho_cpu = dft.numint.eval_rho(mol, ao_cpu, dm_cpu, xctype='GGA')
            exc_cpu = dft.numint.NumInt().eval_xc(mf.xc, rho_cpu, deriv=0)[0]
            e_xc = float(np.sum(exc_cpu * rho_cpu[0] * weights_cpu))

            fock = mf.get_fock(dm=dm_sp)
            fock_cpu = cp.asnumpy(fock) if cp is not None else fock

            new_obj = {
                'id': cid,
                'atoms': atomic_numbers,
                'pos': pos,
                'dm': cp.asnumpy(dm_sp) if cp is not None else dm_sp,
                'e_tot': e_tot,
                'e_kin': e_kin,
                'e_xc': e_xc,
                'fock': fock_cpu,
            }
            
            with out_env.begin(write=True) as out_txn:
                new_key = int(write_count).to_bytes(length=4, byteorder='big')
                out_txn.put(new_key, pickle.dumps(new_obj))
            write_count += 1
            count += 1
    inp_env.close()
    out_env.close()
    
    return count

def build_qclabels_from_lmdb(lmdb_dataset, lmdb_out_DFT=None, lmdb_out_CCSD=None, xc='PBE0'):
    """
    读取 create_lmdb 生成的 LMDB 数据集，对每个分子执行 DFT/CCSD 计算，并将结果写入新的 LMDB。

    Args:
        lmdb_dataset (str): 输入 LMDB 目录。
        lmdb_out_DFT (str, optional): 若提供则输出 DFT 结果 LMDB。
        lmdb_out_CCSD (str, optional): 若提供则输出 CCSD 结果 LMDB。
        xc (str, optional): DFT 功能泛函，默认 PBE0。
    Returns:
        dict: {'DFT': dft_count, 'CCSD': ccsd_count}
    """
    if not os.path.isdir(lmdb_dataset):
        raise FileNotFoundError(f"LMDB dataset not found: {lmdb_dataset}")
    if not (lmdb_out_DFT or lmdb_out_CCSD):
        raise ValueError("At least one of lmdb_out_DFT or lmdb_out_CCSD must be provided.")

    records_DFT = [] if lmdb_out_DFT else None
    records_CCSD = [] if lmdb_out_CCSD else None

    src_env = lmdb.open(lmdb_dataset, readonly=True, lock=False)
    with src_env.begin() as txn:
        length_bytes = txn.get(b"length")
        total_entries = None
        if length_bytes is not None:
            try:
                total_entries = pickle.loads(length_bytes)
            except Exception:
                total_entries = None

        cursor = txn.cursor()
        progress = tqdm(total=total_entries, desc="Processing LMDB molecules")
        for key, value in cursor:
            if key == b"length":
                continue
            entry = pickle.loads(value)
            atomic_numbers = np.asarray(entry['atomic_numbers'], dtype=np.int64)
            pos = np.asarray(entry['xyz'], dtype=float)
            total_charge = int(entry.get('total_charge', 0))
            mol_id = entry.get('id')

            mol = get_mol_gpu4pyscf(pos, atomic_numbers, charge=total_charge)

            if records_DFT is not None:
                dft_res = gpu4pyscf_dft_calculation(mol, xc=xc)
                records_DFT.append({
                    'id': mol_id,
                    'pos': pos,
                    'atomic_numbers': atomic_numbers,
                    'total_charge': total_charge,
                    'dm': _to_cpu(dft_res['dm']),
                    'e_tot': dft_res['e_tot'],
                    'e_kin': dft_res['e_kin'],
                    'e_xc': dft_res['e_xc'],
                    'fock': _to_cpu(dft_res['fock']),
                })

            if records_CCSD is not None:
                ccsd_res = pyscf_CCSD_calculation(mol)
                records_CCSD.append({
                    'id': mol_id,
                    'pos': pos,
                    'atomic_numbers': atomic_numbers,
                    'total_charge': total_charge,
                    'dm': ccsd_res['dm'],
                    'dm_mo': ccsd_res["dm1_mo"],
                    'dm_ccsd_r': ccsd_res["dm_ccsd_r"],
                    'e_tot': ccsd_res['e_tot'],
                    'e_kin': ccsd_res['e_kin'],
                })

            progress.update(1)
        progress.close()
    src_env.close()

    dft_count = 0
    ccsd_count = 0
    if records_DFT is not None:
        create_lmdb(lmdb_out_DFT, records_DFT)
        dft_count = len(records_DFT)
    if records_CCSD is not None:
        create_lmdb(lmdb_out_CCSD, records_CCSD)
        ccsd_count = len(records_CCSD)

    return {'DFT': dft_count, 'CCSD': ccsd_count}

def hdf5_to_pdb(hdf5_path, pdb_path):
    import h5py
    from ase import Atoms
    with h5py.File(hdf5_path, 'r') as f:
        write_count=0
        for i, id in enumerate(f.keys()):
            if i%1==0:
                protein = f[id]
                atomic_numbers_bytes = protein['atom_properties']['atom_names'][:]
                names_str = np.char.decode(atomic_numbers_bytes, encoding='utf-8')
                atomic_numbers = names_str.astype(np.int64)
                vals = protein['atom_properties']['atom_properties_values'][:, :3] # 原数据
                xyz = np.asarray(vals, dtype=float)  # x,y,z 三行 -> (natoms,3)

                total_charge = protein['mol_properties']['total_charge'][()]
                if total_charge!=0:
                    print(f"Skipping charged system {id} with charge {total_charge}")
                    continue
                atoms = Atoms(numbers=atomic_numbers, positions=xyz)
                write(f"{pdb_path}", atoms, append=True)
                write_count+=1

def hdf5_to_lmdb(hdf5_path, lmdb_path):
        """
        从hdf5文件读取数据，保存id、atomic_numbers、xyz、total_charge到lmdb。
        Args:
            hdf5_path (str): hdf5文件路径
            lmdb_path (str): lmdb输出路径
        """
        import h5py
        data = []
        with h5py.File(hdf5_path, 'r') as f:
            for count, id in enumerate(f.keys()):
                protein = f[id]
                atomic_numbers_bytes = protein['atom_properties']['atom_names'][:]
                names_str = np.char.decode(atomic_numbers_bytes, encoding='utf-8')
                atomic_numbers = names_str.astype(np.int64)
                xyz = np.asarray(protein['atom_properties']['atom_properties_values'][:, :3], dtype=float)
                total_charge = protein['mol_properties']['total_charge'][()]
                entry = {
                    'id': id,
                    'atomic_numbers': atomic_numbers,
                    'xyz': xyz,
                    'total_charge': total_charge
                }
                data.append(entry)
                print(f"count: {count}, id: {id}, total_charge: {total_charge}")
        create_lmdb(lmdb_path, data)


if __name__ == "__main__":
    #hdf5_to_lmdb("/data/liupei/QM.hdf5", "/data/liupei/Misato_structures.lmdb")
    re1=inspect_lmdb_data_key_value('/home/pepe/data/invDFT_data_smalls_relaxed_CCSD.lmdb')
    pdb.set_trace()

