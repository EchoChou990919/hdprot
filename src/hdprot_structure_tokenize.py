# Modified from salad
#     salad: https://github.com/mjendrusch/salad/blob/master/salad/training/eval_structure_autoencoder.py

import time
import os

import pickle

from copy import deepcopy

import numpy as np
import pandas as pd

import jax
import jax.numpy as jnp
import haiku as hk

from salad.aflib.common.protein import to_pdb, from_pdb_string, from_mmcif_string, Protein
from salad.aflib.model.all_atom_multimer import atom37_to_atom14, atom14_to_atom37, get_atom37_mask
from salad.aflib.model.geometry import Vec3Array

from salad.modules.hdprot_structure_autoencoder import Structure2Latent
from salad.modules.config import distance_to_structure_decoder as config_choices
from salad.data.allpdb import slice_dict
from flexloop.utils import parse_options

def model_step(config):
    module = Structure2Latent
    
    config = deepcopy(config)
    config.eval = True
    def step(data):
        decoder = module(config)
        out = decoder(data)
        return out
    return step

def parse_mmcif_dataset(path, df, size=1024):
    for idx, row in df.iterrows():
        prot_name = row["pdb_id"]
        chain_id = row["chain_id"].split(",")[0]
        if idx % 500 == 0:
            print(f"Processing {idx}/{len(df)}: {prot_name}_{chain_id}")
        try:
            with open(f"{path}/{prot_name}.cif", "rt") as f:
                protein = from_mmcif_string(mmcif_str=f.read(), chain_id=chain_id)
        except Exception as e:
            print(f"Error processing {idx}/{len(df)} {prot_name}_{chain_id}: {e}")
            continue
        atom_pos_37 = protein.atom_positions
        atom_mask_37 = protein.atom_mask
        aatype = protein.aatype
        resi = protein.residue_index
        chain = protein.chain_index
        batch = jnp.zeros_like(protein.residue_index)
        atom_pos_14, atom_mask_14 = atom37_to_atom14(
            aatype, Vec3Array.from_array(atom_pos_37), atom_mask_37)
        atom_pos_14 = atom_pos_14.to_array()
        data = dict(
            aa_gt=aatype,
            residue_index=resi,
            chain_index=chain,
            batch_index=batch,
            all_atom_positions=atom_pos_14,
            all_atom_mask=atom_mask_14,
            seq_mask=aatype != 20,
            residue_mask=atom_mask_37[:, 1]
        )
        data = pad_to_size(data, size=size)
        yield f"{prot_name}_{chain_id}", data

def parse_input_pdb_data(pdb_dir, pdb_names, size=1024):
    for pdb_name in pdb_names:
        pdb_file_path = f"{pdb_dir}/{pdb_name}.pdb"
        with open(pdb_file_path, "rt") as f:
            protein = from_pdb_string(f.read())
        atom_pos_37 = protein.atom_positions
        atom_mask_37 = protein.atom_mask
        aatype = protein.aatype
        resi = protein.residue_index
        chain = protein.chain_index
        batch = jnp.zeros_like(protein.residue_index)
        atom_pos_14, atom_mask_14 = atom37_to_atom14(
            aatype, Vec3Array.from_array(atom_pos_37), atom_mask_37)
        atom_pos_14 = atom_pos_14.to_array()
        data = dict(
            aa_gt=aatype,
            residue_index=resi,
            chain_index=chain,
            batch_index=batch,
            all_atom_positions=atom_pos_14,
            all_atom_mask=atom_mask_14,
            seq_mask=aatype != 20,
            residue_mask=atom_mask_37[:, 1]
        )
        data = pad_to_size(data, size=size)
        yield pdb_name, data

def parse_input_pkl_data(pkl_dir, pdb_names, size=1024):
    for idx, pdb_name in enumerate(pdb_names):
        try:
            pkl_file_path = f"{pkl_dir}/{pdb_name}.pkl"
            with open(pkl_file_path, "rb") as f:
                pkl_data = pickle.load(f)
            
            atom_pos_37 = pkl_data['atom_positions']
            atom_mask_37 = pkl_data['atom_mask']
            aatype = pkl_data['aatype']
            resi = pkl_data['residue_index']
            chain = pkl_data['chain_index']
            batch = jnp.zeros_like(pkl_data['residue_index'])
            
            atom_pos_14, atom_mask_14 = atom37_to_atom14(
                aatype, Vec3Array.from_array(atom_pos_37), atom_mask_37)
            atom_pos_14 = atom_pos_14.to_array()

            seq_mask = (aatype < 20)
            seq_mask_idx = [i for i, m in enumerate(seq_mask) if m]
            seq_mask[seq_mask_idx[0]: seq_mask_idx[-1]+1] = True  # make the mask continuous
            data = dict(
                aa_gt=aatype,
                residue_index=resi,
                chain_index=chain,
                batch_index=batch,
                all_atom_positions=atom_pos_14,
                all_atom_mask=atom_mask_14,
                seq_mask=seq_mask,
                residue_mask=seq_mask
            )
            
        except Exception as e:
            print(f"Error processing {idx}/{len(pdb_names)} {pdb_name}: {e}")
            continue
        
        data = pad_to_size(data, size=size)
        yield pdb_name, data

def pad_to_size(data, size):
    result = dict()
    for key, item in data.items():
        if item.shape[0] < size:
            delta = size - item.shape[0]
            item = np.concatenate((
                item,
                np.zeros([delta] + list(item.shape[1:]), dtype=item.dtype)
            ))
        result[key] = item
    return result

if __name__ == "__main__":
    opt = parse_options(
        "HDProt Structure Tokenizer (Encoder)",
        params="src/ae_params/small_inner-200k.jax",
        config="small_inner",
        input_dir="",
        output_dir="",
        time=0.0,
        num_recycle=10,
        jax_seed=42
    )

    print(f"Encoding protein structures from {opt.input_dir} to {opt.output_dir} ...")
    os.makedirs(opt.output_dir, exist_ok=True)
    prots_pdb = [name[:-4] for name in os.listdir(opt.input_dir) if name.endswith(".pdb")]
    prots_pkl = [name[:-4] for name in os.listdir(opt.input_dir) if name.endswith(".pkl")]
    prots_processed = [name[:-4] for name in os.listdir(opt.output_dir) if name.endswith(".npz")]
    prots_to_encode_pdb = set(prots_pdb) - set(prots_processed)
    prots_to_encode_pkl = set(prots_pkl) - set(prots_processed)

    start = time.time()

    config = getattr(config_choices, opt.config)
    config.eval = True
    config.num_recycle = opt.num_recycle
    key = jax.random.PRNGKey(opt.jax_seed)
    _, model = hk.transform(model_step(config))
    model = jax.jit(model)

    print("Loading model parameters...")
    start = time.time()
    with open(opt.params, "rb") as f:
        params = pickle.load(f)
    print(f"Model parameters loaded in {time.time() - start:.3f} seconds.")

    print("Start encoding...")
    
    for prot, data in parse_input_pkl_data(
            opt.input_dir, prots_to_encode_pkl, size=1024):
        print(f"Encoding {prot} ...")
        
        data["time"] = opt.time
        key, subkey = jax.random.split(key)
        mask = data["seq_mask"]
        out = model(params, subkey, data)
        out = slice_dict(out, mask)
        
        # dict with keys: aatype, residue_index, latent
        os.makedirs(opt.output_dir, exist_ok=True)
        np.savez_compressed(
            f"{opt.output_dir}/{prot}.npz",
            **out
        )
    
    for prot, data in parse_input_pdb_data(
            opt.input_dir, prots_to_encode_pdb, size=1024):
        print(f"Encoding {prot} ...")

        data["time"] = opt.time
        key, subkey = jax.random.split(key)
        mask = data["all_atom_mask"][:, 1] > 0
        out = model(params, subkey, data)
        out = slice_dict(out, mask)
        
        # dict with keys: aatype, residue_index, latent
        os.makedirs(opt.output_dir, exist_ok=True)
        np.savez_compressed(
            f"{opt.output_dir}/{prot}.npz",
            **out
        )
        
    print("All proteins encoded.")
