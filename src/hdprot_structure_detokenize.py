# Modified from salad
#     salad: https://github.com/mjendrusch/salad/blob/master/salad/training/eval_structure_autoencoder.py

import time
import os

import pickle

from copy import deepcopy

import numpy as np

import jax
import jax.numpy as jnp
import haiku as hk

from salad.aflib.common.protein import to_pdb, from_pdb_string, Protein
from salad.aflib.model.all_atom_multimer import atom37_to_atom14, atom14_to_atom37, get_atom37_mask, get_atom14_mask
from salad.aflib.model.geometry import Vec3Array

from salad.modules.hdprot_structure_autoencoder import Latent2Structure
from salad.modules.config import distance_to_structure_decoder as config_choices
from salad.data.allpdb import slice_dict
from flexloop.utils import parse_options

def model_step(config):
    module = Latent2Structure
    if config.is_decoder:
        module = Latent2Structure
    config = deepcopy(config)
    config.eval = True
    def step(data):
        decoder = module(config)
        out = decoder(data)
        return out
    return step

restype_with_x = np.array(['A', 'R', 'N', 'D', 'C', 'Q', 'E', \
                           'G', 'H', 'I', 'L', 'K', 'M', 'F', \
                            'P', 'S', 'T', 'W', 'Y', 'V', 'X'])

def init_input_data(path, size=1024):
    file_names = os.listdir(path)
    for idx, name in enumerate(file_names):
        if not name.endswith(".npz"):
            continue
        data = np.load(f"{path}/{name}")
        latent = data["latent"]
        seq_len = latent.shape[0]
        if "residue_index" in data:
            resi = data["residue_index"]
        else:
            resi = np.arange(1, latent.shape[0]+1)
        if "aatype" in data:
            aatype = data["aatype"]
        elif "seq" in data:
            seq = str(data["seq"])
            aatype = np.array([restype_with_x.tolist().index(x) for x in seq])
        else:
            aatype = np.zeros_like(resi)
        atom_pos_14 = np.random.randn(seq_len, 14, 3)
        atom_mask_14 = get_atom14_mask(aatype)
        chain = np.zeros_like(resi)
        batch = np.zeros_like(resi)
        data = dict(
            aa_gt=aatype,
            latent=latent,
            residue_index=resi,
            chain_index=chain,
            batch_index=batch,
            all_atom_positions=atom_pos_14,
            all_atom_mask=atom_mask_14,
            seq_mask=aatype != 20,
            residue_mask=atom_mask_14[:, 1]
        )
        data = pad_to_size(data, size=size)
        yield name, data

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
        "HDProt Structure Tokenizer (Decoder)",
        params="src/ae_params/small_inner-200k.jax",
        config="small_inner",
        input_dir="",
        output_dir="",
        time=0.0,
        num_recycle=10,
        jax_seed=42
    )

    print(f"Running decoder with {opt.num_recycle + 1} steps on files in {opt.input_dir}")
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

    path_list = []
    for path in os.listdir(opt.input_dir):
        if os.path.isdir(f"{opt.input_dir}/{path}"):
            path_list.append(path)
    if len(path_list) == 0:
        path_list = ['']
    print("Start decoding...")
    for path in path_list:
        for name, data in init_input_data(f'{opt.input_dir}/{path}', size=1024):
            print(f"Decoding {name} ...")
            
            data["time"] = opt.time
            key, subkey = jax.random.split(key)
            mask = data["all_atom_mask"][:, 1] > 0
            out = model(params, subkey, data)
            
            out["aatype"] = data["aa_gt"]
            out = slice_dict(out, mask)
            atom37 = atom14_to_atom37(out["atom_pos"], out["aatype"])
            atom37_mask = get_atom37_mask(out["aatype"])
            protein = Protein(np.array(atom37), np.array(out["aatype"]),
                            np.array(atom37_mask), np.array(data["residue_index"]),
                            np.array(data["chain_index"]),
                            np.stack([100 * jnp.ones_like(out["aatype"])] * 37, axis=-1))
            pdb_string = to_pdb(protein)

            os.makedirs(f"{opt.output_dir}/{path}", exist_ok=True)
            with open(f"{opt.output_dir}/{path}/{name[:-4]}.pdb", "wt") as f:
                f.write(pdb_string)

    print("All proteins decoded.")
