# Copyright (c) 2024 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0


import argparse
from omegaconf import OmegaConf

import numpy as np
from transformers import AutoConfig, AutoTokenizer

import torch
import os

from models.hdprot import HDProt
from utils.scaffolding import motif_name_mapping, get_initial_scaffolding_batches

from biotite.sequence.io.fasta import FastaFile

from pytorch_lightning import seed_everything


def generate(args):
    
    config = OmegaConf.load(f'{args.ckpt_dir}/{args.model_name}/config.yaml')
    OmegaConf.set_struct(config, False)
    seed_everything(args.seed, workers=True)

    tokenizer = AutoTokenizer.from_pretrained(config.model.fm)
    fm_config = AutoConfig.from_pretrained(config.model.fm)

    torch.cuda.set_device(args.device)

    model = HDProt(config.model, fm_config, tokenizer)

    model_state = torch.load(f'{args.ckpt_dir}/{args.model_name}/latest.pth', map_location='cpu')
    model.load_state_dict(model_state)
    del model_state

    model = model.eval()
    model = model.cuda()
    device = next(model.parameters()).device

    print('Generating ...')
    print(f'Key Settings: seq_sampling_strategy: {args.sampling_strategy},', 
          f'unmasking_strategy: {args.unmasking_strategy}, seq_temp: {args.seq_temp},', 
          f'struct_temp: {args.struct_temp}, seq_cfg: {args.seq_cfg}, seq_cfg_schedule: {args.seq_cfg_schedule},',
          f'struct_cfg: {args.struct_cfg}, struct_cfg_schedule: {args.struct_cfg_schedule}, cover_ori_motif: {bool(args.cover_ori_motif)}')
    
    for pdb, ori_pdb in motif_name_mapping.items():
        print(f'Motif-Scaffolding for {pdb}...')
        
        prot_dict = dict(np.load(f'{args.data_dir}/latents/{ori_pdb}_reference.npz'))
        (
            batches, start_idxs_list, 
            end_idxs_list, scaffold_length_list
        ) = get_initial_scaffolding_batches(
            prot_dict, tokenizer, pdb, ori_pdb, args.prot_num, 
            bool(args.cover_ori_motif), device, scale_factor=args.scale_factor
        )
        
        seq_fasta = FastaFile()
        for batch in batches:
            (
                output_seq_tokens, _,
                output_struct_embeds
            ) = model.generate(
                batch=batch, 
                seq_temp=args.seq_temp,
                struct_temp=args.struct_temp,
                sampling_strategy=args.sampling_strategy,
                unmasking_strategy=args.unmasking_strategy,
                seq_cfg=args.seq_cfg, seq_cfg_schedule=args.seq_cfg_schedule,
                struct_cfg=args.struct_cfg, struct_cfg_schedule=args.struct_cfg_schedule,
                seqlen_iter_rate=args.seqlen_iter_rate, task='motif_scaffolding',
                cover_ori_motif=bool(args.cover_ori_motif)
            )

            for i in range(output_seq_tokens.shape[0]):
                # record the generated sequences
                idx = batch['idxs'][i]
                output_seq_results = tokenizer.decode(output_seq_tokens[i], skip_special_tokens=True)
                seq = ''.join(output_seq_results.split(' '))
                seq_len = len(seq)
                seq_fasta[f'SEQUENCE_{idx}_L={seq_len}'] = seq

                # save the struct_embeds
                struct_embed = output_struct_embeds[i] / args.scale_factor  # scale

                save_path = os.path.join(args.saveto, 'struct_latent', pdb)
                os.makedirs(save_path, exist_ok=True)
                np.savez(f"{save_path}/struct_{idx}.npz", latent=struct_embed[1:-1].cpu().detach().numpy(), seq=seq)
        
        # save the sequences and start_end_scaffold info
        save_path = args.saveto
        seq_fasta.write(f"{save_path}/{pdb}.fasta")
        os.makedirs(f"{save_path}/start_end_scaffold", exist_ok=True)
        np.savez(
            f"{save_path}/start_end_scaffold/{pdb}.npz",
            start_idxs_list=start_idxs_list,
            end_idxs_list=end_idxs_list,
            scaffold_length_list=scaffold_length_list
        )
    
    print('Motif-Scaffolding completed!')
    
def main():
    parser = argparse.ArgumentParser()

    parser.add_argument('--seed', type=int, default=42)

    parser.add_argument('--model_name', type=str, required=True)
    parser.add_argument('--ckpt_dir', type=str, default='checkpoints')
    parser.add_argument('--data_dir', type=str, default='data')
    parser.add_argument('--saveto', type=str, required=True)

    parser.add_argument('--device', type=int, default=0)

    parser.add_argument('--prot_num', type=int, default=100)
    parser.add_argument('--scale_factor', type=float, default=0.1875)
    
    parser.add_argument('--seq_temp', type=float, default=1.0)
    parser.add_argument('--struct_temp', type=float, default=0.1)
    parser.add_argument('--sampling_strategy', type=str, default='vanilla')
    parser.add_argument('--unmasking_strategy', type=str, default='deterministic')
    parser.add_argument('--seq_cfg', type=float, default=1.0)
    parser.add_argument('--seq_cfg_schedule', type=str, default='constant')
    parser.add_argument('--struct_cfg', type=float, default=1.0)
    parser.add_argument('--struct_cfg_schedule', type=str, default='constant')
    parser.add_argument('--seqlen_iter_rate', type=int, default=1)
    parser.add_argument('--cover_ori_motif', type=int, default=0)
    
    args = parser.parse_args()

    generate(args)


if __name__ == '__main__':
    main()
