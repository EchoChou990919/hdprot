import argparse
from omegaconf import OmegaConf

import numpy as np
from transformers import AutoConfig, AutoTokenizer

import torch
import os

from models.hdprot import HDProt
from utils.generation import get_initial_folding_batch
from pytorch_lightning import seed_everything

from biotite.sequence.io.fasta import FastaFile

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
          f'struct_cfg: {args.struct_cfg}, struct_cfg_schedule: {args.struct_cfg_schedule},', 
          f'seqlen_iter_rate: {args.seqlen_iter_rate}, task: {args.task}, seed: {args.seed}')
    
    fasta_path = os.path.join(args.data_dir, args.dataset_name, 'aatype.fasta')
    fasta_file = FastaFile.read(fasta_path)
    for i, (pdb_name, sequence) in enumerate(fasta_file.items()):
        print(f'Structure prediction for test protein No.{i+1}: {pdb_name}...')
        batch = get_initial_folding_batch(sequence, tokenizer, device)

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
                seqlen_iter_rate=args.seqlen_iter_rate,
                task=args.task
            )
        
        output_seq = [''.join(seq.split(' ')) for seq in tokenizer.batch_decode(output_seq_tokens, skip_special_tokens=True)][0]
        assert output_seq == sequence, "The output sequence and input sequence do not match!"
        
        struct_embed = output_struct_embeds[0] / args.scale_factor
        
        save_path = os.path.join(args.saveto, 'struct_latent')
        os.makedirs(save_path, exist_ok=True)
        np.savez(f"{save_path}/{pdb_name}.npz", latent=struct_embed[1:-1].cpu().detach().numpy(), seq=sequence)
    
    print('Structure prediction completed!')
    
def main():
    parser = argparse.ArgumentParser()

    parser.add_argument('--seed', type=int, default=999)
    
    parser.add_argument('--model_name', type=str, required=True)
    parser.add_argument('--dataset_name', type=str, required=True)
    parser.add_argument('--ckpt_dir', type=str, default='checkpoints')
    parser.add_argument('--data_dir', type=str, default='data')
    parser.add_argument('--saveto', type=str, required=True)

    parser.add_argument('--device', type=int, default=0)

    parser.add_argument('--seqlen_iter_rate', type=int, default=0)
    parser.add_argument('--seq_temp', type=float, default=1.0)
    parser.add_argument('--struct_temp', type=float, default=0.0)
    parser.add_argument('--sampling_strategy', type=str, default='vanilla')
    parser.add_argument('--unmasking_strategy', type=str, default='deterministic')
    parser.add_argument('--seq_cfg', type=float, default=1.0)
    parser.add_argument('--seq_cfg_schedule', type=str, default='constant')
    parser.add_argument('--struct_cfg', type=float, default=1.0)
    parser.add_argument('--struct_cfg_schedule', type=str, default='constant')
    
    parser.add_argument('--scale_factor', type=float, default=0.1875)

    parser.add_argument('--task', type=str, default='folding')
    
    args = parser.parse_args()
        
    generate(args)


if __name__ == '__main__':
    main()
