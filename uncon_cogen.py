import argparse
from omegaconf import OmegaConf

import numpy as np

from transformers import AutoConfig, AutoTokenizer

import torch
import os

from models.hdprot import HDProt
from pytorch_lightning import seed_everything

from utils.generation import get_initial_uncon_cogen_batch

def generate(args):
    
    config = OmegaConf.load(f'{args.ckpt_dir}/{args.model_name}/config.yaml')
    OmegaConf.set_struct(config, False)
    seed_everything(args.seed, workers=True)
    torch.cuda.set_device(args.device)

    tokenizer = AutoTokenizer.from_pretrained(config.model.fm)
    fm_config = AutoConfig.from_pretrained(config.model.fm)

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
          f'struct_cfg: {args.struct_cfg}, struct_cfg_schedule: {args.struct_cfg_schedule}, seed: {args.seed}')
    
    for idx, seq_len in enumerate(args.seq_lens):
        
        batch = get_initial_uncon_cogen_batch(args.num_seqs, seq_len, tokenizer, device)
        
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
                task='uncon_cogen', progress=True
            )
        output_seq_results = [''.join(seq.split(' ')) for seq in tokenizer.batch_decode(output_seq_tokens, skip_special_tokens=True)]
        
        # save the sequences and struct_embeds
        save_path = args.saveto
        os.makedirs(save_path, exist_ok=True)

        max_iter = seq_len // args.seqlen_iter_rate
        saveto_name = os.path.join(save_path, f"iter_{max_iter}_L_{seq_len}")
        fp_save = open(f"{saveto_name}.fasta", 'w')
        for idx, seq in enumerate( 
            output_seq_results
        ):
            fp_save.write(f">SEQUENCE_{idx}_L={seq_len}\n")
            fp_save.write(f"{seq}\n")
        fp_save.close()

        saveto_name = os.path.join(save_path, 'struct_latent', f"iter_{max_iter}_L_{seq_len}")
        os.makedirs(saveto_name, exist_ok=True)
        for idx, struct_embed in enumerate(output_struct_embeds):
            struct_embed = struct_embed / args.scale_factor
            np.savez(f"{saveto_name}/struct_{idx}.npz", latent=struct_embed[1:-1].cpu().detach().numpy(), seq=output_seq_results[idx])
        
        torch.cuda.empty_cache()
    
    
def main():
    parser = argparse.ArgumentParser()

    parser.add_argument('--seed', type=int, default=999)

    parser.add_argument('--model_name', type=str, required=True)
    parser.add_argument('--ckpt_dir', type=str, default='checkpoints')
    parser.add_argument('--saveto', type=str, default='generation-results')

    parser.add_argument('--device', type=int, default=0)

    parser.add_argument('--seq_lens', type=int, default=[100, 200, 300, 400, 500], nargs='*')
    parser.add_argument('--num_seqs', type=int, default=100)
    parser.add_argument('--scale_factor', type=float, default=0.1875)

    parser.add_argument('--seqlen_iter_rate', type=int, default=1)
    parser.add_argument('--seq_temp', type=float, default=1.0)
    parser.add_argument('--struct_temp', type=float, required=True)
    parser.add_argument('--sampling_strategy', type=str, default='vanilla')
    parser.add_argument('--unmasking_strategy', type=str, default='deterministic')
    parser.add_argument('--seq_cfg', type=float, default=1.0)
    parser.add_argument('--seq_cfg_schedule', type=str, default='constant')
    parser.add_argument('--struct_cfg', type=float, required=True)
    parser.add_argument('--struct_cfg_schedule', type=str, default='constant')
    
    args = parser.parse_args()
        
    generate(args)


if __name__ == '__main__':
    main()
