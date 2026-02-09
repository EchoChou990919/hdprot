import os
os.environ["TORCH_DISTRIBUTED_DEBUG"] = "DETAIL"

import argparse
from omegaconf import OmegaConf

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

from torch.cuda.amp import autocast, GradScaler
from pytorch_lightning import seed_everything

from transformers import AutoConfig, AutoTokenizer

from peft import PeftModel, LoraConfig, get_peft_model
from byprot.models.dplm import DiffusionProteinLanguageModel
import esm

from models.hdprot import HDProt

from utils.dataset import ProteinDataset, HDProtCollater
from utils.training import get_scheduler, eval_struct_embeds
from utils.generation import get_initial_uncon_cogen_batch


def train_one_epoch(train_config, model, loader, optimizer, scheduler, scaler, device):
    
    model.train()
    loss_total = 0

    for i, batch in enumerate(loader):
        
        input_seq_ids = batch.pop('input_ids').to(device)
        input_struct_embeds = batch.pop('struct_latent').to(device)
        position_ids = batch.pop('residue_index').to(device)
        seq_len = torch.mean((batch['input_mask']).sum(axis=1).float())
        
        try:
            with autocast():
                model_out = model(input_seq_ids=input_seq_ids, input_struct_embeds=input_struct_embeds, 
                                  complementary_masking=train_config.complementary_masking, 
                                  cfg_training=train_config.cfg_training, seq_reweighting=train_config.seq_reweighting, 
                                  struct_reweighting=train_config.struct_reweighting, position_ids=position_ids)
                
                seq_ce_loss = model_out['seq_ce_loss']
                struct_diff_loss = model_out['struct_diff_loss']
                loss = train_config.seq_struct_ratio * seq_ce_loss + struct_diff_loss

                loss_total += loss.item()
            
            optimizer.zero_grad()
            
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            
            if ((i + 1) % 10 == 0) & (dist.get_rank() == 0):
                print(f"step [{i+1}/{len(loader)}], seq_len: {seq_len:.3f}, loss: {loss.item():.3f} (ce_loss: {seq_ce_loss.item():.3f}, diff_loss: {struct_diff_loss.item():.3f})")
                
        except RuntimeError as e:
            if 'out of memory' in str(e):
                print(f'CUDA OOM, skipping batch [{i+1}/{len(loader)}]')
                for p in model.parameters():
                    if p.grad is not None: del p.grad
                torch.cuda.empty_cache()
                continue
            else:
                print("Uncaught error " + str(e))
                break
    
    scheduler.step()
    
    return loss_total / len(loader)

def validate_by_generation(val_config, tokenizer, model, device):

    print(f"Device {device} entering validation")
    torch.distributed.barrier()
    
    torch.cuda.empty_cache()

    model.eval()
    # esm_model, _ = esm.pretrained.load_model_and_alphabet(f'{args.ckpt_dir}/{args.esm_path}')
    esm_model, _ = esm.pretrained.esm2_t33_650M_UR50D()
    esm_model = esm_model.to(device)
    esm_model.eval()
    
    for idx, seq_len in enumerate(val_config.eval_seq_lens):
        
        batch = get_initial_uncon_cogen_batch(val_config.num_seqs, seq_len, tokenizer, device)

        with torch.cuda.amp.autocast():
            (
                output_seq_tokens, 
                output_seq_scores, 
                output_struct_embeds
            ) = model.generate(
                batch=batch, 
                seq_temp=val_config.seq_temp,
                struct_temp=val_config.struct_temp,
                sampling_strategy=val_config.sampling_strategy,
                unmasking_strategy=val_config.unmasking_strategy,
                seq_cfg=val_config.seq_cfg, seq_cfg_schedule=val_config.seq_cfg_schedule,
                struct_cfg=val_config.struct_cfg, struct_cfg_schedule=val_config.struct_cfg_schedule,
                seqlen_iter_rate=val_config.seqlen_iter_rate,
                task='uncon_cogen'
            )
        
        output_seq_scores = output_seq_scores[:, 1:-1]
        output_struct_embeds = output_struct_embeds[:, 1:-1, :]

        # we attempt to evaluate the quality of the generated sequences by computing the logits of ESM-2
        with torch.no_grad():
            esm_scores = esm_model(output_seq_tokens, repr_layers=[])['logits']
        esm_scores = torch.nn.functional.softmax(esm_scores, dim=-1)
        esm_scores = torch.gather(esm_scores, dim=-1, index=output_seq_tokens.unsqueeze(-1))
        esm_scores = esm_scores[:, 1:-1].mean(dim=1).squeeze()
        esm_scores = esm_scores.cpu().numpy()
        
        # we attempt to evaluate the quality of the generated structure embeddings
        # by computing FID against real structure embeddings (training data)
        fid, pos_wise_fid = eval_struct_embeds(val_config, output_struct_embeds)

        if dist.get_rank() == 0:
            print(f'generated {val_config.num_seqs} sequences of length {seq_len}')
            print(f'mean seq_scores: {output_seq_scores.mean().item():.3f}; mean esm_scores: {esm_scores.mean().item():.3f}')
            print(f'mean fid: {fid:.3f}, mean position-wise fid: {pos_wise_fid:.3f}')
    
    del esm_model
    del output_seq_scores
    del output_seq_tokens
    del output_struct_embeds
    torch.cuda.empty_cache()
    
    return None

def setup():
    dist.init_process_group(backend="nccl")

def cleanup():
    dist.destroy_process_group()

def rank0_print(msg):
    if dist.get_rank() == 0:
        print(msg)

def parse_training_args():
    
    parser = argparse.ArgumentParser()
    
    parser.add_argument('--ckpt_dir', type=str, default='checkpoints')
    parser.add_argument('--data_dir', type=str, default='data/latents')
    parser.add_argument('--config_dir', type=str, default='utils/configs')
    
    parser.add_argument('--date', type=str, default='260101', help='a note to identify the training')
    parser.add_argument('--model_name', type=str, default='hdprot_670m', )
    parser.add_argument('--prev_ckpt_path', type=str, default='', help='path to previous checkpoint to load model weights from')
    parser.add_argument('--prev_state_path', type=str, default='', help='path to previous checkpoint to load optimizer and scheduler states from')

    args = parser.parse_args()
    
    return args

def main():

    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)

    setup()

    # parse args and setup configs
    args = parse_training_args()
    config = OmegaConf.load(f'{args.config_dir}/{args.model_name}.yaml')
    OmegaConf.set_struct(config, False)
    model_config = config.model
    train_config = config.train
    val_config = config.val
    fm_config = AutoConfig.from_pretrained(model_config.fm)

    # set seed
    seed_everything(train_config.seed, workers=True)

    # create dataset and dataloader
    train_config.data_dir = args.data_dir
    dataset = ProteinDataset(train_config)
    sampler = DistributedSampler(dataset, shuffle=True)

    tokenizer = AutoTokenizer.from_pretrained(model_config.fm)
    hdprot_collate_fn = HDProtCollater(tokenizer)
    train_dataloader = DataLoader(dataset, batch_size=train_config.batch_size, sampler=sampler, 
                                  drop_last=True, num_workers=train_config.num_workers, collate_fn=hdprot_collate_fn)
    
    # create our model
    model = HDProt(model_config, fm_config, tokenizer)
    
    # lora: load pre-trained model states, initialize lora and custom params
    if train_config.lora:
        rank0_print('Loading pre-trained model ...')
        fm_state_dict = DiffusionProteinLanguageModel.from_pretrained(model_config.fm).state_dict()
        model.load_state_dict({k.replace('net.', ''): v for k, v in fm_state_dict.items()}, strict=False)
        del fm_state_dict
        
        if len(args.prev_ckpt_path) == 0:
            rank0_print('Initializing LoRA ...')
            lora_config = LoraConfig(
                r=model_config.lora.lora_rank,
                target_modules=model_config.lora.lora_target_module.split(','),
                modules_to_save=model_config.lora.modules_to_save.split(','),
                inference_mode=False,
                lora_alpha=model_config.lora.lora_alpha,
                lora_dropout=model_config.lora.lora_dropout,
            )
            model = get_peft_model(model, lora_config)
        else:
            rank0_print(f'Loading pre-trained LoRA modules from {args.ckpt_dir}/{args.prev_ckpt_path} ...')
            custom_params_dict = torch.load(f'{args.ckpt_dir}/{args.prev_ckpt_path}/custom_params.pth')
            model.struct_mask_token.data = custom_params_dict['struct_mask_token']
            model.esm.z_proj.load_state_dict(custom_params_dict['z_proj'], strict=True)
            model.diffloss.load_state_dict(custom_params_dict['diffloss'], strict=True)
            del custom_params_dict
            model = PeftModel.from_pretrained(model, f'{args.ckpt_dir}/{args.prev_ckpt_path}')
        
        rank0_print('Setting LoRA modules and our modules trainable ...')
        for name, param in model.named_parameters():
            if ('lora' in name) or ('modules_to_save' in name):
                param.requires_grad = True
            elif ('struct_mask_token' in name) or ('z_proj' in name) or ('diffloss' in name):
                param.requires_grad = True
            else:
                param.requires_grad = False
    
    # training from scratch: no pre-trained model loaded
    elif train_config.from_scratch:
        # as using rope, no grad for position_embeddings
        for name, param in model.named_parameters():
            if 'position_embeddings' in name:
                param.requires_grad = False
        rank0_print('Training from scratch, no pre-trained model loaded ...')
    
    # full model fine-tuning: load pre-trained model states
    else:
        if len(args.prev_ckpt_path) == 0:
            rank0_print(f'Loading pre-trained model from {model_config.fm} ...')
            fm_state_dict = DiffusionProteinLanguageModel.from_pretrained(model_config.fm).state_dict()
            model.load_state_dict({k.replace('net.', ''): v for k, v in fm_state_dict.items()}, strict=False)
            del fm_state_dict
        else:
            rank0_print(f'Loading fine-tuned model from {args.ckpt_dir}/{args.prev_ckpt_path}.pth ...')
            model_state = torch.load(f'{args.ckpt_dir}/{args.prev_ckpt_path}.pth', map_location='cpu')
            model.load_state_dict(model_state, strict=True)
            del model_state
        
        # as using rope, no grad for position_embeddings
        for name, param in model.named_parameters():
            if 'position_embeddings' in name:
                param.requires_grad = False
        rank0_print('Preserving the full model trainable ...')

    # move model to device and setup ddp
    model = model.to(device)
    model_without_ddp = model

    # if args.parallel:
    if train_config.parallel:
        model = DDP(model, device_ids=[local_rank])
        model_without_ddp = model.module

    # print model parameter counts
    total_params = sum(p.numel() for p in model.parameters()) / 1e6
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
    trainable_prop = trainable_params / total_params
    rank0_print(f"total params: {total_params:.1f} M; trainable params: {trainable_params:.1f} M; proportion of trainable params: {trainable_prop*100:.1f}%")

    # setup optimizer, scheduler, scaler
    optimizer = torch.optim.AdamW(model.parameters(filter(lambda p: p.requires_grad, model.parameters())), lr=train_config.lr_init, betas=(0.9, 0.95), weight_decay=1e-2)
    scheduler = get_scheduler(train_config, optimizer)
    scaler = GradScaler(enabled=True)

    if len(args.prev_state_path) == 0:
        rank0_print('Initializing optimizer and scheduler states ...')
        current_epoch = 0
    else:
        rank0_print('Loading optimizer and scheduler states ...')
        other_state = torch.load(f'{args.ckpt_dir}/{args.prev_state_path}.pth', map_location='cpu')
        optimizer.load_state_dict(other_state['optimizer_state_dict'])
        scheduler.load_state_dict(other_state['scheduler_state_dict'])
        current_epoch = other_state['epoch'] + 1
        del other_state
    
    # training loop
    rank0_print(f"Key settings: complementary_masking: {train_config.complementary_masking}, cfg_training: {train_config.cfg_training}, crop_longer_prot: {train_config.crop_longer_prot}, seq_reweighting: {train_config.seq_reweighting}, struct_reweighting: {train_config.struct_reweighting}")
    
    save_path = os.path.join(args.ckpt_dir, f'{args.date}_{args.model_name}')
    os.makedirs(save_path, exist_ok=True)
    with open(save_path + '/config.yaml', 'w') as f:
        OmegaConf.save(config, f)
    for epoch in range(current_epoch, train_config.total_epochs):

        current_lr = optimizer.param_groups[0]['lr']
        rank0_print(f'epoch {epoch} training start, current learning rate is {current_lr}')
        
        # train one epoch
        sampler.set_epoch(epoch)
        train_loss = train_one_epoch(train_config, model, train_dataloader, optimizer, scheduler, scaler, device)
        
        # save latest model states
        if dist.get_rank() == 0:
            print(f"epoch {epoch}, train_loss: {train_loss:.3f}")
        
            try:
                if train_config.lora:
                    os.makedirs(f'{save_path}/latest', exist_ok=True)
                    model_without_ddp.save_pretrained(f'{save_path}/latest')
                    torch.save({
                        'struct_mask_token': model_without_ddp.base_model.model.struct_mask_token.data,
                        'z_proj': model_without_ddp.base_model.model.esm.z_proj.state_dict(),
                        'diffloss': model_without_ddp.base_model.model.diffloss.state_dict(),
                    }, save_path + f'/latest/custom_params.pth')
                    torch.save({
                        "epoch": epoch,
                        "optimizer_state_dict": optimizer.state_dict(),
                        "scheduler_state_dict": scheduler.state_dict(),
                    }, save_path + '/latest_other_state.pth')
                else:
                    torch.save(model_without_ddp.state_dict(), save_path + f'/latest.pth')
                    torch.save({
                        "epoch": epoch,
                        "optimizer_state_dict": optimizer.state_dict(),
                        "scheduler_state_dict": scheduler.state_dict()
                    }, save_path + f'/latest_other_state.pth')
                
                print(f'Latest Model states saved!')
                        
            except RuntimeError as e:
                print("Uncaught error " + str(e))
        
        # validate by unconditional sequence-structure co-generation
        if ((epoch + 1) % val_config.ckpt_period == 0) & (dist.get_rank() == 0):
            try:
                val_metrics = validate_by_generation(val_config, tokenizer, model_without_ddp, device)
            except RuntimeError as e:
                print("Uncaught error " + str(e))

    # save the final model states
    if (train_config.lora) & (dist.get_rank() == 0):
        model_without_dp = model_without_dp.merge_and_unload()
        torch.save(model_without_dp.state_dict(), save_path + f'/latest.pth')
    
    cleanup()

if __name__ == "__main__":
    main()
