import torch

def recursive_to(obj, device):
    if isinstance(obj, torch.Tensor):
        if device == "cpu":
            return obj.cpu()
        try:
            return obj.cuda(device=device, non_blocking=True)
        except RuntimeError:
            return obj.to(device)
    elif isinstance(obj, list):
        return [recursive_to(o, device=device) for o in obj]
    elif isinstance(obj, tuple):
        return tuple(recursive_to(o, device=device) for o in obj)
    elif isinstance(obj, dict):
        return {k: recursive_to(v, device=device) for k, v in obj.items()}

    else:
        return obj
        
def get_initial_uncon_cogen_batch(num_seqs, length, tokenizer, device):

    seq = ['<mask>'] * length
    seq = [''.join(seq)]
    init_seq = seq * num_seqs

    batch = tokenizer.batch_encode_plus(init_seq,
                                add_special_tokens=True,
                                padding="longest",
                                return_tensors='pt')
    batch = {
        'input_ids':  batch['input_ids'],
        'input_mask': batch['attention_mask'].bool(),
    }
    batch = recursive_to(batch, device)
    
    return batch

def get_initial_folding_batch(init_sequence, tokenizer, device):
    
    batch = tokenizer.batch_encode_plus([init_sequence],
                                add_special_tokens=True,
                                padding="longest",
                                return_tensors='pt')
    batch = {
        'input_ids':  batch['input_ids'],
        'input_mask': batch['attention_mask'].bool(),
    }
    
    batch = recursive_to(batch, device)
    
    return batch

def get_initial_inv_folding_batch(init_structure, tokenizer, device):

    seq_len = init_structure.shape[0]
    init_seq = '<mask>' * seq_len

    batch = tokenizer.batch_encode_plus([init_seq],
                                        add_special_tokens=True,
                                        padding="longest",
                                        return_tensors='pt')
    
    struct_latent = torch.cat(
        (
            torch.zeros(1, 20),
            torch.tensor(init_structure),
            torch.zeros(1, 20),
        )
    )
    struct_latent = struct_latent.mul_(0.1875)
    struct_latent = struct_latent.unsqueeze(0)  # add batch dim

    batch = {
        'input_ids':  batch['input_ids'],
        'input_mask': batch['attention_mask'].bool(),
        "struct_latent": struct_latent,
    }
    
    batch = recursive_to(batch, device)
    
    return batch