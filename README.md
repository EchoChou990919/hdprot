# HD-Prot

This is a PyTorch/GPU implementation of the paper [HD-Prot: A Protein Language Model for Joint Sequence-Structure Modeling with Continuous Structure Tokens](https://arxiv.org/abs/2512.15133):

<p align="center">
  <img src="figs/hdprot_overview.jpg" width="720">
</p>

## Installations

Please download this project and create a conda environment:
```
# download this project
git clone https://github.com/EchoChou990919/hdprot.git

# create a main conda environment
cd hdprot
conda create -n hdprot_main python=3.9 pip
conda activate hdprot_main

# install required packages
pip install torch==2.2.0 torchvision==0.17.0 torchaudio==2.2.0 --index-url https://download.pytorch.org/whl/cu121
pip install -e .
```

Our pretrained model weights are available at [HD-Prot (155M)](https://connectpolyu-my.sharepoint.com/:u:/g/personal/24048486r_connect_polyu_hk/IQAhz7jK_GKtQL-GCJei3nREAdqK4iU3YCJOCk6pw3EwTNE) and [HD-Prot (670M)](https://connectpolyu-my.sharepoint.com/:u:/g/personal/24048486r_connect_polyu_hk/IQBog2uD-uthQ4DaECZX45JyAbyWpZ3UyRegyO2uysrEwj4). 
After downloading, please unzip the checkpoint files and place them under the ```checkpoints``` folder. 
The directory structure should look like:
```
hdprot
  ├─ checkpoints
    ├─ hdprot_155m
      ├─ config.yaml
      └─ latest.pth
    └─ hdprot_670m
      ├─ config.yaml
      └─ latest.pth
  ...
```
If you want to place them somewhere else, please adjust relevant setting, i.e., ```--ckpt_dir```, in the following commands accordingly.

Additionally, we stand on the shoulder of the [salad protein autoencoder](https://github.com/mjendrusch/salad?tab=readme-ov-file#using-the-salad-protein-autoencoders). We provide an automatical script to install it under the ```src``` directory:
```
bash scripts/install_structure_tokenizer.sh
```

## Benchmarks

### Get Ready

We use the CAMEO 2022 dataset, PDB date split dataset, and motif-scaffolding benchmark preprocessed by [DPLM](https://github.com/bytedance/dplm). This preprocessing builds upon resources and protocols from [EigenFold](https://github.com/bjing2016/EigenFold), [MultiFlow](https://github.com/jasonkyuyim/multiflow), and [FrameFlow](https://github.com/microsoft/protein-frame-flow/blob/main/motif_scaffolding/benchmark.csv), and [EvoDiff](https://github.com/microsoft/evodiff/tree/main/examples/scaffolding-pdbs). Please extract those datasets:
```
bash scripts/extract_datasets.sh
```

For evaluations, please install TMalign and Foldseek. We provide an automatical installation script:
```
bash scripts/install_eval_reliance.sh
``` 
Note: datasets are by default placed under the ```data``` directory. If you want to place them somewhere else, please adjust relevant settings, specifically the ```--data_dir``` in the following commands accordingly.

### Unconditional Protein Sequence-Structure Co-Generation

Users can perform unconditional sequence–structure co-generation with HD-Prot using the following commands:
```
# please specify:
model_name=hdprot_670m
struct_temp=0.55
# or
# model_name=hdprot_155m
# struct_temp=0.35

# simultaneously generate protein sequence and structure tokens
python uncon_cogen.py \
    --model_name ${model_name} \
    --ckpt_dir checkpoints \
    --saveto generation-results/${model_name}/uncon_cogen \
    --seq_lens 100 200 300 400 500 \
    --num_seqs 100 \
    --struct_temp ${struct_temp} \
    --struct_cfg 2.0

# detokenize the generated protein structure tokens
conda run -n hdprot_tokenizer python src/salad/salad/training/hdprot_structure_detokenize.py \
    --input_dir generation-results/${model_name}/uncon_cogen/struct_latent \
    --output_dir generation-results/${model_name}/uncon_cogen/decoded_pdb
```

The evaluation can be performed using the following commands:
```
# protein structure prediction by ESMFold
python utils/cal_plddt_dir.py \
    -i generation-results/${model_name}/uncon_cogen \
    -o generation-results/${model_name}/uncon_cogen/esmfold_pdb

# calculate evaluation metrics
python utils/eval_uncon_cogen.py \
    --results_root generation-results/${model_name}/uncon_cogen \
    --designability --diversity --novelty
```
Note: If you do not wish to compute designability, diversity, or novelty metrics, you can omit the corresponding ```--designability```, ```--diversity```, or ```--novelty``` option.

### Motif-Scaffolding 

The ```data/scaffolding_pdbs``` dataset contains the preprocessed protein structure tokens, which is done by this command:
```
# tokenize the protein structures
conda run -n hdprot_tokenizer python src/salad/salad/training/hdprot_structure_tokenize.py \ 
    --input_dir data/scaffolding_pdbs/ori_pdbs \
    --output_dir data/scaffolding_pdbs/latents
```

Users can perform motif-scaffolding with HD-Prot using the following commands:
```
# please specify:
model_name=hdprot_670m 
# or 
# model_name=hdprot_155m

# simultaneously generate scaffold sequence and structure tokens conditioned on the input motif
python scaffolding.py \
    --model_name ${model_name} \
    --ckpt_dir checkpoints \
    --data_dir data/scaffolding_pdbs \
    --saveto generation-results/${model_name}/scaffolding \
    --struct_temp 0.1

# detokenize the generated structure tokens
conda run -n hdprot_tokenizer python src/salad/salad/training/hdprot_structure_detokenize.py \
    --input_dir generation-results/${model_name}/scaffolding/struct_latent \
    --output_dir generation-results/${model_name}/scaffolding/decoded_pdb
```

The evaluation can be performed using the following commands:
```
# protein structure prediction by ESMFold
python utils/cal_plddt_dir.py \
    -i generation-results/${model_name}/scaffolding \
    -o generation-results/${model_name}/scaffolding/esmfold_pdb

# calculate evaluation metrics
python utils/eval_scaffolding.py \
    --data_dir data/scaffolding_pdbs \
    --results_root generation-results/${model_name}/scaffolding
```

### Protein Structure Prediction

Users can perform protein structure prediction with HD-Prot using the following commands:
```
# please specify:
model_name=hdprot_670m
# or
# model_name=hdprot_155m

# please specify:
dataset_name=cameo2022
# or
# dataset_name=pdb_date

# generate protein structure tokens conditioned on the input sequence
python folding.py \
    --model_name ${model_name} \
    --dataset_name ${dataset_name} \
    --ckpt_dir checkpoints \
    --data_dir data \
    --saveto generation-results/${model_name}/folding/${dataset_name} \
    --seqlen_iter_rate 0 \
    --struct_temp 0.0

# detokenize the generated structure tokens
conda run -n hdprot_tokenizer python src/salad/salad/training/hdprot_structure_detokenize.py \
    --input_dir generation-results/${model_name}/folding/${dataset_name}/struct_latent \
    --output_dir generation-results/${model_name}/folding/${dataset_name}/decoded_pdb
```

The evaluation can be completed through the following commands:
```
# calculate evaluation metrics
python utils/eval_for_inv_folding.py \
    --task folding \
    --data_dir data/${dataset_name} \
    --results_root generation-results/${model_name}/folding/${dataset_name}
```

### Inverse Folding

The ```data/cameo2022``` and ```data/pdb_date``` datasets contain the preprocessed protein structure tokens, which is done by this command:
```
dataset_name=cameo2022 
# or 
# dataset_name=pdb_date

# tokenize the protein structures
conda run -n hdprot_tokenizer python src/salad/salad/training/hdprot_structure_tokenize.py \ 
    --input_dir data/${dataset_name}/preprocessed \
    --output_dir data/${dataset_name}/latents
```

Users can perform protein structure prediction with HD-Prot using the following commands:
```
# please specify:
model_name=hdprot_670m 
# or 
# model_name=hdprot_155m

# please specify:
dataset_name=cameo2022 
# or 
# dataset_name=pdb_date

# generate protein sequence conditioned on the input structure
python inv_folding.py \
    --model_name ${model_name} \
    --dataset_name ${dataset_name} \
    --ckpt_dir checkpoints \
    --data_dir data \
    --saveto generation-results/${model_name}/inv_folding/${dataset_name} \
    --seq_temp 0.1
```

The evaluation can be performed using the following commands:
```
# protein structure prediction by ESMFold
python utils/cal_plddt_dir.py \
    -i generation-results/${model_name}/inv_folding/${dataset_name} \
    -o generation-results/${model_name}/inv_folding/${dataset_name}/esmfold_pdb

# calculate evaluation metrics
python utils/eval_for_inv_folding.py \
    --task inv_folding \
    --data_dir data/${dataset_name} \
    --results_root generation-results/${model_name}/inv_folding/${dataset_name}
```

## Training

The pre-processed training data is available at [OneDrive](https://connectpolyu-my.sharepoint.com/:u:/g/personal/24048486r_connect_polyu_hk/IQD2yAR_SiDfR4nG0m8_zSkrAfoTCR0Eif-Z7FLciL2feQI). Please download and unzip it under the ```data``` folder. If you want to place them somewhere else, please adjust relevant setting, i.e.,```--data_dir```, in the following commands accordingly. 

Certain GPUs, including the NVIDIA H20, may trigger a "Signal 8 (SIGFPE): Floating-Point Exception" during mixed-precision training. In our practice, this issue can be resolved by installing a specific version of the cuBLAS library: ```pip install nvidia-cublas-cu12==12.4.5.8```.

In our practice, HD-Prot (670M) is trained on 2 Nvidia H20 (96G) GPUs, taking ~10 days.
```
torchrun --nproc_per_node=2 train.py \
    --model_name hdprot_670m \
    --data_dir data/latents
```

HD-Prot (155M) is trained on 1 Nvidia H20 (96G) GPU, which takes ~7 days.
```
torchrun --nproc_per_node=1 train.py \
    --model_name hdprot_155m \
    --data_dir data/latents
```

See further configurations in ```utils/configs/hdprot_670m.yaml``` and ```utils/configs/hdprot_155m.yaml```. 
<!-- You can make adjustments as needed. -->

## Acknowledgements

HD-Prot draws in part upon the following projects:
- [ByProt](https://github.com/BytedProtein/ByProt) & [DPLM](https://github.com/bytedance/dplm): for the conda environment, the DPLM implementations and the pretrained model weights.
- [MAR](https://github.com/LTH14/mar): for the implementation of DiffLoss and Gaussian diffusion modules.
- [salad](https://github.com/mjendrusch/salad): for the implementation of protein structure autoencoder and the pretrained model weights.

We sincerely thank the authors of these repositories for their invaluable work.

## Citation

```
@inproceedings{
  zhou2026hdprot,
  title={HD-Prot: A Protein Language Model for Joint Sequence-Structure Modeling with Continuous Structure Tokens},
  author={Yi Zhou and Haohao Qu and Yunqing LIU and Shanru Lin and Le Song and Wenqi Fan},
  booktitle={32nd SIGKDD Conference on Knowledge Discovery and Data Mining - AI for Sciences Track},
  year={2026},
}
```

If you have any questions, welcome to contact me by email ([echo-yi.zhou@connect.polyu.hk](mailto:echo-yi.zhou@connect.polyu.hk)). Thank you!
