# download the project of structure tokenizer
cd src
git clone https://github.com/mjendrusch/salad.git  

# create a specific conda environment for structure tokenizer
cd salad
conda create -n hdprot_tokenizer python=3.10 -y

# Use conda run to execute pip install in that environment
conda run -n hdprot_tokenizer pip install -e .

# move the tokenize and detokenize files to the salad project
cd ..
cp hdprot_structure_autoencoder.py salad/salad/modules
cp hdprot_structure_tokenize.py salad/salad/training
cp hdprot_structure_detokenize.py salad/salad/training
