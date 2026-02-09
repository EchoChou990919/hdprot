# install TMscore and TMalign
cd src
g++ -static -O3 -ffast-math -lm -o TMscore TMscore.cpp
sudo mv TMscore /usr/local/bin/

g++ -static -O3 -ffast-math -lm -o TMalign TMalign.cpp
sudo mv TMalign /usr/local/bin/

# install foldseek
cd ..
conda install -c conda-forge -c bioconda foldseek

# download PDB and SwissProt databases for Foldseek
cd data
mkdir foldseek-pdb
cd foldseek-pdb
foldseek databases PDB pdb tmp 

cd ..
mkdir foldseek-swissprot
cd foldseek-swissprot
foldseek databases Alphafold/Swiss-Prot afdb tmp 
