# AminSFlow

## Installation

```
# clone project
git clone --recursive https://github.com/alideroo/AminSFlow.git
cd AminSFlow
```

```
# create conda virtual environment
conda env create -f env.yml
conda activate AminSFlow
pip install -r requirements.txt
```

## Structure-based protein sequence design

## Data

Download the CATH datasets
CATH 4.2 dataset provided by Generative Models for Graph-Based Protein Design
CATH 4.3 dataset provided by Learning inverse folding from millions of predicted structures

```

bash scripts/download_cath.sh

```
Go check configs/datamodule/cath_4.*.yaml and set data_dir to the path of the downloaded CATH data.

## Training 

```
model=aminsflow_if_esm1b_650m_pifold
exp=fixedbb/${model}
dataset=cath_4.2
name=fixedbb/${dataset}/${model}

python3 ./train.py \
    experiment=${exp} name=${name} \
    task.generator.flow_time_points=30 \
    trainer.accelerator=gpu trainer.devices=2 +trainer.strategy=ddp +trainer.precision=16-mixed
```

## Evaluation/inference on valid/test datasets

```
model=aminsflow_if_esm1b_650m_pifold
python3 test.py \
    experiment_path=logs/fixedbb/cath_4.2/${model} \
    data_split=test ckpt_path=best.ckpt mode=predict
```

## Contact
rczpku@163.com.

