<h1 align="center">Symmetry-Aware Fully-Amortized Optimization with<br/>Scale Equivariant Graph Metanetworks</h1>

<p align="center">
  <a href="https://openreview.net/forum?id=5fY2uzBu1M" target="_blank">
    <img src="https://img.shields.io/badge/View%20Paper-OpenReview-blue" alt="View Paper">
  </a>
</p>

<p align="center">
  <strong>Bart Kuipers, Freek Byrman, Daniel Uyterlinde, and Alejandro García-Castellanos</strong><br/>
  <em>University of Amsterdam</em>
</p>

<p align="center">
  This repository builds upon the codebase from the paper:&nbsp;
  <a href="https://arxiv.org/abs/2406.10685"><strong>Scale Equivariant Graph Metanetworks</strong></a>
</p>

---

## Dataset Setup
To extract the CNN dataset move to the directory `data/` and execute:

```bash
tar -xvf cifar10.tar.xz
# download cifar10 splits
wget https://github.com/AllanYangZhou/nfn/raw/refs/heads/main/experiments/predict_gen_data_splits/cifar10_split.csv -O data/cifar10/cifar10_split.csv
```

⚠️ **Note:** Due to storage limitations, the MLP dataset is *not included* in this repository. It can be made available upon request.

## Configurations

The directory [`configs/cifar10`](configs/cifar10) contains six YAML configuration files.  
Each corresponds to an **optimal hyperparameter setting** found via grid search.

Example:
```
configs/
└── cifar10/
    ├── scalegmn_optimizer_cnn_tanh.yml
    ├── scalegmn_optimizer_mlp_tanh.yml
    └── ...
```

---

## Training

To start training, run the following commands:

```bash
python -u scalegmn_optimizer_cnn_train.py --conf configs/cifar10/scalegmn_optimizer_cnn_tanh.yml
python -u scalegmn_optimizer_mlp_train.py --conf configs/cifar10/scalegmn_optimizer_mlp_tanh.yml
```

## Evaluation

Once the model is trained, you can evaluate it on the test set using:

```bash
python -u scalegmn_optimizer_cnn_test.py --conf configs/cifar10/scalegmn_optimizer_cnn_tanh.yml
python -u scalegmn_optimizer_mlp_test.py --conf configs/cifar10/scalegmn_optimizer_mlp_tanh.yml
```

### Breaking Scale Equivariance

To break the scale equivariance by omitting the canonicalization step simply run the same commands with the --scalegmn_args.<cnn/mlp>_args.break_symmetry flag:

```bash
python -u scalegmn_optimizer_cnn_train.py --conf configs/cifar10/scalegmn_optimizer_cnn_tanh.yml --scalegmn_args.cnn_args.break_symmetry
python -u scalegmn_optimizer_mlp_train.py --conf configs/cifar10/scalegmn_optimizer_mlp_tanh.yml --scalegmn_args.mlp_args.break_symmetry
```


## Citation
If you find this work helpful, please cite the original paper:

```bibtex
@article{kuipers2025metanetworkoptimamortization,
  title     = {Symmetry-Aware Fully-Amortized Optimization with Scale Equivariant Graph Metanetworks},
  author    = {Freek Byrman and Bart Kuipers and Daniel Uyterlinde and Alejandro Garcia-Castellanos},
  booktitle = {UniReps Workshop: Unifying Representations in Neural Models (Extended Abstract Track) at NeurIPS 2025},
  url       = {https://openreview.net/forum?id=5fY2uzBu1M}
  year      = {2025}
}
```

