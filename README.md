# SPLICE

Code for *SPLICE: Sparse Physics Library Identification and Compositional Expansion*.
[Project page](https://lucasandrei.com/pages/splice.html)

![SPLICE overview](assets/fig1.png)

SPLICE keeps a library of neural operators, one per physical mechanism, on top of a frozen operator network.
It composes the library on new dynamics without retraining, discovers new operators from unlabeled
trajectories, and identifies what each operator does against exact solvers.

All Navier-Stokes data comes from [disco-ns](https://huggingface.co/datasets/sogeeking/disco-ns). The network
only sees its pure Euler and diffusion trajectories. Discovery on coupled flows reads its Navier-Stokes
trajectories, never the ones used for scoring.

## Setup
```bash
pip install -r requirements.txt
git clone https://github.com/LouisSerrano/neural-operator-splitting.git nos
cd nos && git checkout 6adbdcd && git apply ../nos_overlay/disco_amp_channel.patch && cp ../nos_overlay/*.py . && cd ..
huggingface-cli download sogeeking/disco-ns --repo-type dataset --local-dir data/disco-ns
huggingface-cli download LucasThil/splice --local-dir checkpoints     # our pretrained network
pytest tests/
```

## Navier-Stokes
```bash
# train the operator network on pure Euler and diffusion trajectories
python -m navier_stokes.train_network --train-h5 data/disco-ns/ns_train_gpu0.h5 \
    --test-h5 data/disco-ns/ns_test_gpu0.h5 --out runs/net --pool 1 --max-k 1

# discover a library without labels, from coupled Navier-Stokes trajectories
python -m navier_stokes.discover --network checkpoints/navier_stokes/r256_s0.pt --data-dir data/disco-ns \
    --arm coupled --reseed --select heldout --out-dir runs/discovery

# score a library on held-out viscosities
python -m navier_stokes.score --network checkpoints/navier_stokes/r256_s0.pt \
    --library runs/discovery/library_s0.pt --data-dir data/disco-ns --out results/score.json
```
`navier_stokes/libraries/` holds the libraries of the paper (supervised, discovered from pure mixtures,
discovered from coupled flows). `python -m navier_stokes.table3` scores all of them.

| Library | NRMSE |
|---|---|
| None (persistence) | 0.741 |
| Supervised | 0.159 |
| Discovered, pure mixtures | 0.177 |
| Discovered, coupled flows | 0.145 |

## 1D
```bash
python -m splice.families --library --out outputs/data --n-test 8
python splice/scripts/train_library_1d.py --data outputs/data/train_K8.npz --out outputs/lib
python splice/scripts/eval_battery.py --ckpt outputs/lib/codebook1d_best.pt \
    --train-npz outputs/data/train_K8.npz --data-dir outputs/data --out outputs/table1.json
```

## Layout
| Folder | Content |
|---|---|
| `navier_stokes/` | 2D: network training, discovery, identification, scoring, libraries |
| `splice/` | 1D: data, models, evaluation; `splice/scripts/` trains and scores the library |
| `tests/` | CPU tests |

Every script takes `--help`. MIT license; the upstream code and the datasets are not redistributed (see `THIRD_PARTY.md`).
