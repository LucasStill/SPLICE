# Third party code and data

This release contains only our own code (`navier_stokes/`, `splice/`, `nos_overlay/`, `tests/`). It does not redistribute upstream code, pretrained checkpoints or datasets.

## Neural operator splitting (upstream, MIT)
- Repository: https://github.com/LouisSerrano/neural-operator-splitting
- Authors: Louis Serrano et al.
- License: MIT
- Commit used: `6adbdcd735e02f1b05ab662e1b54d14be7ef0d08`

```bash
git clone https://github.com/LouisSerrano/neural-operator-splitting.git nos
cd nos && git checkout 6adbdcd735e02f1b05ab662e1b54d14be7ef0d08
git apply ../nos_overlay/disco_amp_channel.patch   # optional amp_channel input, off by default
cp ../nos_overlay/nos_adapter.py .
```

Our code imports `src.operators.disco`, `src.utils` and `test_time_compute` from this checkout.

## Pretrained checkpoint and dataset (public, not shipped)
- `sogeeking/disco-models`: pretrained Navier Stokes checkpoint evaluated in the paper.
- `sogeeking/disco-ns`: advection, diffusion and Navier Stokes dataset.

## Architecture reference
- https://github.com/RudyMorel/DISCO (`src/models/disco.py`): basis of the simplified operator in `splice/model.py`.
