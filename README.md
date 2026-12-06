# Proj2Rep

CT projection encoders for Universal, Adaptive and Refined representations.

Install a suitable PyTorch build, then run `python -m pip install .`. Use `proj2rep --help` to see training, encoding and evaluation commands.

For pretrained inference, download the [model repository](https://huggingface.co/markjiang1/Proj2Rep-CTFM). From the downloaded model directory:

```bash
python -m pip install -r requirements.txt
python infer.py scan --case /path/to/case --region chest --model adapter --draw 0 --source routine --view-stride 1 --output embeddings.npz
```

Adaptive accepts the supported sparse-view inputs; Refined uses full views. See the model repository for supported scanners, prepared input files and usage terms.

- `inference/current/`: standalone inference source for the current pretrained models.
- `src/`, `scripts/`, `experiments/`: model preparation, training, adaptation and evaluation workflows, including COPD/spirometry and fibrosis models.
- `configs/`: workflow and model configuration.
- `tests/`, `public/tests/`: model and pipeline checks.
- `docs/`: data, training and model guides.

The established code layout is preserved. Weights, datasets and workflow intermediates are supplied separately. Figures, manuscript sources and generated research inventories are excluded.

Run the public CPU checks with `PYTHONPATH=public python -m pytest public/tests -q`.

Model checkpoints are hosted on [Hugging Face](https://huggingface.co/markjiang1/Proj2Rep-CTFM).
