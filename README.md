# MFC-RFNet for precipitation nowcasting

MFC-RFNet forecasts future radar frames from five consecutive observations. The
default SEVIR configuration predicts 20 frames at 128 × 128 pixels. The CIKM
configuration predicts 10 frames.

The [MFCRFNet model](models/MFCRFNet/unet_wavelet.py) combines a multiscale
conditioning encoder, visual RWKV blocks, and wavelet-guided skip connections.
At inference, the [rectified flow sampler](models/MFCRFNet/schedulers/rf/__init__.py)
starts from Gaussian noise and generates the forecast in five steps.

[Installation](#installation) · [Datasets](#datasets) · [Training](#training) · [Inference](#inference)

## Installation

Run all commands from the repository root. Use an NVIDIA GPU, a CUDA toolkit
with `nvcc`, and a compatible C++ compiler. PyTorch builds the
[WKV extension](models/MFCRFNet/RWKV_model.py) when the model is imported.

The following single-GPU setup uses Python 3.11 and the
[PyTorch 2.9.0 CUDA 13.0 wheels](https://pytorch.org/get-started/previous-versions/#v290).
Choose a matching PyTorch build and CUDA toolkit for your GPU.

```bash
conda create -n mfcrfnet python=3.11 -y
conda activate mfcrfnet
python -m pip install torch==2.9.0 torchvision==0.24.0 --index-url https://download.pytorch.org/whl/cu130
python -m pip install accelerate==1.9.0 diffusers==0.32.2 einops==0.8.0 timm==0.6.13 thop ninja
python -m pip install numpy==2.3.5 scipy==1.17.0 h5py==3.16.0 pandas==2.3.3 PyWavelets==1.7.0
python -m pip install matplotlib==3.10.8 opencv-python==4.10.0.84 moviepy==1.0.3 lpips==0.1.4 Pillow PyYAML tqdm
```

These commands provide an alternative to [requirements.txt](requirements.txt).
That file pins a different environment and omits `thop` and `ninja`. The
data loaders import `moviepy.editor`, which [MoviePy 2 removed](https://zulko.github.io/moviepy/getting_started/updating_to_v2.html).
Use MoviePy 1.0.3 with the current loaders. Weights & Biases logging is disabled by default.

## Datasets

Use the [DiffCast dataset instructions](https://github.com/DeminYu98/DiffCast#datasets)
for the SEVIR source, preprocessing code, and prepared HDF5 files for the other
three datasets. Set the relevant entry in `DATAPATH` in
[datasets/get_datasets.py](datasets/get_datasets.py#L102) to your local path.
Both training and inference use this mapping.

| Dataset | `--dataset` | Path expected by the loader | Input → forecast |
| --- | --- | --- | --- |
| SEVIR | `sevir` | Directory containing `CATALOG.csv` and `data/` with VIL files | 5 → 20 |
| MeteoNet | `meteo` | `meteo_radar.h5` | 5 → 20 |
| Shanghai Radar | `shanghai` | `shanghai.h5` | 5 → 20 |
| CIKM Radar | `cikm` | `cikm.h5` | 5 → 10 |

### Evaluation splits

SEVIR uses a stride of 13 frames. The loader splits events by their UTC timestamps.

| Split | Start (exclusive) | End (inclusive) |
| --- | --- | --- |
| Training | Beginning of the catalog | 2019-01-01 00:00 |
| Validation | 2019-01-01 00:00 | 2019-06-01 00:00 |
| Test | 2019-06-01 00:00 | 2019-12-31 00:00 |

The stride and validation cutoff differ from [DiffCast's loader](https://github.com/DeminYu98/DiffCast/blob/main/datasets/get_datasets.py).
Use identical splits and strides when comparing results.

> **Validation overlap.** The current MeteoNet and Shanghai loaders use the
> test split for validation. CIKM uses the first 2,000 test samples for
> validation. For an independent test score, reserve a separate validation
> split before selecting checkpoints on these datasets.

## Training

After configuring the SEVIR path, start training with validation enabled.

```bash
python run.py --valid
```

The default backbone is `MFCRFNet`. Training uses a batch size of 8, a learning
rate of `1e-4`, and 300 epochs. Each epoch ends with validation. The runner
updates `ckpt-best.pt` when the critical success index (CSI) improves and
writes `ckpt-last.pt` after every epoch. It evaluates the saved checkpoints on
the test set after training.

The default experiment directory is `Exps_cikm/basic_exps/MFCRFNet_sevir_None/`.
It contains `params.yaml`, `logs/`, `checkpoints/`, `valid_samples/`, and
`test_samples/`. Use `--exp_note` to keep separate runs in different directories.

To evaluate the best checkpoint from the default run, use the same experiment settings.

```bash
python run.py --eval --ckpt_milestone best
```

For other datasets, set `--dataset` using the table above. For CIKM, also pass
`--seq_len 15 --frames_out 10`. Keep `--frames_in 5` and `--img_size 128` for
the current encoder and sampler.

## Inference

Place the checkpoint for your dataset in `ckpt/` or pass its full path to
`--ckpt_milestone`. Run the matching command.

```bash
python inference.py --dataset sevir --ckpt_milestone ckpt/sevir-best.pt
python inference.py --dataset meteo --ckpt_milestone ckpt/meteo-best.pt
python inference.py --dataset shanghai --ckpt_milestone ckpt/shanghai-best.pt
python inference.py --dataset cikm --seq_len 15 --frames_out 10 --ckpt_milestone ckpt/cikm-best.pt
```

Use [inference.py](inference.py) for the original SEVIR and MeteoNet weights.
They contain four extra tensors from the `free1` and `free2` layers. The
inference loader ignores these tensors. The strict loader in [run.py](run.py)
rejects them.

For SEVIR, the default output directory is
`Inference_Results/basic_exps/MFCRFNet_sevir_None_inference/test_samples/inference_results/`.

| Output | Contents |
| --- | --- |
| `inference_summary.json` | Sample count, CSI, output directory, and checkpoint path |
| `sample_000000/vil/all.png` | Forecast on the top row and ground truth on the bottom row |
| `sample_000000/vil_in/all.png` | Input radar frames |

## Runtime notes

- **Windows CUDA builds.** If `nvcc` reports `Unknown option '--maxrregcount 60'`,
  use `--maxrregcount=60` and `-Xptxas=-O3` in the compiler flags in
  [RWKV_model.py](models/MFCRFNet/RWKV_model.py#L10).
- **HDF5 workers.** If the data loader reports that HDF5 objects cannot be
  pickled, append `--num_workers 0` to the training or inference command.
- **Test metrics.** The [evaluator](utils/metrics.py) uses LPIPS with AlexNet.
  The first evaluation may download AlexNet weights if they are absent from the local cache.

## Acknowledgments

We thank the authors of [DiffCast](https://github.com/DeminYu98/DiffCast)
for sharing the dataset preparation code and processed data. Please cite
[DiffCast](https://arxiv.org/abs/2312.06734) and the relevant dataset sources
when using these resources.
