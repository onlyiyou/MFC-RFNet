# MFC-RFNet

## Datasets

Follow [DiffCast](https://github.com/DeminYu98/DiffCast#datasets) to download and prepare SEVIR, MeteoNet, Shanghai Radar, or CIKM Radar.

Set your dataset path in `DATAPATH` in [datasets/get_datasets.py](datasets/get_datasets.py).

## Training

Run the following command from the project root to train MFCRFNet on SEVIR with validation enabled.

```bash
python run.py --valid
```

## Pretrained Weights

Download the pretrained MFCRFNet weights from [GitHub Releases](https://github.com/onlyiyou7-cloud/MFC-RFNet/releases).
