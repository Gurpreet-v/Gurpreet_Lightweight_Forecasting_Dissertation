Lightweight Neural Networks for Medium-Range Particulate Matter Forecasting over the Indian Subcontinent

Gurpreet Virk

Supporting Authors:
Kaushik Gopalan,
Ansh Kushwaha


# PM Concentration Forecasting over India using U-Net

A 2D U-Net pipeline for short-to-medium range forecasting of surface particulate matter
(PM1, PM2.5, PM10) at lead times of 6 to 48 hours, trained on CAMS reanalysis fields
over the Indian subcontinent. The codebase covers data loading, model training,
evaluation against persistence baselines, and an ablation suite.



## Repository Layout

```
dissertation_code_gurpreet/
├── configs/
│   └── config.py             
├── models/
│   ├── unet.py              
│   ├── convlstm.py          
│   ├── dataset.py           
│   ├── losses.py            
│   └── loss_config.py       
├── scripts/
│   ├── train.py             
│   ├── test.py              
│   └── compute_baselines.py 
├── metrics.py               
├── run.sh                   
├── requirements.txt
└── README.md
```

Data is assumed to be in the grandparent directory ```../../data```.
Data can be requested from Professor Gopalan from the server on the path ```/mnt/hdd1/w4c25_pollution/data```



## Setup Instructions

### Environment

The project requires Python 3.10+ and a CUDA-capable GPU with at least 6 GB of
free memory per training job. 

Using `pip` and `venv`:

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Or using `conda`:

```bash
conda create -n pm48 python=3.10 -y
conda activate pm48
pip install -r requirements.txt
```




## Data Access

The model uses CAMS (Copernicus Atmosphere Monitoring Service) global reanalysis
fields cropped to a 256×256 grid centred on the Indian subcontinent.

The data is available from the CAMS Data Store (<https://ads.atmosphere.copernicus.eu/>).


The default data directory is `../../data` relative to the project root (can override it using `--data-dir`). 
Files use the naming convention: ```      <YYYY-MM-DD_HH>_0.npz       ``` with 6-hourly timesteps




## Execution Guide

Commands are expected to be run from the project root
(`dissertation_code_gurpreet/`).

### Quick test run 

Training a single PM2.5 model at a 24 hour lead time 


```bash
python -m scripts.train --key pm2p5 --leadtime 24 --epochs 50 --data-dir /path/to/data
python -m scripts.test  --key pm2p5 --leadtime 24            --data-dir /path/to/data
```

### Persistence baselines

```bash
python -m scripts.compute_baselines --key pm2p5 --data-dir /path/to/data
```


### Using run.sh

`run.sh` combines the three steps above and schedules across GPUs. From the
project root:

```bash
bash run.sh --data-dir /path/to/data
```

This will compute baselines, train, and test every key x leadtime pair (3 keys x 6 leadtimes)


Useable flags:

| Flag                          | Purpose                                                        |
|-------------------------------|----------------------------------------------------------------|
| `--keys pm2p5`                | Restrict to specific PM species (comma-separated)              |
| `--leadtimes 24,48`           | Restrict to specific lead times (comma-separated)              |
| `--epochs N`                  | Override training epochs (default 300)                   |
| `--parallel`                  | Run multiple jobs across GPU memory slots         |
| `--train-only` / `--test-only`| Skip phases                                                    |
| `--skip-baselines`            | Reuse previously computed baseline JSONs                       |
| `--use-ms-ssim`               | Replace SSIM with MS-SSIM in the loss                          |
| `--use-spectral`              | Add Fourier-domain L1 loss term                                |
| `--use-gradient`              | Add Sobel-gradient MSE loss term                               |
| `--use-charbonnier`           | Replace Huber with Charbonnier pixel loss                      |


