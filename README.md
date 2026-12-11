# MStarSDiff

Code for *MStarSDiff: Motion-Feature-Driven Conditional Diffusion for Satellite Cloud Sequence Prediction*. The model uses eight Himawari-9 images and their cloud-type maps to forecast four images at 30-minute intervals. It combines a multi-scale motion encoder, a neural stochastic differential equation, and an autoregressive diffusion model.

## Setup

From the repository root, install the dependencies in a Python 3.10 environment with a CUDA-capable GPU. The model uses the motion-conditioned U-Net from [STDiff's CustomDiffusers](https://github.com/XiYe20/CustomDiffusers).

```bash
python -m pip install "pip<24.1"
python -m pip install -r requirements.txt "huggingface-hub<0.26" "git+https://github.com/XiYe20/CustomDiffusers.git"
```

## Training and evaluation

Prepare separate directories for training and evaluation. Pair each MP4 clip with a NumPy array of cloud-type labels using the same filename stem, for example `type1/scene_001.mp4` and `type2/scene_001.npy`.

1. In [the training config](stdiff/configs/mp4_train_config.yaml), set the video and cloud-type paths under `Dataset` and choose an `Env.output_dir`. Run `bash train_script.sh`.
2. In [the test config](stdiff/configs/mp4_test_config.yaml), set the evaluation data paths, point `TestCfg.ckpt_path` to the saved model directory containing `stdiff/` and `scheduler/`, and choose a `TestCfg.test_results_path`. Run `bash test_scipt.sh`.
