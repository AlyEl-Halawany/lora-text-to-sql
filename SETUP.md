# Setup

Two minutes, one command.

## 1. Python

Use Python 3.10 or newer. Check what you have:

```bash
python3 --version
```

## 2. Install the dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

On a machine with an NVIDIA card, the default `pip install torch` from PyPI
includes CUDA. If you want the smaller CPU only build instead:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

## 3. Check that PyTorch can see the GPU

```bash
python3 -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
```

You want `True` and your card's name. If you get `False`, see the next section
before running anything else.

## 4. Run it

```bash
python3 run.py
```

The first run downloads the base model (about 1 GB) and the dataset, then
trains, then evaluates the base model and the fine-tuned model on the same held
out examples. Everything it produces goes into `results/`.

It prints the plan first (device, VRAM, sizes), then a progress line every 10
steps with loss, learning rate, throughput and an ETA, then the final table.

If the run is interrupted, for any reason, run the same command again. It picks
up from the last checkpoint instead of starting over.

## If CUDA is not detected

`torch.cuda.is_available()` returning `False` has three common causes.

**Wrong PyTorch build.** A CPU only wheel cannot use the GPU. Reinstall the
default build:

```bash
pip uninstall -y torch
pip install torch
python3 -c "import torch; print(torch.version.cuda, torch.cuda.is_available())"
```

**Driver missing or too old.** Run `nvidia-smi`. If the command does not exist,
install the NVIDIA driver for your card. If it prints a CUDA version lower than
what PyTorch was built against, update the driver. On the RTX 3050 anything from
driver 470 up works with current PyTorch.

**No GPU in the session.** In WSL, containers or remote shells the GPU can be
hidden. `nvidia-smi` inside the same shell that runs Python has to work.

You do not have to fix it to use this repo. The CPU path is a supported
fallback:

```bash
python3 run.py --device cpu
```

It uses a much smaller training set because one CPU core is slow. To check that
the pipeline works at all, use the tiny run:

```bash
python3 run.py --quick
```

## Choosing sizes yourself

The defaults are picked from detected VRAM. You can override them:

```bash
python3 run.py --train-size 6000 --test-size 400
```

`--device cuda` forces the GPU and stops with a clear message if CUDA is not
available, instead of silently falling back to the CPU.
