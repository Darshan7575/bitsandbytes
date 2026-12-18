This repository holds the codebase for the paper [ReAdam: Reformulating Adam for Low-bit Quantization](https://arxiv.org/abs/2612.29311).


# How to use ReAdam in your own code

If you want to integrate ReAdam into your own codebase, install our version of bitsandbytes:
```bash
cmake -DCOMPUTE_BACKEND=cuda -S . && make && pip install -e .
```
(refer to https://huggingface.co/docs/bitsandbytes/main/en/installation in case there are any issues.)

To check if ReAdam is installed correctly, you can simply run:
```bash
python -m bitsandbytes && python check_readam_install.py
```

Here is an example of how you can use ReAdam:

```python

import torch
import bitsandbytes as bnb

device = "cuda" if torch.cuda.is_available() else "cpu"
if device != "cuda":
    print("CUDA is not available. ReAdam currently does not support CPU execution. Please run this script on a machine with a CUDA-enabled GPU.")
    exit(1)

model = torch.nn.Linear(1024, 1024).to(device)

# optimizer = torch.optim.AdamW(
optimizer = bnb.optim.ReAdamW4bit(
    model.parameters(),
    lr=1e-3,
    betas=(0.9, 0.999),
    eps=1e-8,
    weight_decay=0.0,
    adafactor=True,  # Adafactor-style factored scale
)

inputs = torch.randn(32, 1024, device=device)
targets = torch.randint(0, 1024, (32,), device=device)

loss = torch.nn.functional.cross_entropy(model(inputs), targets)
loss.backward()
optimizer.step()
optimizer.zero_grad(set_to_none=True)
print("Finished successfully.")

```

NOTE: CPU implementation is currently outdated.
