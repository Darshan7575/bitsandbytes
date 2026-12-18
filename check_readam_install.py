import time

import torch
import torch.nn as nn

import bitsandbytes as bnb


class DummyModel(nn.Module):
    def __init__(self):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(10, 1024),
            nn.ReLU(),
            nn.Linear(1024, 1024),
            nn.ReLU(),
            nn.Linear(1024, 2),
        )

    def forward(self, x):
        return self.net(x)


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


if device != torch.device("cuda"):
    print(
        "CUDA is not available. ReAdam currently does not support CPU execution. Please run this script on a machine with a CUDA-enabled GPU."
    )
    exit(1)

model = DummyModel().to(device)

x = torch.randn(16, 10, device=device)
target = torch.randint(0, 2, (16,), device=device)

optimizer = bnb.optim.ReAdamW4bit(model.parameters(), lr=1e-3, betas=(0.9, 0.999), adafactor=True)


def get_optimizer_state_size_mb(optimizer):
    """
    Calculates the total memory used by all tensors stored inside the optimizer state in MB.
    """
    total_bytes = 0

    def count_tensor_bytes(item):
        nonlocal total_bytes
        # import pdb; pdb.set_trace()
        if torch.is_tensor(item):
            total_bytes += item.element_size() * item.nelement()
        elif isinstance(item, dict):
            for v in item.values():
                count_tensor_bytes(v)
        elif isinstance(item, (list, tuple)):
            for v in item:
                count_tensor_bytes(v)

    for state in optimizer.state.values():
        count_tensor_bytes(state)

    return total_bytes / (1024**2)


print(
    f"{'Iter':<6} | {'Loss':<12} | {'Max Grad Norm':<15} | {'Max Update Norm':<15} | {'State size (MB)':<15} | {'Time':<15}"
)
print("-" * 55)

for i in range(50):
    # Save parameters before step to calculate update magnitude
    params_before = {name: param.detach().clone() for name, param in model.named_parameters()}

    # Zero gradients
    optimizer.zero_grad()

    # Forward pass
    output = model(x)
    loss = nn.functional.cross_entropy(output, target)

    # Backward pass
    loss.backward()

    # Calculate max gradient norm across all layers
    max_grad_norm = max(param.grad.norm().item() for param in model.parameters() if param.grad is not None)

    # Optimizer step
    strt = time.time()
    optimizer.step()
    run_time = time.time() - strt

    # Calculate max parameter update norm across all layers
    max_update_norm = max(
        (param.detach() - params_before[name]).norm().item() for name, param in model.named_parameters()
    )

    state_size_mb = get_optimizer_state_size_mb(optimizer)

    print(
        f"{i + 1:<6d} | {loss.item():<12.6f} | {max_grad_norm:<15.6e} | {max_update_norm:<15.6e} | {state_size_mb:<15.4f} | {run_time:<15.4f} "
    )

print("SUCCESS!")
print("ReAdam installation was successful!")
