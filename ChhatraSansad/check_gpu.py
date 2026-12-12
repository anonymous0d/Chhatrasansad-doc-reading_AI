
import torch

print("PyTorch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
print("PyTorch CUDA version:", torch.version.cuda)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

    x = torch.randn(
        2000, 2000,
        device="cuda",
        dtype=torch.float16
    )
    y = x @ x

    print("GPU calculation successful!")
    print("Result device:", y.device)
else:
    print("PyTorch cannot access the GPU.")
