
import sys
import torch
import transformers
import sentencepiece
import pandas
import numpy

print("=" * 45)
print("Python:", sys.version)
print("解释器:", sys.executable)
print("PyTorch:", torch.__version__)
print("Transformers:", transformers.__version__)
print("NumPy:", numpy.__version__)
print("Pandas:", pandas.__version__)

print("CUDA:", torch.cuda.is_available())
print("运行设备:", "CPU")

# 测试张量计算
x = torch.tensor([1, 2, 3])
y = torch.tensor([4, 5, 6])

print("PyTorch计算测试:", x + y)

print("=" * 45)
print("环境检查通过")
