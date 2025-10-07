# Using the Packaged Model in C++

## Overview

The trained model (`best.pt`) can be integrated into C++ applications using **PyTorch's LibTorch** C++ API, which provides native C++ bindings for PyTorch models.

---

## Steps for C++ Integration

### **Step 1: Convert Model to TorchScript**

First, convert the PyTorch checkpoint to TorchScript format (C++ compatible):

```python
# conversion_script.py
import torch
from tinivit_age_coral import TinyViTCoral

# Load checkpoint
ckpt = torch.load('models/best.pt')
model = TinyViTCoral(
    img_size=ckpt['img_size'],
    min_age=ckpt['min_age'],
    max_age=ckpt['max_age'],
    backbone_name=ckpt['backbone']
)
model.load_state_dict(ckpt['model'])
model.eval()

# Convert to TorchScript
example_input = torch.randn(1, 3, 224, 224)
traced_model = torch.jit.trace(model, example_input)

# Save for C++
traced_model.save('models/model_traced.pt')
print("✓ Model saved as model_traced.pt (C++ compatible)")
```

### **Step 2: Setup C++ Environment**

Download and link LibTorch library:

```bash
# Download LibTorch from pytorch.org
wget https://download.pytorch.org/libtorch/cpu/libtorch-shared-with-deps-latest.zip
unzip libtorch-shared-with-deps-latest.zip
```

### **Step 3: C++ Implementation**

**Key Components:**

**a) Load the Model**


**b) Preprocess Input Image**


**c) Run Inference**


**d) Postprocess CORAL Logits**


### **Step 4: Build with CMake**

```cmake
cmake_minimum_required(VERSION 3.15)
project(age_predictor)

# Find LibTorch
find_package(Torch REQUIRED)
find_package(OpenCV REQUIRED)

add_executable(age_predictor main.cpp)
target_link_libraries(age_predictor 
    ${TORCH_LIBRARIES}
    ${OpenCV_LIBS}
)
```

### **Step 5: Compile and Run**

```bash
# Build
mkdir build && cd build
cmake -DCMAKE_PREFIX_PATH=/path/to/libtorch ..
make

# Run
./age_predictor path/to/image.jpg



## Summary

**For C++ Deployment:**

1. ✅ **Convert** `.pt` → `model_traced.pt` (TorchScript)
2. ✅ **Setup** LibTorch C++ library
3. ✅ **Implement** preprocessing (resize, normalize, CHW format)
4. ✅ **Load** model and run inference
5. ✅ **Postprocess** CORAL logits to age prediction

