# 🚀 Build PyTorch & TorchVision From Source on Jetson Orin Nano (CUDA 12.6) — YOLO Inference Optimized

![Platform](https://img.shields.io/badge/Platform-Jetson%20Orin%20Nano-76B900?logo=nvidia)
![CUDA](https://img.shields.io/badge/CUDA-12.6-green?logo=nvidia)
![PyTorch](https://img.shields.io/badge/PyTorch-2.3.0-red?logo=pytorch)
![TorchVision](https://img.shields.io/badge/TorchVision-0.18.0-orange?logo=pytorch)
![YOLO](https://img.shields.io/badge/YOLO-v8–v11-blue?logo=github)
![Status](https://img.shields.io/badge/Build-Production%20Ready-success)

A **complete, error-free, beginner-friendly guide** for installing:
- **PyTorch 2.3.0 (source build, CUDA enabled)**
- **TorchVision 0.18.x (source build)**
- **Ultralytics YOLO (GPU-ready, no CPU Torch overwrite)**
- **OpenCV CUDA Integration**
  
This guide exists because **most online tutorials break Jetson Orin Nano builds**, install **CPU-only PyTorch**, or cause **dependency conflicts** — costing HOURS of debugging.  

This README gives you a **clean, correct, battle-tested setup**.  
Perfect for **real-time computer vision on edge devices**.  

---

# 📌 Table of Contents
1. [🔥 Overview](#-overview)
2. [🧰 Step 1: Install System Dependencies](#-step-1-install-system-dependencies)
3. [🐍 Step 2: Clone PyTorch 2.3.0 Source](#-step-2-clone-pytorch-230-source)
4. [⚙️ Step 3: Set Essential Environment Variables](#️-step-3-set-essential-environment-variables)
5. [📦 Step 4: Install Python Build Dependencies](#-step-4-install-python-build-dependencies)
6. [🏗️ Step 5: Configure PyTorch CMake Build](#️-step-5-configure-pytorch-cmake-build)
7. [⚡ Step 6: Compile PyTorch](#-step-6-compile-pytorch)
8. [💾 Step 7: Increase SWAP (Required for Wheel Build)](#-step-7-increase-swap-required-for-wheel-build)
9. [🎡 Step 8: Build PyTorch Wheel](#-step-8-build-pytorch-wheel)
10. [🔍 Step 9: Verify CUDA PyTorch Installation](#-step-9-verify-cuda-pytorch-installation)
11. [📉 Step 10: Install Correct NumPy Version](#-step-10-install-correct-numpy-version)
12. [🤖 Step 11: Install Ultralytics Without Breaking CUDA Torch](#-step-11-install-ultralytics-without-breaking-cuda-torch)
13. [🖼️ Step 12: Build TorchVision From Source](#️-step-12-build-torchvision-from-source)
14. [🧪 Step 13: Verify Full YOLO + CUDA Stack](#-step-13-verify-full-yolo--cuda-stack)
15. [🏁 Final Result](#-final-result)
16. [❤️ Credits](#-credits)

---

# 🔥 Overview
This guide builds **PyTorch 2.3.0 + TorchVision 0.18.x from source** on **Jetson Orin Nano** with:

- CUDA 12.6  
- cuDNN 9.3   
- Correct GPU arch: **sm_87**  
- Proper Ultralytics installation without overwriting your CUDA PyTorch  

This setup gives you **maximum FPS** and **real-time YOLO performance** on Jetson.

---

# 🧰 Step 1: Install System Dependencies
<details>
<summary><strong>📦 Click to expand</strong></summary>

```bash
sudo apt update
sudo apt install -y \
    python3-dev python3-pip \
    libopenblas-dev libopenmpi-dev libomp-dev \
    ninja-build cmake git gfortran \
    libjpeg-dev zlib1g-dev

pip install --upgrade pip
```
</details>
---
---
# 🐍 Step 2: Clone PyTorch 2.3.0 Source
<details>
<summary><strong>📥 Click to expand</strong></summary>

```bash
cd ~
git clone --branch v2.3.0 https://github.com/pytorch/pytorch.git
cd pytorch
git submodule update --init --recursive
```
</details>
---
---
# ⚙️ Step 3: Set Essential Environment Variables
<details> 
<summary><strong>⚡ REQUIRED — prevents CUDA & Kineto errors</strong></summary>

```bash
export CUDA_HOME=/usr/local/cuda
export CUDACXX=/usr/local/cuda/bin/nvcc
export CUDAHOSTCXX=/usr/bin/aarch64-linux-gnu-g++
export TORCH_CUDA_ARCH_LIST="8.7"

export USE_CUDA=1
export USE_CUDNN=1
export USE_MKLDNN=0
export USE_QNNPACK=0
export USE_PYTORCH_QNNPACK=0
export USE_XNNPACK=0
export BUILD_TEST=0
export USE_KINETO=0
export USE_DISTRIBUTED=0
export MAX_JOBS=6
```

</details>
---
---
# 📦 Step 4: Install Python Build Dependencies
<details>
<summary><strong>🧩 Click to expand</strong></summary>

```bash
pip install setuptools wheel scikit-build ninja cmake typing_extensions sympy
pip install --upgrade numpy
```
</details>
---
---

# 🏗️ Step 5: Configure PyTorch CMake Build
<details>
<summary><strong>🛠️ Click to expand</strong></summary>

```bash
cd ~/pytorch
rm -rf build
mkdir build
cd build

cmake .. \
  -GNinja \
  -DBUILD_PYTHON=ON \
  -DBUILD_TEST=OFF \
  -DUSE_CUDA=ON \
  -DUSE_CUDNN=ON \
  -DUSE_KINETO=OFF \
  -DUSE_QNNPACK=OFF \
  -DUSE_PYTORCH_QNNPACK=OFF \
  -DUSE_XNNPACK=OFF \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX=../torch \
  -DTORCH_CUDA_ARCH_LIST="8.7"
```

✅ Make sure you see:

- CUDA found

- cuDNN 9.3 found

- NCCL found

- Python 3.10 detected

- CUDA arch sm_87 enabled

- NumPy 2.2.6

- OpenBLAS detected

- ⚠️ Missing items like MAGMA, MKL, cuSPARSELt are normal on Jetson.

</details>
---
---
# ⚡ Step 6: Compile PyTorch

<details>

<summary><strong>⏳ 6–9 hours! Click to expand</strong></summary>

```bash
ninja -j4

## or

ninja
```
</details>
---
---
# 💾 Step 7: Increase SWAP (Required for Wheel Build)

<details> <summary><strong>📌 MUST DO or Jetson will freeze</strong></summary>

```bash
sudo fallocate -l 16G /swapfile
sudo chmod 600 /swapfile
sudo mkswap /swapfile
sudo swapon /swapfile
```
This gives you ~26GB effective memory → Needed for wheel build.
</details>
---
---
# 🎡 Step 8: Build PyTorch Wheel

<details> 

<summary><strong>⏳ Takes 15–18 hours — click to expand</strong></summary>

```bash 
cd ~/pytorch
export MAX_JOBS=1
python3 setup.py bdist_wheel
```
</details>
---
---
# 🔍 Step 9: Verify CUDA PyTorch Installation

<details>
<summary><strong>🧪 Click to expand</strong></summary>

```bash
import torch
print("Torch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
print("CUDA version:", torch.version.cuda)
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    print("Device count:", torch.cuda.device_count())
```
#### ✅ Expected Output

```bash
Torch version: 2.3.0a0+git97ff6cf
CUDA available: True
CUDA version: 12.6
GPU: Orin
Device count: 1
``` 
</details>
---
---
# 📉 Step 10: Install Correct NumPy Version

<details>

<summary><strong>⚠️ Required for Ultralytics compatibility</strong></summary>

```bash
pip uninstall -y numpy
pip install numpy==1.26.4

```
</details>
---
---

# 🤖 Step 11: Install Ultralytics Without Breaking CUDA Torch
<details>
<summary><strong>🚨 DO NOT run “pip install ultralytics” — it installs CPU Torch!</strong></summary>

```bash
pip install ultralytics --no-deps
pip install psutil polars ultralytics-thop
```
</details>
---
---

# 🖼️ Step 12: Build TorchVision From Source
<details> 
<summary><strong>🛠️ Click to expand (must match PyTorch 2.3.0)</strong></summary>

```bash
# Install System Dependencies
sudo apt-get install -y \
  libjpeg-dev zlib1g-dev libpython3-dev \
  libopenblas-dev libavcodec-dev libavformat-dev libswscale-dev

# Install Correct setuptools
pip uninstall -y setuptools
pip install setuptools==68.2.2
pip install -U pip wheel

#Build
export CUDA_HOME=/usr/local/cuda
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH

cd ~/torchvision
pip install . --no-build-isolation
```
</details>
---
---

# 🧪 Step 13: Verify Full YOLO + CUDA Stack

<details> 
<summary><strong>🧠 Click to expand</strong></summary>

```bash
from ultralytics import YOLO
import torch, cv2

print("Torch:", torch.__version__)
print("Torchvision:", __import__('torchvision').__version__)
print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

print("OpenCV:", cv2.__version__)
print("OpenCV CUDA devices:", cv2.cuda.getCudaEnabledDeviceCount())

model = YOLO("yolov8n.pt")
results = model.predict(source="yolov8n.pt", device=0, imgsz=640, conf=0.25)

print("✅ YOLO GPU inference SUCCESS")
```
</details>

<details> 
<summary><strong>Expected Output</strong></summary>


```bash
Torch: 2.3.0a0+git97ff6cf
Torchvision: 0.18.0
CUDA available: True
GPU: Orin
OpenCV: 4.10.0
OpenCV CUDA devices: 1
#✅ YOLO GPU inference SUCCESS
```
</details>
---
---

# 🏁 Final Result

🎉 Your Jetson Orin Nano is now in a PRODUCTION-READY CUDA state:

✔️ CUDA-optimized PyTorch 2.3.0

✔️ CUDA TorchVision 0.18.x

✔️ Ultralytics YOLO running fully on GPU

✔️ OpenCV CUDA acceleration

✔️ Maximum FPS and fastest inference on Jetson

You now have the cleanest, most stable, 100% GPU-optimized setup for real-time computer vision on Jetson.

---

# ❤️ Credits
This guide was written after countless failed installs, broken CPU Torch overwrites, Jetson freezes, and hours of debugging — so you don’t have to suffer the same way.
If this helps you, ⭐ star the repository and share it with other Jetson developers!