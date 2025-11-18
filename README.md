# Efficient Differentiable Ray Tracer of 3D Gaussians: Towards Numerically Stable Optimization

|   |   |   |   |
|:-:|:-:|:-:|:-:|
|   |   |   |   |
| ![](aux/chair.gif)  |  ![](aux/drums.gif)  |  ![](aux/ficus.gif)  |  ![](aux/lego.gif)  |
| ![](aux/materials.gif)  |  ![](aux/mic.gif)  |  ![](aux/ship.gif) |

![alt text](aux/DSCF0776.JPG)

This project was thr core of my master thesis at the Autonomous Vision Group (AVG) under the lead of Prof. Dr.-Ing. Andreas Geiger at the University of Tübingen.

This project introduces an hardware optimized way to perform periodic pruning through **S**parse **R**ebundling to **C**ontiguous **T**ensors (SPARCT) and features a step by step differentiated and optimized backward pass, reducing overall numerical instabilities that could be detected in some other similar projects.

Result on a RTX 3090 have shown that in the NeRF synthetic dataset the framerate of the final trained scene is up to three times that of [3DGRT](https://github.com/nv-tlabs/3dgrut), all while achieving about the same visual quality.

![PSNR Synthetic](aux/psnrs.png)
![FPS Synthetic](aux/fps.png)

The real life datascenes do not yet converge to the same quality, the root cause is yet to be determined.

## Installation
Download this repository with 
```bash
git clone --recursive <url>
```
which downloads `simple-knn` and `otk-pyoptix` as submodules

An interactive installation script is provided, it should only be necessary to run 
```bash
bash ./install.sh
```
and follow the instructions given by the prompt.

The installer script offers two ways to install the virtual environment:
- Anaconda
- Python Virtual Environments (venv)

The main reason for offering local virtual environment installations being that during development, anaconda has broken my system with faulty dynamic libraries more than once. 

If no conda instance is detected on the system, then the venv installer will be automatically selected.  

For the venv installer to work, CMake, Python3.10+ and its according `venv` package must be installed on the system, the venv installer script does not handle these dependencies, contrary to conda.

A compatible CUDA version can be automatically installed locally if wanted (recommended).  
Please note, that at the moment of publishing this repository, an incompatibility exists between GLIBC 2.41 (newest Ubuntu) and CUDA 12.8, so [small changes](https://forums.developer.nvidia.com/t/error-exception-specification-is-incompatible-for-cospi-sinpi-cospif-sinpif-with-glibc-2-41/323591/3) are performed in a header file to fix this issue.  
This automatic fix is **only** perfomed for a locally installed CUDA and for the venv installer only (conda uses a different GLIBC version)

Both installer variants require manually downloading the OptiX 8 SDK, for which an NVIDIA developer account is needed.  
The installer script opens the appropriate link automatically and waits on user input until the file is downloaded. If the file is not found in `~/Downloads`, you can can give the path to the file by dragging and dropping the file into the console.  
The OptiX SDK is then automatically installed into `./submodules`

After building the two python submodule packages, the environment is fully configured and should be ready to run.

It is recommended to create a local folder or a soft link called `datasets` containing the training data with all images and camera informations.

## Training
The easiest way to start training is by executing/copying the `script/run_nerf_synth.sh` bash file.  
Contrary to a lot of Splatting based projects, one has to define the upper limit of potential Gaussians in a scene before starting the rendering.

This is necessary for SPARCT to work properly and to reduce overall memory consumption, allowing creating bigger scenes with the same amount of VRAM available.

The Gaussian cloud class does support dynamic scene size (amount of Gaussians) alterations, they just have to be called manually and are not done implictly for every duplication and pruning call.

It is strongly recommended to use tensorboard for introspection during or after training.

## Inference
To view the trained models, the easiest way to inspect them (apart from debug values/views during training) is to execute `gui.py`, specifiying the path to the model:
```bash
python guy.py -m <path to model output folder>
```
which loads the most recent stored file.