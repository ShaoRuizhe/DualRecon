# DualRecon
Implementation of paper DualRecon: Building 3D Reconstruction from Dual-View Remote Sensing Images
## Abstract:
Large-scale and rapid 3D reconstruction of urban areas holds significant practical value. Recently, methods that reconstruct buildings from off-nadir imagery have gained at-tention for their potential to meet the demand for large-scale, time-sensitive recon-struction applications. These methods typically estimate the building height and foot-print position by extracting building roof and the roof-to-footprint offset within a single off-nadir image. However, the reconstruction accuracy of these methods is primarily constrained by two issues: first, errors in the single-view building detection, and second, the inaccurate extraction of offsets, which is often a consequence of these detection er-rors as well as interference from shadow occlusion. To address these challenges, we propose DualRecon, a method for 3D building reconstruction from heterogeneous du-al-view remote sensing imagery. In contrast to single-image detection methods, DualRecon achieves more accurate 3D information extraction for reconstruction by fusing and correlating building information across different views. This success can be attributed to three key advantages of DualRecon. First, DualRecon fuses the two input views and extracts building objects based on the fused image features, thereby im-proving the accuracy of building detection and localization. Second, compared to the roof-to-footprint offset, the disparity offset of the same rooftop between different views is less affected by interference from shadows and occlusions. Our method leverages this disparity offset to determine building height, which enhances the accuracy of height estimation. Third, we designed DualRecon with a three-branch architecture to be op-timally tailored for the dual-view 3D information extraction task. Third, we designed DualRecon with a three-branch architecture to be optimally tailored for the dual-view 3D information extraction task. Moreover, this paper introduces BuildingDual—the first large-scale dual-view 3D building reconstruction dataset. It comprises 3,789 image pairs containing 288,787 building instances, where each instance is annotated with its re-spective roofs in both views, roof-to-footprint offset, footprint, and the disparity offset of the roof. Experiments on this dataset demonstrate that DualRecon achieves more accurate reconstruction results than existing methods when performing 3D building reconstruction from dual-view remote sensing imagery.
## Requirements：
python 3.6  
pytorch 0.4.1  
torchvision 0.2.1  

## Dataset
download HTCD dataset from 
https://pan.baidu.com/s/1ggtOPwfm_hxGbgk0OnO2xA?pwd=cir7 password: cir7

## Quick start
### download the pre-trained checkpoints
https://pan.baidu.com/s/1u24uDFO8G5Y6HgBB5hhykg?pwd=6van password:6van
### launch 3D reconstruction demo
python infer.py path-to-ckpts --output output_path

## Train
python train.py
