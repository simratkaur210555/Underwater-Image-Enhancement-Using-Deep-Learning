
# Adaptive Parameter Selection for Enhancement in Underwater Images

<p align="center">
  <strong>A Hybrid Underwater Image Enhancement Framework Using Adaptive Image Processing and Deep Learning</strong>
</p>

<p align="center">
  Improving underwater image visibility, colour balance, contrast and detail preservation through adaptive enhancement techniques and a LAB-based residual U-Net CNN.
</p>

---

## Table of Contents

- [Overview](#overview)
- [Problem Statement](#problem-statement)
- [Project Objectives](#project-objectives)
- [Proposed Methodology](#proposed-methodology)
- [System Architecture](#system-architecture)
- [Adaptive Enhancement Pipeline](#adaptive-enhancement-pipeline)
- [CNN Architecture](#cnn-architecture)
- [Pseudo-Target Generation](#pseudo-target-generation)
- [CNN Training Workflow](#cnn-training-workflow)
- [Dataset](#dataset)
- [Evaluation Metrics](#evaluation-metrics)
- [Experimental Results](#experimental-results)
- [Visual Results](#visual-results)
- [Technology Stack](#technology-stack)
- [Repository Structure](#repository-structure)
- [Installation and Setup](#installation-and-setup)
- [Running the Notebook](#running-the-notebook)
- [Interactive Demonstration](#interactive-demonstration)
- [Limitations](#limitations)
- [Future Scope](#future-scope)
- [Contributors](#contributors)
- [Acknowledgements](#acknowledgements)

---

## Overview

Underwater images often suffer from colour distortion, poor visibility, low brightness, reduced contrast, haze and loss of fine details. These degradations occur primarily because of light absorption and scattering as light travels through water.

Different wavelengths of light are absorbed at different rates. Red wavelengths are absorbed more rapidly than blue and green wavelengths, which often results in underwater images having an unnatural blue or green colour cast.

This project, **Adaptive Parameter Selection for Enhancement in Underwater Images**, presents a hybrid image enhancement framework that combines traditional image-processing techniques with deep learning-based refinement.

The proposed framework consists of three major enhancement stages:

1. **UWBal (Underwater White Balance):** Adaptive colour compensation and brightness-aware contrast enhancement.
2. **Percentile-Based White Balancing:** Channel-wise intensity adjustment using percentile-based stretching.
3. **LAB-Based Residual U-Net CNN:** Deep learning-based refinement of the enhanced image in the CIELAB colour space.

Instead of applying a single fixed enhancement configuration to every image, the framework analyses image characteristics such as colour-channel statistics and average brightness to guide selected enhancement operations.

The final output is an enhanced underwater image with improved colour balance, visibility, brightness, contrast and detail preservation.

The framework is developed and evaluated using the **U45 underwater image dataset**. Since clean reference images are unavailable, pseudo-targets are generated using controlled image-processing operations for CNN training.

## Problem Statement

Underwater image quality is affected by several physical and environmental factors:

1. **Wavelength-dependent absorption:** Different colours are absorbed at different rates, resulting in blue or green colour dominance.
2. **Light scattering:** Suspended particles scatter light and create haze, reducing image clarity.
3. **Low brightness:** Light intensity decreases as it travels through water, making objects difficult to observe.
4. **Reduced contrast:** Scattering and uneven illumination reduce the separation between objects and their backgrounds.
5. **Loss of details:** Fine textures, edges and object boundaries become less visible.

Conventional enhancement techniques can improve some of these problems, but their performance depends heavily on parameter selection.

A fixed parameter configuration may work well for one underwater image but produce excessive or insufficient enhancement on another.

This project addresses the problem through an adaptive, multi-stage enhancement framework that combines colour compensation, percentile-based white balancing and CNN-based image refinement.

## Project Objectives

The major objectives of this project are:

### 1. Adaptive Colour Correction and Compensation

- Analyse the mean RGB channel values of an input image.
- Identify dominant green or blue colour characteristics.
- Apply condition-based red-channel compensation.
- Reduce excessive green intensity where required.
- Improve local contrast using Contrast Limited Adaptive Histogram Equalization (CLAHE).

### 2. Adaptive Enhancement and CNN-Based Refinement

- Apply percentile-based white balancing using channel-specific weights.
- Work in the CIELAB colour space to separate lightness from chromatic information.
- Generate pseudo-target images because clean reference images are unavailable.
- Develop a compact residual U-Net CNN to refine the enhanced image.
- Use a composite loss function incorporating reconstruction, structural similarity, smoothness, image-quality and sharpness-related terms.

### 3. Performance Evaluation

- Compare original, classical-enhanced and CNN-enhanced images.
- Evaluate image quality using UCIQE, UIQM, PSNR and SSIM.
- Perform category-wise evaluation for green-water, blue-water and hazy-water images.
- Examine visual improvements as well as cases where enhancement may not improve every metric.

---

## Proposed Methodology

The proposed framework contains three principal enhancement stages.

### Stage 1: UWBal — Adaptive Colour Compensation and Contrast Enhancement

UWBal is the initial processing stage. It analyses the mean values of the red, green and blue channels to estimate the dominant colour condition of the input image.

The channel compensation rules used in the implementation are:

| Image condition | Red-channel adjustment | Green-channel adjustment |
|---|---:|---:|
| Green-dominant | Increase by 25% | Reduce by 8% |
| Blue-dominant | Increase by 30% | No additional reduction |
| Balanced or other | Increase by 10% | No additional reduction |

After colour compensation, the image is converted to CIELAB colour space.

CLAHE is applied to the L (lightness) channel only, helping improve local contrast while keeping the chromatic channels separate.

The CLAHE clip limit is selected according to mean lightness:

| Mean lightness | CLAHE clip limit |
|---|---:|
| Below 100 | 1.8 |
| 100 or above | 1.2 |

A tile grid of 16 × 16 is used.

The enhanced lightness channel is blended as follows:

\[
L_{\text{new}} = 0.55L + 0.45CLAHE(L)
\]

The enhanced lightness channel is combined with the original LAB colour channels and converted back to RGB.

### Stage 2: Percentile-Based White Balancing

The second stage further reduces colour imbalance.

Instead of relying on the absolute minimum and maximum pixel values, the method uses the 3rd and 97th percentiles of each colour channel.

This reduces the influence of extreme pixel values while stretching the useful intensity range.

The channel-specific weights are:

| Colour channel | Weight |
|---|---:|
| Red | 1.0 |
| Green | 0.6 |
| Blue | 0.4 |

A global correction strength of 0.5 is applied.

If the difference between the selected percentiles is less than one intensity level, the channel is left unchanged to avoid unstable adjustment.

The correction is represented as:

\[
C_{\text{new}} = C + 0.5w(C_{\text{stretched}}-C)
\]

where:

- \(C\) represents the original channel.
- \(C_{\text{stretched}}\) represents the percentile-stretched channel.
- \(w\) represents the channel-specific weight.

### Stage 3: LAB-Based Residual U-Net CNN

The final enhancement stage uses a compact U-Net-style CNN that operates on normalised CIELAB images.

CIELAB consists of three channels:

- **L:** Lightness
- **a:** Green-to-red colour range
- **b:** Blue-to-yellow colour range

Separating lightness from colour information helps the model refine brightness and contrast while controlling changes to chromatic information.

The network predicts a residual correction rather than generating a completely new image.

The predicted residual is scaled and added to the input LAB image, allowing controlled refinement.

---

## System Architecture

The overall system follows a primarily **feedforward image-processing path**.

The evaluation metrics are calculated after enhancement. They do not automatically control or update the enhancement parameters during inference.

```mermaid
flowchart LR
    A[Underwater RGB Image] --> B[UWBal]
    B --> C[Percentile White Balancing]
    C --> D[LAB-Based Residual U-Net CNN]
    D --> E[Enhanced Underwater Image]
    E --> F[Offline Evaluation]
    F --> G[UCIQE]
    F --> H[UIQM]
    F --> I[PSNR]
    F --> J[SSIM]
```

## Adaptive Enhancement Pipeline

The following figure illustrates the proposed adaptive parameter selection and underwater image enhancement framework.

![Adaptive Parameter Selection for Enhancement in Underwater Images](Adaptive%20Underwater%20Image%20Enhancement%20Pipeline.png)

The pipeline consists of:

- **Input:** Original underwater image.
- **Controller / Enhancement Pipeline:** UWBal, percentile-based white balancing and LAB-based U-Net CNN.
- **Enhanced Image Formation:** Visibility, brightness, contrast and colour-balance improvement with detail preservation.
- **Output:** Final enhanced underwater image.
- **Offline Evaluation:** UCIQE, UIQM, PSNR and SSIM.

**Important:** The implementation is primarily feedforward. Metric evaluation is performed after enhancement and does not automatically feed back during inference. Manual analysis and future parameter tuning are separate from automatic closed-loop control.

## CNN Architecture

The proposed CNN follows an encoder–bottleneck–decoder structure inspired by U-Net architecture.

### Encoder

The encoder extracts spatial and feature information from the input image through convolutional blocks.

It consists of three convolutional stages with:

- 32 filters
- 64 filters
- 128 filters

Each stage uses two 3 × 3 convolutions with batch normalisation and ReLU activation.

Downsampling is performed using 2 × 2 max pooling.

### Bottleneck

The bottleneck contains 256 filters and captures deeper image representations.

### Decoder

The decoder reconstructs the enhanced image using bilinear upsampling and skip connections.

Skip connections help preserve spatial information and fine details from the encoder.

### Output Layer

The output layer uses a 1 × 1 convolution with tanh activation to predict the residual correction.

The predicted residual is multiplied by 0.16 and added to the input LAB image.

The model contains approximately 1.95 million parameters.

---

## Pseudo-Target Generation

The U45 dataset does not contain clean reference images corresponding to the degraded underwater images.

Therefore, ordinary supervised training with genuine input and ground-truth pairs is not possible.

To address this limitation, controlled LAB-based pseudo-targets are generated using image-processing operations.

The pseudo-target generation stage applies CLAHE to the lightness channel and moves the chromatic channels towards a neutral value to reduce remaining colour casts.

The CLAHE clip limit depends on mean lightness:

| Mean lightness | CLAHE clip limit |
|---|---:|
| Below 90 | 2.2 |
| 90 to 150 | 1.8 |
| Above 150 | 1.4 |

The original and enhanced lightness channels are blended using 60% original lightness and 40% enhanced lightness.

The a and b channels are moved 12% towards the neutral value of 128.

**Note:** These pseudo-targets are generated enhancement targets, not true clean underwater ground-truth images.

## UCIQE-Guided Composite Loss

The CNN uses a composite loss function containing five components:

1. **L1 Reconstruction Loss:** Encourages the prediction to match the generated pseudo-target.
2. **SSIM Loss:** Helps preserve structural information in the lightness channel.
3. **Total Variation Loss:** Encourages smooth output and discourages unwanted variations.
4. **UCIQE Surrogate:** Rewards colourfulness, saturation and contrast-related characteristics.
5. **Sharpness Surrogate:** Encourages preservation of edges and fine details.

The loss function used in the project is:

\[
\begin{aligned}
Loss ={}& 0.50L_1 + 0.25(1-SSIM_L) + 0.003TV\\
       &-0.15UCIQE_s -0.08Sharp_s
\end{aligned}
\]

The UCIQE-related and sharpness-related terms are subtracted because they act as reward terms in the composite objective.

---

## CNN Training Workflow

The U45 dataset is divided into training and held-out testing data.

Pseudo-targets are generated for the training images, and the CNN learns to refine the processed inputs.

```mermaid
flowchart TD
    A[U45 Dataset: 45 Images] --> B[Category-wise Split]
    B --> C[Training Set: 20 Images]
    B --> D[Held-out Test Set: 25 Images]
    C --> E[UWBal Preprocessing]
    E --> F[LAB Conversion and Normalisation]
    F --> G[Pseudo-Target Generation]
    F --> H[Training Input]
    G --> I[Input-Target Training Pairs]
    H --> I
    I --> J[Horizontal Flip Augmentation]
    J --> K[Residual U-Net Training]
    K --> L[Validation and Model Checkpointing]
    L --> M[Best Model]
    D --> N[Inference on Test Images]
    M --> N
    N --> O[Original vs Classical vs CNN Comparison]
    O --> P[UCIQE, UIQM, PSNR and SSIM]
```

### Training Configuration

| Parameter | Setting |
|---|---|
| Dataset | U45 |
| Total images | 45 |
| Training images | 20 |
| Held-out test images | 25 |
| Input image size | 256 × 256 |
| Data augmentation | Horizontal flipping |
| Augmented training pairs | 40 |
| Validation split | 15% (6 pairs) |
| Optimiser | Adam |
| Initial learning rate | 0.001 |
| Batch size | 4 |
| Maximum epochs | 120 |
| Random seed | 42 |
| Loss function | Composite UCIQE-guided loss |

The training process uses learning-rate reduction, early stopping and model checkpointing.

In the reported experiment, the validation loss reached its lowest value at approximately epoch 58. Early stopping stopped training at epoch 78 and restored the best weights.

---

## Dataset

This project uses the **U45 underwater image dataset**, containing 45 real underwater images divided into three visual categories.

| Category | Number of images | Image numbers |
|---|---:|---|
| Green water | 15 | 1–15 |
| Blue water | 15 | 16–30 |
| Hazy water | 15 | 31–45 |
| **Total** | **45** | **1–45** |

### Dataset Split

The dataset is divided into:

- **20 training images**
- **25 held-out testing images**

A fixed random seed of 42 is used for the category-wise split.

The held-out test set contains:

- 9 green-water images
- 8 blue-water images
- 8 hazy-water images

The dataset does not contain clean reference images corresponding to the degraded underwater images. Pseudo-targets are therefore used for CNN training.

**Dataset availability:** The dataset is not included in this repository. Obtain the U45 dataset from its authorised source and configure the dataset path in the notebook before running the processing and training cells. Follow the dataset provider's terms of use.

---

## Evaluation Metrics

The project uses four objective image-quality metrics.

| Metric | Full Form | Purpose |
|---|---|---|
| **UCIQE** | Underwater Colour Image Quality Evaluation | Evaluates underwater colour, saturation and contrast characteristics |
| **UIQM** | Underwater Image Quality Measure | Measures overall underwater image quality using colourfulness, sharpness and contrast |
| **PSNR** | Peak Signal-to-Noise Ratio | Measures pixel-level similarity |
| **SSIM** | Structural Similarity Index | Measures structural similarity |

### UCIQE

UCIQE is a no-reference underwater image-quality metric. It evaluates colour-related and contrast characteristics of underwater images.

### UIQM

UIQM is another no-reference underwater image-quality metric. It evaluates overall image quality through colourfulness, sharpness and contrast.

### PSNR

PSNR measures pixel-level similarity between two images.

In this project, PSNR is calculated against the original input image because clean reference images are unavailable.

### SSIM

SSIM measures structural similarity between two images.

In this project, SSIM is also calculated against the original input image.

**Evaluation note:** PSNR and SSIM should be interpreted as measures of similarity and structural fidelity relative to the original input, not as comparisons against a perfect enhanced ground-truth image.

---

## Experimental Results

The framework was evaluated on the 25 held-out test images.

Three versions were compared:

1. Original underwater image.
2. Classical enhancement using UWBal and percentile-based white balancing.
3. CNN-based enhancement using the LAB residual U-Net.

### Overall Performance Comparison

| Evaluation Metric | Original Images | Classical Enhancement | CNN-Based Enhancement |
|---|---:|---:|---:|
| UCIQE | 0.548 | 0.650 | **0.690** |
| UIQM | 0.764 | 0.940 | **0.961** |
| PSNR (dB) | — | 18.76 | **19.85** |
| SSIM | — | **0.786** | 0.727 |

### Key Observations

- The CNN-based method achieved the highest overall UCIQE score of 0.690.
- The CNN-based method achieved the highest overall UIQM score of 0.961.
- Compared with the original images, the CNN-based method improved the reported UCIQE and UIQM scores by approximately 25.8%.
- The CNN-based method achieved a PSNR of 19.85 dB, compared with 18.76 dB for classical enhancement.
- Classical enhancement achieved a higher SSIM value (0.786) than CNN-based enhancement (0.727).
- The results indicate that CNN refinement improved certain underwater image-quality characteristics, although it also changed some structural information and appearance.
- Performance varied between individual images and categories. Improvement in one metric does not guarantee improvement in every visual characteristic.

These results are from the reported project experiment and should be interpreted in the context of the dataset size and evaluation limitations described above.

---

## Visual Results

This section presents representative outputs from the proposed enhancement framework, the model's training behaviour and the average evaluation scores.

All visual results are stored in the `results/` directory.

### 1. Image Comparison Results

The following comparison images demonstrate the enhancement process across three different underwater conditions.

They represent:

- Green-water underwater images.
- Blue-water underwater images.
- Hazy-water underwater images.

Each comparison illustrates the difference between the original image and the enhanced outputs produced by the proposed framework.

#### Green-Water Image Enhancement

This example demonstrates the enhancement of a green-dominant underwater image.

![Green Water Enhancement Comparison](results/green_water_comparison.png)

#### Blue-Water Image Enhancement

This example demonstrates the enhancement of a blue-dominant underwater image.

![Blue Water Enhancement Comparison](results/blue_water_comparison.png)

#### Hazy-Water Image Enhancement

This example demonstrates the enhancement of an underwater image affected by haze and reduced visibility.

![Hazy Water Enhancement Comparison](results/hazy_water_comparison.png)

### 2. CNN Training and Validation Curve

The training curve illustrates the variation in training and validation loss during the CNN training process.

It helps analyse the model's learning behaviour, convergence and validation performance.

![CNN Training Curve](results/training_curve.png)

### 3. Average Evaluation Metric Graphs

The following graphs illustrate the average evaluation metric results calculated for the evaluated image set.

#### Average UCIQE

UCIQE evaluates underwater image quality using colour-related and contrast characteristics.

![Average UCIQE](results/average_UCIQE.png)

#### Average UIQM

UIQM evaluates overall underwater image quality through colourfulness, sharpness and contrast.

![Average UIQM](results/average_UIQM.png)

#### Average PSNR

PSNR measures pixel-level similarity between the enhanced image and the original input image in this project.

![Average PSNR](results/average_PSNR.png)

#### Average SSIM

SSIM measures structural similarity between the enhanced image and the original input image in this project.

![Average SSIM](results/average_SSIM.png)

### 4. Quantitative Evaluation Tables

The `evaluation/` directory contains the numerical evaluation results.

- `metrics_per_image.csv` — Contains image-wise evaluation metric values for the different enhancement methods.
- `metrics_summary.csv` — Contains summarised evaluation results across the enhancement methods.

Together, the comparison images, training curve, average metric graphs and CSV files provide visual and quantitative views of the framework's performance.

---

## Technology Stack

| Technology / Library | Application |
|---|---|
| Python | Main programming language |
| Google Colab | Notebook-based development and GPU-assisted training |
| TensorFlow / Keras | CNN architecture, model training and inference |
| OpenCV | Image reading, colour conversion and image processing |
| NumPy | Numerical operations and image-array manipulation |
| Pandas | Evaluation tables and metric data |
| Matplotlib | Graphs and visual comparisons |
| scikit-image | Image-quality and image-processing utilities |
| scikit-learn | Supporting data-processing utilities, where used |
| Pillow | Image handling |
| Gradio | Interactive image-enhancement demonstration |

---

## Repository Structure

The repository is organised to keep the main notebook, pipeline illustration, evaluation tables, selected visual results and documentation separate.

```text
Underwater-Image-Enhancement-Using-Deep-Learning/
│
├── Underwater_Image_Enhancement.ipynb
├── Adaptive Underwater Image Enhancement Pipeline.png
├── README.md
├── requirements.txt
│
├── evaluation/
│   ├── README.md
│   ├── metrics_per_image.csv
│   └── metrics_summary.csv
│
└── results/
    ├── README.md
    ├── green_water_comparison.png
    ├── blue_water_comparison.png
    ├── hazy_water_comparison.png
    ├── average_PSNR.png
    ├── average_SSIM.png
    ├── average_UCIQE.png
    ├── average_UIQM.png
    └── training_curve.png
```

The trained `.keras` model and the complete U45 dataset are not included in this repository. The model can be generated by running the notebook's training section.

---

## Installation and Setup

### Option 1: Run in Google Colab (Recommended)

The project notebook is maintained in Google Colab format.

1. Open `Underwater_Image_Enhancement.ipynb` in Google Colab.
2. Set the runtime to use a GPU if one is available. GPU acceleration is recommended for training.
3. Install the dependencies using the notebook's installation cell or run:

```python
!pip install -r requirements.txt
```

4. Upload the U45 dataset to Google Drive or the Colab runtime.
5. Mount Google Drive if the notebook uses Drive-based dataset or output paths.
6. Update the dataset directory/configuration cell to point to the location of the U45 images.
7. Run the notebook cells in order.

### Option 2: Run in a Local Python Environment

A local Python environment can also be used, subject to the installed TensorFlow version and available hardware.

Clone the repository:

```bash
git clone https://github.com/<your-username>/Underwater-Image-Enhancement-Using-Deep-Learning.git
```

Navigate to the project directory:

```bash
cd Underwater-Image-Enhancement-Using-Deep-Learning
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate the environment.

**Windows:**

```bash
venv\Scripts\activate
```

**macOS/Linux:**

```bash
source venv/bin/activate
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Open the notebook in Jupyter or VS Code and configure the dataset path before execution.

The notebook was developed around a Google Colab workflow, so Drive-mounting cells and Colab-specific commands may need to be adapted when running locally.

---

## Running the Notebook

The notebook contains the main workflow for the project.

Run the cells in their intended order:

1. **Environment Setup:** Install and import the required libraries.
2. **Dataset Setup:** Load the U45 dataset and configure the image directory.
3. **Preprocessing:** Define and apply UWBal and percentile-based white balancing.
4. **Pseudo-Target Generation:** Prepare the LAB-based pseudo-targets used for CNN training.
5. **Model Definition:** Build the residual U-Net CNN.
6. **Training:** Train the CNN using the configured training and validation data.
7. **Model Saving:** Save the best-performing model checkpoint.
8. **Inference:** Generate classical and CNN-enhanced images.
9. **Evaluation:** Calculate UCIQE, UIQM, PSNR and SSIM.
10. **Visualisation and Export:** Save comparison images, metric CSV files and training graphs.
11. **Interactive Demonstration:** Launch the Gradio interface after the required trained model is available.

### Important: Trained Model

The trained model file is not included in this repository.

Therefore, run the model-training section before executing notebook cells that load the saved model for CNN inference or the Gradio demonstration.

If you already have a compatible trained model, place it at the path expected by the notebook or update the model-loading path accordingly.

---

## Interactive Demonstration

The project includes a Gradio-based interactive demonstration.

The interface is designed to allow a user to:

- Upload an underwater image.
- View the enhanced output.
- Inspect intermediate and final enhancement results.
- Adjust CNN residual strength.
- Adjust blending strength and post-processing intensity.
- Use a chroma guard option to limit extreme colour values.

The demonstration requires the trained model weights.

Generate the model by running the training section or provide a compatible model at the path configured in the notebook.

---

## Limitations

The project has the following limitations:

1. **Small Dataset:** U45 contains only 45 images, which limits the range of underwater conditions represented.
2. **No Clean Reference Images:** The CNN is trained using generated pseudo-targets rather than genuine clean ground-truth images.
3. **Dependence on Image Statistics:** Adaptive parameter selection uses colour-channel and brightness statistics, which cannot represent every physical property of an underwater environment.
4. **Variation in Underwater Conditions:** Lighting, water type, object distance and scattering can affect enhancement performance.
5. **Residual Colour Casts:** Some images may retain blue, green or warm colour tints after enhancement.
6. **Metric Limitations:** UCIQE and UIQM may not always match human visual judgement. PSNR and SSIM are calculated against the original input, not a clean reference.
7. **Image-Specific Results:** CNN refinement does not improve every image or every metric. Some images may show excessive saturation or changes in brightness.
8. **Computational Requirements:** CNN training benefits from GPU resources, although preprocessing and inference can be performed on a regular computer.

---

## Future Scope

Possible directions for further development include:

- Training and evaluation on larger and more diverse underwater datasets.
- Using paired underwater images and clean reference images for supervised learning.
- Developing more advanced adaptive parameter-selection strategies based on colour distribution, brightness, contrast and visibility.
- Exploring attention mechanisms, multi-scale feature extraction and lightweight transformer-based components.
- Improving haze estimation and correction for low-visibility scenes.
- Optimising inference speed for real-time underwater cameras, remotely operated vehicles and autonomous underwater systems.
- Performing broader evaluation using additional metrics, human visual assessment and independent datasets.

---

## Contributors

- **Simrat Kaur**
- **Sneha Bansal**

**Project Guide:** Dr. Navleen Singh Rekhi, Assistant Professor

**Department:** Computer Science and Engineering / CSE (AI & ML)

**Institution:** DAV Institute of Engineering & Technology, Jalandhar, Punjab, India

**Academic Session:** 2023–2027

---

## Acknowledgements

We express our sincere gratitude to our project guide, **Dr. Navleen Singh Rekhi**, for her guidance and support throughout the development of this project.

We also acknowledge the researchers and contributors responsible for the U45 underwater image dataset and the open-source libraries used in this work.

---

<p align="center">
  <strong>Adaptive Parameter Selection for Enhancement in Underwater Images</strong>
  <br>
  Improving underwater image visibility through adaptive image processing and deep learning.
</p>

