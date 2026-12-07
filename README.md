
# 🌊 Underwater Image Enhancement Using Deep Learning

### Enhancing Underwater Visibility Through Adaptive Image Processing and Deep Learning

<p align="center">
  <img src="Adaptive%20Underwater%20Image%20Enhancement%20Pipeline.png" alt="Adaptive Underwater Image Enhancement Pipeline" width="100%">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.x-blue?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/TensorFlow-Deep%20Learning-orange?logo=tensorflow&logoColor=white" alt="TensorFlow">
  <img src="https://img.shields.io/badge/Keras-CNN-red?logo=keras&logoColor=white" alt="Keras">
  <img src="https://img.shields.io/badge/OpenCV-Image%20Processing-green?logo=opencv&logoColor=white" alt="OpenCV">
  <img src="https://img.shields.io/badge/Gradio-Interactive%20Demo-orange?logo=gradio&logoColor=white" alt="Gradio">
  <img src="https://img.shields.io/badge/Domain-Computer%20Vision-blueviolet" alt="Computer Vision">
</p>

---

## ✨ Project Overview

Underwater images are often affected by colour distortion, poor visibility, low contrast, uneven illumination and haze. These problems occur because water absorbs and scatters light, resulting in images that frequently appear blue or green, with reduced brightness and loss of important visual details.

**Underwater Image Enhancement Using Deep Learning** is a hybrid image enhancement project that combines adaptive image-processing techniques with a deep learning-based Convolutional Neural Network (CNN).

The system follows a multi-stage enhancement approach. It first analyses and corrects the colour characteristics of an underwater image, improves its contrast, and then uses a LAB-based residual U-Net CNN to refine the processed result.

Unlike a conventional enhancement method that applies identical correction parameters to every image, this project incorporates adaptive parameter selection based on image characteristics.

The objective is to produce clearer, more balanced and visually improved underwater images while retaining important structures and details.

### What makes this project interesting?

- 🎨 **Adaptive Colour Correction:** Handles different underwater colour conditions, including blue and green colour casts.
- 🌈 **Contrast Enhancement:** Uses CLAHE to improve local contrast and visibility.
- 🧠 **Deep Learning Refinement:** Uses a residual U-Net CNN to further refine enhanced images.
- 🔬 **LAB Colour Space:** Separates lightness and chromatic information for more controlled processing.
- 📊 **Image Quality Evaluation:** Evaluates results using UCIQE, UIQM, PSNR and SSIM.
- 🖥️ **Interactive Interface:** Includes a Gradio-based demonstration for testing underwater images.

---

## 📌 Table of Contents

- [Project Overview](#-project-overview)
- [The Problem](#-the-problem)
- [Key Features](#-key-features)
- [How the System Works](#-how-the-system-works)
- [Enhancement Techniques](#-enhancement-techniques)
- [Deep Learning Architecture](#-deep-learning-architecture)
- [Dataset and Training](#-dataset-and-training)
- [Performance Evaluation](#-performance-evaluation)
- [Visual Results](#-visual-results)
- [Technology Stack](#-technology-stack)
- [Project Structure](#-project-structure)
- [Installation and Setup](#-installation-and-setup)
- [Running the Project](#-running-the-project)
- [Interactive Demonstration](#-interactive-demonstration)
- [Limitations](#-limitations)
- [Future Improvements](#-future-improvements)

---

## 🔍 The Problem

Capturing high-quality images underwater is challenging because light behaves differently when travelling through water.

Some of the common problems include:

| Underwater Degradation | Description |
|---|---|
| 🔵 Blue Colour Cast | Red wavelengths are absorbed more rapidly, resulting in blue-dominant images. |
| 🟢 Green Colour Cast | Suspended particles, algae and environmental conditions can cause greenish colour distortion. |
| 🌫️ Underwater Haze | Light scattering reduces visibility and makes objects appear blurred. |
| 🌑 Low Brightness | Limited light penetration produces dark and poorly illuminated images. |
| 📉 Reduced Contrast | Scattering and uneven illumination reduce the distinction between objects and their surroundings. |
| 🔎 Detail Loss | Fine textures, edges and object boundaries become difficult to distinguish. |

Traditional image enhancement techniques can improve some of these conditions, but fixed parameters may not work equally well for every underwater scene.

This project addresses these challenges through a combination of adaptive image processing and CNN-based refinement.

---

## 🚀 Key Features

| Feature | Description |
|---|---|
| Adaptive White Balancing | Corrects underwater colour imbalance using image statistics. |
| UWBal Processing | Performs colour compensation and brightness-aware contrast enhancement. |
| Percentile-Based Correction | Uses percentile-based intensity stretching for improved colour distribution. |
| CLAHE | Improves local contrast through adaptive histogram equalisation. |
| LAB Colour Processing | Separates lightness from chromatic information. |
| Residual U-Net CNN | Refines the processed image through deep learning. |
| Pseudo-Target Generation | Creates training targets using controlled image-processing operations. |
| Composite Loss Function | Combines reconstruction, structural, smoothness and image-quality-related objectives. |
| Quality Assessment | Calculates UCIQE, UIQM, PSNR and SSIM. |
| Gradio Interface | Provides an interactive way to test the enhancement pipeline. |

---

## ⚙️ How the System Works

The complete enhancement process consists of three major stages.

### Stage 1 — UWBal: Adaptive Colour Compensation

The first stage analyses the input image and estimates its dominant colour characteristics using average RGB channel values.

Based on the detected condition, the system applies different correction strengths.

The implemented colour compensation settings are:

| Image Condition | Red Channel Adjustment | Green Channel Adjustment |
|---|---:|---:|
| Green-dominant | +25% | -8% |
| Blue-dominant | +30% | No additional reduction |
| Balanced / Other | +10% | No additional reduction |

After colour correction, the image is converted from RGB to LAB colour space.

CLAHE is applied to the L (lightness) channel to improve local contrast without directly applying histogram equalisation to the colour channels.

The CLAHE clip limit is selected according to average lightness:

| Average Lightness | Clip Limit |
|---|---:|
| Below 100 | 1.8 |
| 100 or above | 1.2 |

A tile grid of 16 × 16 is used.

The resulting lightness channel is blended with the original lightness:

\[
L_{\text{new}}=0.55L+0.45CLAHE(L)
\]

This stage improves colour balance and local visibility.

### Stage 2 — Percentile-Based White Balancing

The second stage performs additional colour correction using percentile-based intensity stretching.

Instead of relying on the absolute minimum and maximum values, the algorithm uses the 3rd and 97th percentiles of each colour channel.

This reduces the influence of extreme pixel values.

The correction weights are:

| Channel | Weight |
|---|---:|
| Red | 1.0 |
| Green | 0.6 |
| Blue | 0.4 |

A global correction strength of 0.5 is used.

The correction can be represented as:

\[
C_{\text{new}}=C+0.5w(C_{\text{stretched}}-C)
\]

Where:

- \(C\) = Original channel
- \(C_{\text{stretched}}\) = Percentile-stretched channel
- \(w\) = Channel-specific correction weight

This stage further adjusts the intensity distribution and helps reduce remaining colour imbalance.

### Stage 3 — LAB-Based Residual U-Net CNN

The final stage uses a deep learning model to refine the processed image.

The CNN operates on normalised LAB images and predicts residual corrections rather than generating an entirely new image.

The model:

- Extracts image features through convolutional layers.
- Captures spatial information using an encoder-decoder structure.
- Uses skip connections to preserve fine details.
- Predicts residual corrections using a final convolutional layer.
- Adds the predicted residual to the original LAB input.

The predicted residual is scaled by 0.16 before being added to the input image.

This allows the network to make controlled refinements to the processed image.

---

## 🔄 Complete Enhancement Workflow

The following diagram illustrates the complete image-enhancement process.

```mermaid
flowchart TD
    A["📷 Original Underwater Image"] --> B["UWBal Processing"]
    B --> C["Adaptive Colour Compensation"]
    C --> D["LAB Conversion"]
    D --> E["CLAHE on Lightness Channel"]
    E --> F["Percentile-Based White Balancing"]
    F --> G["LAB Normalisation"]
    G --> H["Residual U-Net CNN"]
    H --> I["Residual Correction"]
    I --> J["Enhanced Underwater Image"]
    J --> K["Quality Evaluation"]
    K --> L["UCIQE | UIQM | PSNR | SSIM"]
```

**Note:** Quality metrics are calculated after image enhancement. They are used for evaluation and comparison, not as an automatic feedback controller during inference.

---

## 🧠 Deep Learning Architecture

The project uses a compact **Residual U-Net Convolutional Neural Network** developed using TensorFlow and Keras.

The network follows an encoder-bottleneck-decoder architecture.

### Architecture Components

| Component | Configuration | Purpose |
|---|---|---|
| Encoder 1 | 32 filters | Extracts low-level image features. |
| Encoder 2 | 64 filters | Learns more complex spatial features. |
| Encoder 3 | 128 filters | Captures deeper image representations. |
| Bottleneck | 256 filters | Processes high-level features. |
| Decoder | Bilinear upsampling | Reconstructs image features. |
| Skip Connections | Encoder-to-decoder connections | Retain spatial information and details. |
| Output Layer | 1 × 1 convolution, tanh | Predicts residual corrections. |

The model contains approximately **1.95 million parameters**.

### Why Residual Learning?

Instead of asking the CNN to reconstruct an entire enhanced image, residual learning allows the model to predict only the correction required.

The final output is calculated as:

\[
LAB_{\text{output}}=LAB_{\text{input}}+0.16R
\]

Where \(R\) represents the residual predicted by the CNN.

This approach provides a controlled way of refining the preprocessed image.

### Composite Loss Function

The CNN uses a composite loss function with five components:

1. L1 reconstruction loss
2. SSIM-based structural loss
3. Total Variation loss
4. UCIQE-related surrogate term
5. Sharpness-related surrogate term

The implemented objective is:

\[
\begin{aligned}
Loss={}&0.50L_1+0.25(1-SSIM_L)+0.003TV\\
&-0.15UCIQE_s-0.08Sharp_s
\end{aligned}
\]

The combination encourages the network to learn pseudo-target reconstruction while considering structural information, smoothness and image-quality-related characteristics.

---

## 🗂️ Dataset and Training

### Dataset: U45

The project uses the **U45 Underwater Image Dataset**, consisting of 45 real underwater images.

The dataset covers three underwater image categories:

| Image Category | Number of Images |
|---|---:|
| Green Water | 15 |
| Blue Water | 15 |
| Hazy Water | 15 |
| **Total** | **45** |

### Dataset Split

| Dataset | Number of Images |
|---|---:|
| Training | 20 |
| Testing | 25 |
| **Total** | **45** |

The category-wise split uses a fixed random seed of 42.

The held-out testing set contains 9 green-water, 8 blue-water and 8 hazy-water images.

### Pseudo-Target Generation

The U45 dataset does not provide clean reference images for the degraded underwater inputs.

To train the CNN, the project generates pseudo-targets using controlled LAB-based enhancement operations.

The pseudo-target generation process includes:

- CLAHE applied to the lightness channel.
- Lightness blending using 60% original and 40% enhanced lightness.
- Moving the a and b colour channels 12% towards the neutral value of 128.
- Selecting the CLAHE clip limit based on average lightness.

The generated pseudo-targets provide enhancement examples for CNN training. They should not be interpreted as genuine clean ground-truth images.

### Training Configuration

| Parameter | Value |
|---|---|
| Framework | TensorFlow / Keras |
| Input Size | 256 × 256 |
| Optimiser | Adam |
| Initial Learning Rate | 0.001 |
| Batch Size | 4 |
| Maximum Epochs | 120 |
| Data Augmentation | Horizontal Flipping |
| Augmented Training Pairs | 40 |
| Validation Split | 15% |
| Random Seed | 42 |
| Loss Function | Composite UCIQE-Guided Loss |

The training process also uses learning-rate reduction, early stopping and model checkpointing.

In the reported experiment, the lowest validation loss was reached at approximately epoch 58. Early stopping occurred at epoch 78, and the best weights were restored.

---

## 📊 Performance Evaluation

To assess the quality of the enhanced images, the project uses four evaluation metrics.

| Metric | Full Form | What It Measures |
|---|---|---|
| **UCIQE** | Underwater Colour Image Quality Evaluation | Colour distribution, saturation and contrast characteristics. |
| **UIQM** | Underwater Image Quality Measure | Colourfulness, sharpness and contrast. |
| **PSNR** | Peak Signal-to-Noise Ratio | Pixel-level similarity between images. |
| **SSIM** | Structural Similarity Index | Structural similarity between images. |

### Overall Performance Comparison

The framework evaluates three image versions:

- Original underwater image
- Classical enhancement using UWBal and percentile-based white balancing
- CNN-based enhancement using the residual U-Net

The reported overall results are:

| Metric | Original | Classical Enhancement | CNN Enhancement |
|---|---:|---:|---:|
| UCIQE | 0.548 | 0.650 | **0.690** |
| UIQM | 0.764 | 0.940 | **0.961** |
| PSNR (dB) | — | 18.76 | **19.85** |
| SSIM | — | **0.786** | 0.727 |

### Key Observations

- CNN-based enhancement achieved the highest reported UCIQE score of **0.690**.
- CNN-based enhancement achieved the highest reported UIQM score of **0.961**.
- The CNN-based approach achieved a PSNR of **19.85 dB**, compared with 18.76 dB for classical enhancement.
- Classical enhancement achieved a higher SSIM value of **0.786**, compared with 0.727 for CNN enhancement.
- The results demonstrate that improvements in underwater image quality do not necessarily mean every individual metric will improve.

**Important evaluation detail:** UCIQE and UIQM are no-reference metrics. PSNR and SSIM are calculated against the original input image because clean reference images are unavailable. Therefore, PSNR and SSIM represent similarity to the original input, not similarity to a perfect enhanced reference.

---

## 🖼️ Visual Results

Explore the visual outputs generated by the enhancement framework.

### 1. Underwater Image Enhancement Comparisons

The following examples demonstrate the system's behaviour under different underwater conditions.

<table>
  <tr>
    <th>Green Water</th>
    <th>Blue Water</th>
  </tr>
  <tr>
    <td>
      <img src="results/green_water_comparison.png" alt="Green Water Comparison">
    </td>
    <td>
      <img src="results/blue_water_comparison.png" alt="Blue Water Comparison">
    </td>
  </tr>
</table>

**Green-water enhancement:** Demonstrates colour correction and visibility improvement for green-dominant underwater scenes.

**Blue-water enhancement:** Demonstrates correction of blue-dominant underwater scenes affected by wavelength-dependent colour loss.

### Hazy-Water Enhancement

<img src="results/hazy_water_comparison.png" alt="Hazy Water Comparison" width="100%">

Demonstrates the enhancement of an underwater scene affected by haze and reduced visibility.

### 2. CNN Training Performance

<img src="results/training_curve.png" alt="CNN Training Curve" width="85%">

The training curve illustrates the variation in training and validation loss throughout the model-training process.

### 3. Average Image Quality Metrics

The following visualisations show the average evaluation scores obtained during experimentation.

<table>
  <tr>
    <th>Average UCIQE</th>
    <th>Average UIQM</th>
  </tr>
  <tr>
    <td><img src="results/average_UCIQE.png" alt="Average UCIQE"></td>
    <td><img src="results/average_UIQM.png" alt="Average UIQM"></td>
  </tr>
  <tr>
    <th>Average PSNR</th>
    <th>Average SSIM</th>
  </tr>
  <tr>
    <td><img src="results/average_PSNR.png" alt="Average PSNR"></td>
    <td><img src="results/average_SSIM.png" alt="Average SSIM"></td>
  </tr>
</table>

### 4. Detailed Evaluation Data

The `evaluation/` directory contains the quantitative evaluation tables:

- `metrics_per_image.csv` — Image-wise evaluation results for the different enhancement methods.
- `metrics_summary.csv` — Summary of evaluation results across enhancement methods.

---

## 🛠️ Technology Stack

The project uses the following tools, frameworks and libraries:

| Technology | Application |
|---|---|
| Python | Core programming language |
| TensorFlow | Deep learning framework |
| Keras | CNN architecture and model training |
| OpenCV | Image processing and colour-space conversion |
| NumPy | Numerical operations and image-array processing |
| Pandas | Data manipulation and evaluation tables |
| Matplotlib | Graphs and visualisation |
| scikit-image | Image-processing and evaluation utilities |
| Gradio | Interactive image-enhancement interface |
| Google Colab | Notebook development and model training |
| VS Code | Local development and editing |

---

## 📁 Project Structure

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

### Important Files

| File | Description |
|---|---|
| `Underwater_Image_Enhancement.ipynb` | Main notebook containing the complete enhancement and training workflow. |
| `requirements.txt` | Required Python dependencies. |
| `evaluation/` | Quantitative image-quality evaluation results. |
| `results/` | Comparison images, training curves and average metric graphs. |
| `Adaptive Underwater Image Enhancement Pipeline.png` | Visual representation of the enhancement pipeline. |

The U45 dataset and trained `.keras` model are not included in the repository. The trained model can be generated by executing the notebook's training section.

---

## 💻 Installation and Setup

### Prerequisites

Before running the project, ensure that you have:

- Python 3.x
- Google Colab or a local Python environment
- U45 underwater image dataset
- Required Python libraries
- GPU support recommended for CNN training

### Step 1: Clone the Repository

```bash
git clone https://github.com/<your-username>/Underwater-Image-Enhancement-Using-Deep-Learning.git
```

### Step 2: Navigate to the Project Directory

```bash
cd Underwater-Image-Enhancement-Using-Deep-Learning
```

### Step 3: Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### Step 4: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 5: Open the Notebook

Open:

`Underwater_Image_Enhancement.ipynb`

You can use Google Colab, Jupyter Notebook or VS Code.

**Google Colab is recommended**, as the notebook was developed around a Colab-based workflow.

### Step 6: Configure the Dataset

- Obtain the U45 dataset from its authorised source.
- Extract the dataset.
- Configure the dataset directory in the notebook.
- Mount Google Drive if required by the notebook.

### Step 7: Execute the Notebook

Run the notebook cells in order to:

1. Install and import dependencies.
2. Load the U45 dataset.
3. Apply UWBal preprocessing.
4. Perform percentile-based white balancing.
5. Generate LAB-based pseudo-targets.
6. Build the residual U-Net CNN.
7. Train the model.
8. Generate enhanced images.
9. Calculate image-quality metrics.
10. Export graphs, comparison images and CSV files.
11. Launch the Gradio interface.

**Note:** The trained model is not included in the repository. Execute the training section before running the CNN inference and Gradio sections, unless a compatible trained model is already available.

---

## 🖥️ Interactive Demonstration

The project also includes an interactive interface built using **Gradio**.

It allows users to test underwater image enhancement through a simple interface.

Available functionality includes:

- Uploading an underwater image.
- Viewing the enhanced output.
- Inspecting enhancement results.
- Adjusting CNN residual strength.
- Adjusting blending strength.
- Controlling post-processing intensity.
- Using a chroma guard option to limit extreme colour values.

The interface requires the trained CNN model to be available at the configured model path.

---

## ⚠️ Limitations

Although the framework provides a multi-stage approach to underwater image enhancement, some limitations remain:

- The U45 dataset contains a relatively small number of images.
- The CNN uses generated pseudo-targets rather than genuine clean reference images.
- Some underwater images may retain residual blue, green or warm colour casts.
- Enhancement performance can vary with lighting, visibility and water conditions.
- CNN refinement may not improve every image or every evaluation metric.
- PSNR and SSIM are calculated against the original input rather than a clean enhanced reference.
- Training the CNN benefits from GPU acceleration.

---

## 🔮 Future Improvements

The framework can be extended in several ways:

- Expand training and testing using larger underwater image datasets.
- Introduce paired underwater and reference images for supervised learning.
- Improve adaptive parameter selection for different underwater environments.
- Explore attention-based CNNs and multi-scale feature extraction.
- Improve haze removal and low-visibility enhancement.
- Optimise the model for real-time underwater image processing.
- Evaluate performance across additional datasets.
- Explore deployment for underwater robotics, marine research and autonomous underwater systems.

---

## ⭐ If You Find This Project Interesting

If this project is useful for your learning, research or development work, consider giving the repository a **Star ⭐** on GitHub.

Contributions, suggestions and feedback are always welcome!

---

<p align="center">
  <strong>🌊 Making Underwater Images Clearer with Deep Learning</strong>
  <br>
  Adaptive Image Processing • Computer Vision • CNN-Based Enhancement
</p>
