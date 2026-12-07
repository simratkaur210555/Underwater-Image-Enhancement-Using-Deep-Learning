
# 🌊 Underwater Image Enhancement Using Deep Learning

<p align="center">
  <strong>An intelligent deep learning-based approach for enhancing underwater images through adaptive image processing and CNN-based refinement.</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.x-blue?logo=python" />
  <img src="https://img.shields.io/badge/TensorFlow-Keras-orange?logo=tensorflow" />
  <img src="https://img.shields.io/badge/OpenCV-Image%20Processing-green?logo=opencv" />
  <img src="https://img.shields.io/badge/Deep%20Learning-CNN-red" />
  <img src="https://img.shields.io/badge/Interface-Gradio-orange" />
  <img src="https://img.shields.io/badge/Platform-Google%20Colab-yellow?logo=googlecolab" />
</p>

---

## 📌 Project Overview

Underwater images often suffer from poor visibility, color distortion, low contrast, haze, and loss of important visual details. These problems occur because water absorbs and scatters light differently across color channels, making underwater photographs appear greenish, bluish, or faded.

This project presents a **Deep Learning-based Underwater Image Enhancement Framework** that combines adaptive image processing techniques with a Convolutional Neural Network (CNN) to improve underwater image quality.

The framework first applies classical enhancement techniques to correct color imbalance and improve contrast. The enhanced image is then refined using a CNN trained in LAB color space. This combination helps improve visual appearance while preserving important image details.

The project also evaluates enhancement performance using commonly used image quality metrics and provides an interactive interface through Gradio.

### 🎯 Main Objectives

- Improve underwater image visibility and clarity.
- Reduce greenish and bluish color distortions.
- Enhance image contrast and brightness.
- Recover more natural-looking colors.
- Preserve important structures and visual details.
- Combine traditional image processing with deep learning.
- Evaluate enhancement performance using multiple image quality metrics.
- Provide an interactive interface for testing underwater images.

---

## 🖼️ Project Pipeline

The complete framework follows a multi-stage enhancement process, beginning with an underwater input image and ending with the final enhanced output.

<p align="center">
  <img src="Adaptive%20Underwater%20Image%20Enhancement%20Pipeline.png" alt="Adaptive Underwater Image Enhancement Pipeline" width="100%">
</p>

---

## ✨ Key Features

| Feature | Description |
|---|---|
| Adaptive White Balancing | Corrects underwater color distortions based on image characteristics. |
| Percentile-Based White Balancing | Improves color distribution by adjusting individual color channels. |
| CLAHE Enhancement | Improves local contrast and visibility. |
| LAB Color Space Processing | Separates image brightness information from color information for more controlled enhancement. |
| CNN-Based Refinement | Uses a Residual U-Net architecture to refine enhanced images. |
| Residual Learning | Helps the network learn image corrections while retaining original image information. |
| Image Quality Evaluation | Evaluates results using UCIQE, UIQM, PSNR, and SSIM. |
| Interactive Gradio Interface | Allows users to upload images and experiment with enhancement settings. |

---

## ⚙️ Methodology

The proposed framework consists of multiple stages. Each stage addresses a different type of underwater image degradation.

### 1. Input Image

The process begins with an underwater image containing common visual problems such as:

- Green or blue color dominance.
- Poor illumination.
- Low contrast.
- Haze and reduced visibility.
- Loss of fine details.

The input image is passed through the classical enhancement pipeline.

### 2. Adaptive White Balancing (UWBal)

Underwater images often have an unnatural color appearance because different wavelengths of light are absorbed at different rates.

The adaptive white balancing stage analyzes the average color characteristics of the input image and applies suitable color corrections.

Depending on the dominant color characteristics, the system adjusts the red and green channels to reduce unwanted color casts.

This stage aims to:

- Reduce excessive green and blue tones.
- Improve overall color balance.
- Make underwater objects appear more natural.
- Prepare the image for further enhancement.

### 3. Percentile-Based White Balancing

The framework also incorporates percentile-based white balancing to improve the distribution of colors.

This technique examines the intensity distribution of individual color channels and adjusts their ranges.

Different channel weights are used to control the strength of correction, helping improve color balance without applying the same correction intensity to every channel.

### 4. CLAHE-Based Contrast Enhancement

Contrast Limited Adaptive Histogram Equalization (CLAHE) is used to improve local contrast.

Unlike conventional histogram equalization, CLAHE works on smaller regions of the image and limits excessive contrast amplification.

In this project, CLAHE is applied to the brightness component of the image in LAB color space.

The technique helps:

- Improve visibility in darker regions.
- Reveal details that are difficult to distinguish.
- Enhance local contrast.
- Improve the overall appearance of underwater scenes.

### 5. LAB Color Space Processing

The framework uses LAB color space to separate brightness information from color information.

This allows brightness enhancement to be performed independently of color correction.

The LAB representation is particularly useful for the CNN refinement stage because it allows the model to learn corrections while working with separate lightness and color components.

### 6. CNN-Based Image Refinement

After classical enhancement, the image is passed through a Convolutional Neural Network for further refinement.

The project uses a **Residual U-Net architecture** developed using TensorFlow and Keras.

The network learns image corrections from training examples and generates a residual refinement that is applied to the input image.

The architecture includes:

- Encoder blocks for extracting image features.
- A bottleneck layer for deeper feature representation.
- Decoder blocks for reconstructing image information.
- Skip connections for retaining spatial details.
- A final convolutional layer for generating the refinement output.

The network contains approximately 1.95 million trainable parameters.

### 7. Residual Learning

Residual learning allows the CNN to focus on correcting remaining image distortions instead of generating an entirely new image.

The network learns additional corrections that are combined with the classically enhanced image.

This approach helps retain useful information from earlier enhancement stages while improving the final visual output.

### 8. Final Enhanced Image

The final output combines classical enhancement and CNN-based refinement.

The resulting image aims to provide:

- Better color balance.
- Improved contrast.
- Enhanced visibility.
- More natural-looking colors.
- Better preservation of image structures.

---

## 🧠 Deep Learning Architecture

The deep learning component uses a Residual U-Net model implemented with TensorFlow/Keras.

### Architecture Components

| Component | Purpose |
|---|---|
| Encoder | Extracts features from the input image. |
| Bottleneck | Learns deeper and more complex image representations. |
| Decoder | Reconstructs image information using extracted features. |
| Skip Connections | Preserve spatial information between encoder and decoder stages. |
| Output Layer | Produces the final learned image refinement. |
| Residual Learning | Applies learned corrections to the enhanced input image. |

### Network Structure

The model contains multiple encoder and decoder stages with progressively changing feature dimensions.

- Initial encoder stage: 32 filters.
- Second encoder stage: 64 filters.
- Third encoder stage: 128 filters.
- Bottleneck stage: 256 filters.
- Decoder stages: Bilinear upsampling with skip connections.
- Output: A convolutional layer that generates the learned residual correction.

The model is designed to learn image enhancement features while retaining useful spatial information.

---

## 📂 Dataset

The project uses the **U45 Underwater Image Dataset**.

The dataset contains 45 underwater images representing three different underwater conditions.

| Image Category | Number of Images |
|---|---:|
| Green Water | 15 |
| Blue Water | 15 |
| Hazy Water | 15 |
| **Total** | **45** |

### Dataset Distribution

The dataset is divided into training and testing subsets.

| Dataset | Number of Images |
|---|---:|
| Training Set | 20 |
| Testing Set | 25 |
| **Total** | **45** |

The dataset split uses a fixed random seed to maintain reproducibility.

The held-out testing set contains images from all three categories:

- Green water: 9 images.
- Blue water: 8 images.
- Hazy water: 8 images.

**Note:** The original dataset is not included in this repository. Users need to obtain the dataset separately before running the complete notebook.

---

## 🏋️ Model Training

The CNN is trained using enhanced images and automatically generated pseudo-targets.

Since clean ground-truth images are not available for the underwater dataset, pseudo-targets are generated using classical image enhancement techniques.

### Pseudo-Target Generation

The pseudo-target generation process uses:

- CLAHE-based enhancement on the lightness channel.
- Lightness blending to retain information from the original image.
- Color-channel adjustments towards a more neutral appearance.
- Adaptive contrast enhancement based on image brightness.

These pseudo-targets provide approximate enhancement references for supervised training.

### Training Configuration

| Parameter | Configuration |
|---|---|
| Input Image Size | 256 × 256 |
| Training Pairs | 40 augmented pairs |
| Data Augmentation | Horizontal flipping |
| Validation Split | 15% |
| Optimizer | Adam |
| Learning Rate | 0.001 |
| Batch Size | 4 |
| Maximum Epochs | 120 |
| Model Architecture | Residual U-Net |
| Framework | TensorFlow / Keras |

### Loss Function

The model uses a composite loss function that combines multiple objectives to guide training.

The loss considers:

- L1 reconstruction loss for image-level differences.
- SSIM-based structural loss for preserving image structure.
- Total Variation loss for reducing unwanted visual noise.
- UCIQE-related loss for improving underwater image quality characteristics.
- Sharpness-related loss for retaining image details.

### Training Optimization

The training process includes:

- Early stopping to prevent unnecessary training.
- Learning rate reduction when validation performance stops improving.
- Model checkpointing to preserve the best-performing model.
- Restoration of the best validation weights.

The best validation performance was observed around epoch 58, and training stopped at epoch 78.

---

## 📊 Model Evaluation

The framework evaluates image enhancement performance using four image quality metrics.

| Metric | Purpose |
|---|---|
| UCIQE | Measures underwater image quality using color, contrast, and saturation characteristics. |
| UIQM | Evaluates underwater image quality using multiple perceptual quality components. |
| PSNR | Measures pixel-level similarity between two images. |
| SSIM | Measures structural similarity between two images. |

### Evaluation Results

The following table presents the average evaluation results obtained during the project.

| Metric | Original Images | Classical Enhancement | CNN Enhancement |
|---|---:|---:|---:|
| UCIQE | 0.548 | 0.650 | **0.690** |
| UIQM | 0.764 | 0.940 | **0.961** |
| PSNR | — | 18.76 | **19.85** |
| SSIM | — | **0.786** | 0.727 |

### Result Analysis

- **UCIQE:** The CNN-enhanced images achieved the highest score, indicating improvement in underwater color and contrast characteristics.
- **UIQM:** The CNN-based approach achieved the highest score, showing improved overall underwater image quality according to this metric.
- **PSNR:** The CNN-enhanced images achieved a higher score than the classical enhancement results.
- **SSIM:** Classical enhancement achieved a higher score than CNN enhancement, indicating better structural similarity under this evaluation setup.

The results show that CNN-based refinement improves several image quality measurements, although not every metric improves simultaneously.

**Evaluation Note:** Clean reference images are not available for this dataset. Therefore, PSNR and SSIM are calculated using the original input images as the comparison reference. These values should be interpreted in that context and do not represent similarity to a perfect ground-truth enhanced image.

---

## 🖼️ Visual Results

The following examples demonstrate the enhancement results across different underwater conditions.

### 1. Green Water Image Enhancement

<p align="center">
  <img src="results/green_water_comparison.png" alt="Green Water Image Enhancement Comparison" width="90%">
</p>

The enhancement process reduces the greenish appearance and improves the overall visibility and color balance of the underwater image.

### 2. Blue Water Image Enhancement

<p align="center">
  <img src="results/blue_water_comparison.png" alt="Blue Water Image Enhancement Comparison" width="90%">
</p>

The enhancement process improves the color appearance of blue-dominant underwater scenes while improving contrast and visibility.

### 3. Hazy Water Image Enhancement

<p align="center">
  <img src="results/hazy_water_comparison.png" alt="Hazy Water Image Enhancement Comparison" width="90%">
</p>

The enhancement process improves the appearance of hazy underwater images by increasing visibility and enhancing local contrast.

---

## 📈 Training and Evaluation Graphs

### Model Training Curve

<p align="center">
  <img src="results/training_curve.png" alt="Model Training Curve" width="85%">
</p>

The training curve illustrates the model's learning behaviour throughout the training process.

### Average Evaluation Metrics

**UCIQE**

<p align="center">
  <img src="results/average_UCIQE.png" alt="Average UCIQE Comparison" width="85%">
</p>

**UIQM**

<p align="center">
  <img src="results/average_UIQM.png" alt="Average UIQM Comparison" width="85%">
</p>

**PSNR**

<p align="center">
  <img src="results/average_PSNR.png" alt="Average PSNR Comparison" width="85%">
</p>

**SSIM**

<p align="center">
  <img src="results/average_SSIM.png" alt="Average SSIM Comparison" width="85%">
</p>

---

## 🖥️ Interactive Gradio Interface

The project also includes an interactive interface developed using Gradio.

The interface allows users to upload underwater images and experiment with different enhancement settings.

### Interface Features

- Upload an underwater image.
- View the enhanced output.
- Adjust CNN residual strength.
- Control image blending strength.
- Modify post-processing intensity.
- Adjust chroma guard settings.
- Experiment with enhancement parameters.

The interface makes the framework easier to test without requiring users to manually modify the enhancement pipeline.

**Note:** The trained CNN model must be available before using the CNN-based refinement functionality. The model file is not included in this repository because of its large size.
<p align="center">
  <img src="gradio_preview.png" alt="Gradio Interactive Interface Preview" width="90%">
</p>
---

## 🛠️ Technologies and Libraries

The project uses the following technologies and libraries:

| Technology | Application |
|---|---|
| Python | Core programming language |
| TensorFlow | Deep learning framework |
| Keras | CNN model development |
| OpenCV | Image processing and enhancement |
| NumPy | Numerical operations |
| Pandas | Dataset and evaluation data handling |
| Matplotlib | Visualization and plotting |
| scikit-image | Image quality evaluation |
| Gradio | Interactive user interface |
| Google Colab | Notebook execution and model training |
| Jupyter Notebook | Development environment |

---

## 📁 Project Structure

The repository is organized as follows:

```text
Underwater-Image-Enhancement-Using-Deep-Learning/
│
├── Underwater_Image_Enhancement.ipynb
│
├── Adaptive Underwater Image Enhancement Pipeline.png
│
├── requirements.txt
│
├── README.md
│
├── evaluation/
│   ├── metrics_per_image.csv
│   ├── metrics_summary.csv
│   └── README.md
│
└── results/
    ├── green_water_comparison.png
    ├── blue_water_comparison.png
    ├── hazy_water_comparison.png
    ├── training_curve.png
    ├── average_UCIQE.png
    ├── average_UIQM.png
    ├── average_PSNR.png
    ├── average_SSIM.png
    └── README.md
```

---

## 🚀 Getting Started

Follow the instructions below to run the project.

### 1. Clone the Repository

```bash
git clone https://github.com/simratkaur210555/Underwater-Image-Enhancement-Using-Deep-Learning.git
```

### 2. Navigate to the Project Directory

```bash
cd Underwater-Image-Enhancement-Using-Deep-Learning
```

### 3. Install Dependencies

Install the required Python libraries using the requirements file.

```bash
pip install -r requirements.txt
```

### 4. Open the Notebook

Open the following notebook:

```text
Underwater_Image_Enhancement.ipynb
```

You can run it using Google Colab or Jupyter Notebook.

### 5. Configure the Dataset

Obtain the U45 dataset separately and update the dataset path in the notebook according to your environment.

If you are using Google Colab, configure Google Drive access and update the relevant file paths.

### 6. Run the Notebook

Execute the notebook cells in sequence.

The notebook covers:

- Dataset loading and preprocessing.
- Adaptive white balancing.
- Percentile-based white balancing.
- CLAHE enhancement.
- LAB color space processing.
- CNN architecture creation.
- Pseudo-target generation.
- Model training.
- Image enhancement.
- Evaluation metrics.
- Result visualization.
- Gradio interface.

**Important:** The trained model is not included in this repository. Run the training section to generate the model checkpoint before executing the CNN inference and Gradio sections.

---

## 📄 Evaluation Files

The `evaluation/` directory contains the CSV files generated during the evaluation process.

| File | Description |
|---|---|
| `metrics_per_image.csv` | Contains individual image evaluation results. |
| `metrics_summary.csv` | Contains summarized evaluation results. |

These files allow users to examine the performance of different enhancement stages in a structured format.

---

## ⚠️ Limitations

Although the framework improves several aspects of underwater image quality, it has some limitations:

- The dataset contains a relatively small number of images.
- Clean ground-truth images are unavailable.
- Pseudo-targets provide approximate enhancement references rather than perfect targets.
- Enhancement performance may vary depending on underwater lighting and environmental conditions.
- Different evaluation metrics may show different trends.
- CNN training and inference can benefit from GPU acceleration.
- The trained model is not included in the repository.

---

## 🔮 Future Improvements

The framework can be extended in several ways:

- Train the model on larger and more diverse underwater datasets.
- Use paired underwater and clean reference images.
- Explore attention-based CNN architectures.
- Experiment with multi-scale feature extraction.
- Improve haze and backscatter removal.
- Optimize the model for real-time underwater image enhancement.
- Evaluate performance on additional underwater datasets.
- Include human-based visual quality assessments.
- Improve generalization across different underwater environments.

---

## 💡 Applications

Underwater image enhancement has several practical applications:

- Marine biology and aquatic research.
- Underwater photography and videography.
- Coral reef monitoring.
- Marine life observation.
- Underwater robotics.
- Subsea exploration.
- Oceanographic research.
- Underwater object detection and recognition.

---

## ⭐ Conclusion

This project demonstrates a hybrid approach to underwater image enhancement by combining classical image processing techniques with deep learning-based refinement.

The framework uses adaptive white balancing, percentile-based color correction, CLAHE, LAB color space processing, and a Residual U-Net CNN to improve underwater image appearance.

The evaluation results demonstrate improvements in several underwater image quality metrics, particularly UCIQE, UIQM, and PSNR, compared with the classical enhancement stage.

By combining traditional image enhancement methods with a CNN-based refinement model, the project provides a practical framework for improving the visibility, color balance, and overall appearance of underwater images.

---

<p align="center">
  <strong>🌊 Underwater Image Enhancement Using Deep Learning</strong>
  <br>
  <em>Enhancing underwater visibility through adaptive image processing and deep learning.</em>
</p>
