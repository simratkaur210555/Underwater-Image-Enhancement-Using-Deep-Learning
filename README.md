
# Underwater Image Enhancement Using Deep Learning

An adaptive underwater image enhancement system that combines traditional image processing techniques with a deep learning-based CNN to improve the colour, brightness, contrast, visibility and overall appearance of underwater images.

<p align="center">
  <img src="Adaptive%20Underwater%20Image%20Enhancement%20Pipeline.png" alt="Adaptive Underwater Image Enhancement Pipeline" width="100%">
</p>

---

## About the Project

Underwater images often suffer from poor visibility, colour distortion, low contrast, uneven illumination and haze. These issues occur because water absorbs and scatters light, causing underwater scenes to appear predominantly blue or green and making important details difficult to distinguish.

**Underwater Image Enhancement Using Deep Learning** is a project developed to address these challenges through a combination of adaptive image processing and deep learning.

Instead of applying the same enhancement settings to every image, the system analyses image characteristics and selects suitable correction parameters. It then uses a LAB-based residual U-Net Convolutional Neural Network (CNN) to further refine the enhanced image.

The system is designed to work with different underwater conditions, including:

- Green-water images
- Blue-water images
- Hazy and low-visibility images

The final output is an enhanced underwater image with improved colour balance, contrast, brightness and visibility while attempting to preserve important image details.

---

## How It Works

The enhancement process consists of three main stages.

### 1. UWBal – Underwater White Balance

The first stage performs adaptive colour correction and contrast enhancement.

- Analyses the average RGB channel values to identify dominant colour characteristics.
- Applies adaptive red-channel compensation to address underwater colour loss.
- Reduces excessive green intensity when required.
- Converts the image into LAB colour space.
- Applies CLAHE (Contrast Limited Adaptive Histogram Equalization) to the lightness channel to improve local contrast.

### 2. Percentile-Based White Balancing

The second stage further corrects colour imbalance.

- Uses the 3rd and 97th percentiles of each colour channel.
- Adjusts channel intensities to improve the overall colour distribution.
- Applies different correction weights to red, green and blue channels.
- Reduces the influence of extreme pixel values during intensity adjustment.

### 3. LAB-Based Residual U-Net CNN

The final stage uses a deep learning model to refine the processed image.

- Converts the image into CIELAB colour space.
- Uses generated LAB-based pseudo-targets for model training.
- Processes image features through an encoder-decoder U-Net architecture.
- Uses skip connections to retain spatial information and image details.
- Predicts residual corrections instead of generating an entirely new image.
- Combines the predicted residual with the input image to produce the enhanced output.

The CNN uses a composite loss function that combines reconstruction, structural similarity, smoothness, image-quality-related and sharpness-related terms.

### Overall Workflow

```mermaid
flowchart TD
    A["Input Underwater Image"] --> B["UWBal"]
    B --> C["Percentile-Based White Balancing"]
    C --> D["LAB Conversion and Normalisation"]
    D --> E["Residual U-Net CNN"]
    E --> F["Enhanced Underwater Image"]
    F --> G["Image Quality Evaluation"]
    G --> H["UCIQE"]
    G --> I["UIQM"]
    G --> J["PSNR"]
    G --> K["SSIM"]
```

**Note:** The evaluation metrics are calculated after enhancement. They do not automatically control the enhancement parameters during inference. The implemented pipeline is primarily feedforward.

---

## Dataset

The project uses the **U45 Underwater Image Dataset**, containing 45 real underwater images.

The dataset includes three categories:

| Category | Number of Images |
|---|---:|
| Green Water | 15 |
| Blue Water | 15 |
| Hazy Water | 15 |
| **Total** | **45** |

The dataset is divided into:

- Training set: 20 images
- Testing set: 25 images

A fixed random seed of 42 is used for the category-wise split.

Since the dataset does not contain corresponding clean reference images, the project generates pseudo-targets using controlled LAB-based image-processing operations. These pseudo-targets are used to train the CNN.

The training images are resized to 256 × 256 pixels, and horizontal flipping is used for data augmentation.

**Dataset note:** The U45 dataset is not included in this repository. You will need to obtain it separately and configure its location in the notebook.

---

## CNN Training

The project uses a compact residual U-Net CNN operating in normalised LAB colour space.

The architecture consists of:

- **Encoder:** Three convolutional stages with 32, 64 and 128 filters.
- **Bottleneck:** A deeper feature-processing stage with 256 filters.
- **Decoder:** Bilinear upsampling with skip connections.
- **Output:** A residual correction predicted through a 1 × 1 convolution.

The model contains approximately 1.95 million parameters.

### Training Configuration

| Parameter | Value |
|---|---|
| Optimiser | Adam |
| Initial Learning Rate | 0.001 |
| Batch Size | 4 |
| Maximum Epochs | 120 |
| Input Size | 256 × 256 |
| Data Augmentation | Horizontal Flipping |
| Validation Split | 15% |
| Random Seed | 42 |
| Loss Function | Composite UCIQE-guided Loss |

The training process uses learning-rate reduction, early stopping and model checkpointing to monitor validation performance and save the best model weights.

In the reported experiment, the best validation performance was reached at approximately epoch 58. Training stopped at epoch 78, and the best weights were restored.

---

## Results and Visualisations

The project generates visual comparisons, training graphs and quantitative evaluation results.

The following examples demonstrate how the system handles different underwater conditions.

### 1. Underwater Image Comparisons

#### Green Water Enhancement

This comparison demonstrates the enhancement of an underwater image affected by a green or cyan colour cast.

![Green Water Comparison](results/green_water_comparison.png)

#### Blue Water Enhancement

This comparison demonstrates the enhancement of a blue-dominant underwater image, where red wavelengths have been significantly attenuated.

![Blue Water Comparison](results/blue_water_comparison.png)

#### Hazy Water Enhancement

This comparison demonstrates the enhancement of an underwater image affected by haze and reduced visibility.

![Hazy Water Comparison](results/hazy_water_comparison.png)

### 2. CNN Training Curve

The training curve shows the variation in training and validation loss during model training.

![Training Curve](results/training_curve.png)

### 3. Average Evaluation Graphs

The following graphs show the average evaluation scores obtained during experimentation.

#### Average UCIQE

![Average UCIQE](results/average_UCIQE.png)

#### Average UIQM

![Average UIQM](results/average_UIQM.png)

#### Average PSNR

![Average PSNR](results/average_PSNR.png)

#### Average SSIM

![Average SSIM](results/average_SSIM.png)

---

## Performance Evaluation

The enhanced images are evaluated using four image-quality metrics.

| Metric | Description |
|---|---|
| **UCIQE** | Evaluates underwater colour, saturation and contrast characteristics. |
| **UIQM** | Measures overall underwater image quality using colourfulness, sharpness and contrast. |
| **PSNR** | Measures pixel-level similarity between two images. |
| **SSIM** | Measures structural similarity between images. |

### Overall Results

The framework compares three versions of each test image:

1. Original image
2. Classical enhancement using UWBal and percentile-based white balancing
3. CNN-based enhancement using the residual U-Net

The reported overall results are:

| Metric | Original | Classical Enhancement | CNN Enhancement |
|---|---:|---:|---:|
| UCIQE | 0.548 | 0.650 | **0.690** |
| UIQM | 0.764 | 0.940 | **0.961** |
| PSNR (dB) | — | 18.76 | **19.85** |
| SSIM | — | **0.786** | 0.727 |

The CNN-based approach achieved the highest overall UCIQE and UIQM scores in the reported experiment.

However, classical enhancement achieved a higher SSIM score. This shows that the CNN does not necessarily improve every metric for every image.

**Metric interpretation:** UCIQE and UIQM are no-reference underwater image-quality metrics. PSNR and SSIM are calculated against the original input image because clean reference images are unavailable. Therefore, PSNR and SSIM indicate similarity to the original image rather than comparison with a perfect enhanced reference.

The complete image-wise and summary evaluation tables are available in the `evaluation/` directory.

---

## Interactive Demonstration

The project also includes a Gradio-based interface for testing the enhancement system on underwater images.

The interface supports:

- Uploading an underwater image.
- Viewing the enhanced image.
- Comparing intermediate and final enhancement outputs.
- Adjusting CNN residual strength.
- Adjusting blending strength.
- Controlling post-processing intensity.
- Using a chroma guard option to limit extreme colour values.

The interactive interface requires a compatible trained CNN model.

---

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| TensorFlow / Keras | CNN development, training and inference |
| OpenCV | Image processing and colour conversion |
| NumPy | Numerical and array operations |
| Pandas | Data handling and evaluation tables |
| Matplotlib | Graphs and visualisation |
| scikit-image | Image-processing and evaluation utilities |
| Gradio | Interactive demonstration |
| Google Colab | Notebook development and model training |
| VS Code | Local development and code editing |

---

## Project Structure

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

---

## Getting Started

### Requirements

- Python 3.x
- Google Colab or a local Python environment
- U45 underwater image dataset
- Required Python libraries listed in `requirements.txt`

### 1. Clone the Repository

```bash
git clone https://github.com/<your-username>/Underwater-Image-Enhancement-Using-Deep-Learning.git
```

### 2. Navigate to the Project Directory

```bash
cd Underwater-Image-Enhancement-Using-Deep-Learning
```

### 3. Create a Virtual Environment (Optional)

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Open the Notebook

Open `Underwater_Image_Enhancement.ipynb` using Google Colab or Jupyter Notebook.

Google Colab is recommended because the notebook was developed using a Colab-based workflow.

### 6. Configure the Dataset

Obtain the U45 dataset and update the dataset directory in the notebook to point to the location of the extracted images.

If using Google Colab, mount Google Drive if required by the notebook.

### 7. Run the Notebook

Execute the notebook cells in order to:

1. Install and import dependencies.
2. Load the dataset.
3. Apply adaptive preprocessing.
4. Generate pseudo-targets.
5. Build and train the CNN.
6. Generate enhanced images.
7. Calculate evaluation metrics.
8. Save comparison images, graphs and CSV files.
9. Launch the Gradio demonstration.

**Important:** The trained `.keras` model is not included in this repository. Run the training section before executing the model-loading, CNN inference and Gradio sections, unless you already have a compatible trained model.

---

## Limitations

- The U45 dataset contains only 45 images, limiting the diversity of training data.
- Clean reference images are unavailable, so the CNN is trained using generated pseudo-targets.
- Some images may retain blue, green or warm colour casts after enhancement.
- CNN refinement may not improve every image or every evaluation metric.
- Enhancement performance can vary depending on lighting, colour distribution, haze and visibility conditions.
- Further testing on larger and more diverse datasets is required to assess generalisation.

---

## Future Improvements

Some possible improvements include:

- Training on larger and more diverse underwater datasets.
- Using paired underwater images with clean reference images.
- Improving adaptive parameter selection for different underwater conditions.
- Exploring attention mechanisms and multi-scale CNN architectures.
- Improving haze removal and low-visibility enhancement.
- Optimising the model for real-time underwater image processing.
- Evaluating the framework on additional datasets and through human visual assessment.

---

## Conclusion

This project combines adaptive image-processing techniques and deep learning to enhance underwater images affected by colour distortion, low contrast, poor brightness and haze.

By integrating UWBal, percentile-based white balancing and a LAB-based residual U-Net CNN, the system provides a multi-stage approach to underwater image enhancement.

The project also includes quantitative evaluation, visual comparisons, training analysis and an interactive Gradio demonstration.

The overall goal is to make underwater images clearer, more balanced and more useful for visual inspection and computer vision applications.

---
