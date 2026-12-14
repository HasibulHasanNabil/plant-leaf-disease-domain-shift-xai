# 🌿 Plant Leaf Disease Classification: Cross-Dataset Generalization, Explainable AI (Grad-CAM) & Quantization Trade-Offs

An end-to-end deep learning investigation evaluating **accuracy, efficiency, domain shift, explanation faithfulness, and quantization trade-offs** across lightweight and heavyweight convolutional neural network (CNN) architectures for plant leaf disease recognition.

---

## 📌 Key Highlights & Contributions

* **15-Class Benchmark & Efficiency Trade-Offs:** Evaluated **EfficientNet-B0**, **MobileNetV2**, and **ResNet50** on a clean 15-class **PlantVillage** subset, comparing classification accuracy, macro F1, parameter count, model size, and inference latency.
* **Ablation Study on Imbalance & Regularization:** Tested single-stage training against two-stage fine-tuning with class weighting and label smoothing ($\epsilon = 0.05$) on **EfficientNet-B0**.
* **Zero-Shot Cross-Dataset Evaluation (Domain Shift):** Evaluated trained models zero-shot on **PlantDoc** ($7,735$ scanned images; $n = 2,487$ matched field samples) to quantify real-world field degradation.
* **Explainable AI (Grad-CAM) & Faithfulness Check:** Generated visual Grad-CAM heatmaps on both controlled leaf scans and real-world field images, and measured explanation faithfulness by masking the top-$25\%$ salient pixels (**$24.20\text{ pp}$** mean confidence drop: $89.33\% \rightarrow 65.13\%$).
* **Post-Training Quantization Analysis:** Compared **FP32** and **Dynamic INT8** (linear-layer) CPU footprint and latency on **EfficientNet-B0** ($15.64\text{ MB}$, $38.13\text{ ms/img}$ vs. $15.59\text{ MB}$, $38.29\text{ ms/img}$).

---

## 📊 Summary of Experimental Results

### 1. PlantVillage 15-Class Benchmark
| Model | Test Accuracy (%) | Macro F1 | Parameters | Model Size | Latency |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **EfficientNet-B0** | 99.39% | 0.9934 | 4.03M | 15.65 MB | — |
| **MobileNetV2** | 99.35% | 0.9933 | 2.24M | 8.79 MB | 6.17 ms/img |
| **ResNet50** | 99.64% | 0.9965 | — | — | — |

### 2. Ablation Study (`EfficientNet-B0`)
| Variant | Fine-Tuning Setup | Class Weights | Label Smoothing ($\epsilon$) | Test Accuracy (%) | Macro F1 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **A1** | Single-Stage | No | 0.00 | 99.29% | 0.9924 |
| **A2** | Two-Stage | Yes | 0.00 | 98.84% | 0.9892 |
| **A3** | Two-Stage | Yes | 0.05 | 99.39% | 0.9946 |

### 3. PlantDoc Zero-Shot Cross-Dataset Evaluation ($n = 2,487$)
| Model | Zero-Shot Accuracy (%) | Macro F1 |
| :--- | :---: | :---: |
| **EfficientNet-B0** | 20.14% | 0.1034 |
| **MobileNetV2** | 20.27% | 0.0963 |
| **ResNet50** | 26.78% | 0.1236 |

### 4. Grad-CAM Faithfulness & Dynamic INT8 Quantization (`EfficientNet-B0`)
* **Faithfulness ($n = 150$):** Original confidence **89.33%** $\rightarrow$ Top-25% Grad-CAM masked confidence **65.13%** (**24.20 pp** drop).
* **Quantization (CPU):** **FP32** (`15.64 MB`, `38.13 ms/img`) vs. **Dynamic INT8** (`15.59 MB`, `38.29 ms/img`).

---

## 📁 Repository Structure

```text
├── Leaf_.ipynb                      # End-to-end training, evaluation, XAI & quantization notebook
├── ablation_results.csv             # Ablation study metrics (A1, A2, A3)
├── model_comparison_results.csv     # Benchmark comparison across architectures
├── eda_class_distribution.png       # 15-class PlantVillage distribution chart
├── cm_efficientnet-b0.png           # Confusion matrix for EfficientNet-B0
├── cm_mobilenetv2.png               # Confusion matrix for MobileNetV2
├── cm_resnet50.png                  # Confusion matrix for ResNet50
├── gradcam_explanations.png         # Grad-CAM visualizations on PlantVillage
├── plantdoc_gradcam.png             # Grad-CAM field domain-shift examples on PlantDoc
├── xai_faithfulness_drop.png        # Confidence drop under top-25% Grad-CAM masking
└── README.md                        # Project overview and results summary
