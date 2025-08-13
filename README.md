# Overcoming Concept Drift and Catastrophic Forgetting in Behavioral Malware Detection

This repository contains the code and resources for the research paper, "Overcoming Concept Drift and Catastrophic Forgetting: Designing and Evaluating Deep Learning Architectures for Behavioral Malware Detection using Sysmon Data".

## Abstract

The ever-evolving nature of malware poses a significant challenge to traditional signature-based detection methods. Behavioral-based detection, particularly using deep learning, has shown promise in identifying novel threats. However, deep learning models are susceptible to "concept drift" (where the statistical properties of the data change over time) and "catastrophic forgetting" (where a model forgets previously learned patterns when trained on new data). This research investigates various deep learning architectures and incremental learning strategies to address these challenges in the context of malware detection using System Monitor (Sysmon) data.

## Repository Structure

```
.
├── datasets/
│   ├── LMD-202 Normal.csv
│   ├── LMD-2023EoRS.csv
│   ├── LMD-EoHT.csv
│   └── normal.csv
├── models/
│   ├── V1_CNN_Only.keras
│   ├── V2_Parallel_BiLSTM_Attention.keras
│   ├── V3_Single_BiLSTM_Attention.keras
│   └── V4_Parallel_BiLSTM_No_Attention.keras
├── src/
│   ├── data_preprocessing.py
│   ├── models.py
│   ├── train.py
│   ├── incremental_learning.py
│   └── evaluate.py
├── .gitignore
├── main.py
├── README.md
└── requirements.txt
```
Due to file size limitations, the datasets and trained models are hosted on Google Drive: [**Download here**](https://drive.google.com/drive/folders/1VEYUcpSAHM_wTjDszcKznJSUb2hlCQOX?usp=drive_link)

## Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/your-username/your-repository-name.git
cd your-repository-name
```

### 2. Create a Virtual Environment and Install Dependencies

It is highly recommended to use a virtual environment to manage project dependencies.

```bash
python -m venv venv
source venv/bin/activate  # On Windows, use `venv\Scripts\activate`
pip install -r requirements.txt
```

### 3. Dataset Configuration

This project uses the public "Lateral Movement Dataset" (LMD) and a private custom dataset. The code is configured to read data from the existing `datasets/` directory in the project root.

Your current `datasets` directory structure is recognized:
```
datasets/
├── LMD-202 Normal.csv
├── LMD-2023EoRS.csv
├── LMD-EoHT.csv
└── normal.csv
```

The scripts map these files to the experimental datasets as follows:
*   **Initial Training (D1):** `LMD-202 Normal.csv` and `LMD-EoHT.csv`.
*   **Incremental Learning (D2):** `LMD-2023EoRS.csv` and `normal.csv` (as the custom normal data).

No further data movement is required.

**Note on the Custom Dataset:** The `normal.csv` file is treated as the private normal dataset for the D2 (incremental learning) phase. The `--use_custom_dataset` flag in `main.py` is enabled by default to use this file alongside `LMD-2023EoRS.csv`.

## Running the Experiments

The `main.py` script is the central entry point for all experiments. It uses command-line arguments to control the workflow.

### Initial Training

To train a model on the initial dataset (D1: LMD-Normal + LMD-EoHT), use the `train` mode.

```bash
python main.py --mode train --model V1
```

*   `--model`: Choose from `V1`, `V2`, `V3`, or `V4`.

This will:
1.  Preprocess the D1 dataset.
2.  Build the specified model architecture.
3.  Train the model.
4.  Save the trained model and tokenizer to the `models/` directory.
5.  Evaluate the model on the D1 test set and save the results to the `results/` directory.

### Incremental Learning

To perform incremental learning (fine-tuning or rehearsal) on a pre-trained model, use the `finetune` or `rehearsal` mode.

**Fine-Tuning:**

```bash
python main.py --mode finetune --model V2 --initial_model_path models/V2_initial.h5
```

**Rehearsal:**

```bash
python main.py --mode rehearsal --model V2 --initial_model_path models/V2_initial.h5
```

*   `--initial_model_path`: Path to the initially trained model.

These commands will:
1.  Load the pre-trained model.
2.  Preprocess the new dataset (D2: Custom_Normal + LMD-EORS).
3.  Apply the selected incremental learning strategy.
4.  Evaluate the updated model on both the D1 and D2 test sets to measure performance and catastrophic forgetting.

### Evaluation

To evaluate a trained model on a specific dataset, use the `evaluate` mode.

```bash
python main.py --mode evaluate --model_path models/V2_finetuned.h5 --data_path datasets/LMD-2023EoRS.csv
```

## Implemented Model Architectures

*   **V1:** CNN-Only
*   **V2:** CNN + 2 Bi-LSTM layers + Attention
*   **V3:** CNN + 1 Bi-LSTM layer + Attention
*   **V4:** CNN + Parallel Bi-LSTM layers (No Attention)

## Citation

If you use this code or the accompanying research paper in your work, please cite:

```
[Your Citation Here]
```
