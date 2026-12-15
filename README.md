# IDP Document Structuring with Graph Neural Networks

**Intelligent extraction and structuring of information from scanned administrative documents, using layout detection and graph neural networks**

![Python](https://img.shields.io/badge/Python-3.8%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-1.12-EE4C2C?logo=pytorch&logoColor=white)
![PyTorch Geometric](https://img.shields.io/badge/PyG-2.1-3C2179)
![PaddleOCR](https://img.shields.io/badge/OCR-PaddleOCR-0052CC)
![Detectron2](https://img.shields.io/badge/Layout-Detectron2-4B8BBE)

> Master's thesis project for the **Advanced Machine Learning and Multimedia Intelligence (MLAIM)** Master's program, FSDM Fès, carried out at **INDATACORE** (Casablanca).

---

## Table of Contents

- [Problem Statement](#problem-statement)
- [Contributions](#contributions)
- [Architecture](#architecture)
- [Methodology](#methodology)
- [Results](#results)
- [Experiments](#experiments)
- [Repository Structure](#repository-structure)
- [Installation and Usage](#installation-and-usage)
- [Limitations and Future Work](#limitations-and-future-work)
- [Author and Supervision](#author-and-supervision)

---

## Problem Statement

A conventional OCR engine produces "flat" text: it reads the words but loses their organization. Yet on an identity card or an invoice, **the meaning of a text depends on its position**. Two dates with the same format may refer to either a birth date or an expiration date.

This project models each document as a **spatial graph**: every text element is a node, connected to its neighbors. A GNN then classifies each node according to its semantic role, and the result is exported as **structured JSON**.

Main use case: the **Moroccan National Identity Card (CNI)**, with 7 classes:

`Prenom` · `Nom` · `Date_de_naissance` · `Date_d_expiration` · `CIN` · `Ville` · `Autre`

## Contributions

| Work                          | Description                                                                                        |
| ----------------------------- | -------------------------------------------------------------------------------------------------- |
| **Orientation correction**    | Straightening of images before OCR                                                                 |
| **OCR extraction**            | Text and coordinates via PaddleOCR (French / Arabic context)                                       |
| **Synthetic data generation** | 2,000 fictitious identities injected into templates, to compensate for the lack of public datasets |
| **Automatic annotation**      | Labeling by centroid distance, with class-specific tolerances                                      |
| **Augmented spatial graph**   | k nearest neighbors (k = 4) and directional relations: top, bottom, left, right                    |
| **OcrGNN model**              | Modular architecture: text embeddings, geometry, GNN encoder, BiLSTM                               |
| **Comparative study**         | GCN, GAT, GraphSAGE and GGNN                                                                       |
| **Layout detection**          | Faster R-CNN (Detectron2) fine-tuned on 4 classes: `text`, `table`, `logo`, `ID_Doc`               |
| **Inference**                 | JSON output and annotated image for visual inspection                                              |

## Architecture

```mermaid
flowchart LR
    A[Scanned document] --> B[Orientation<br/>correction]
    B --> C[PaddleOCR<br/>text + boxes]
    C --> D[Spatial graph<br/>k-NN + directions]
    D --> E[OcrGNN]
    E --> F[Structured JSON<br/>+ annotated image]
    B -. integration in progress .-> G[Detectron2<br/>layout]
    G -.-> C
```

### The OcrGNN Model

![OcrGNN model architecture](assets/figures/ocr_gnn_architecture.png)

1. **Node vectorization**: text embedding (dimension 256) and geometric features `(x, y, l, h)`.
2. **Contextual encoding**: 2 GNN layers (hidden dimension 128) propagate information between neighbors.
3. **Classification**: a BiLSTM followed by a linear layer predicts the class of each node.

## Methodology

### 1. Data Collection

Identity cards are sensitive documents and annotated datasets are very rare. A synthetic generation pipeline was therefore designed:

- erasing the original fields on the templates;
- inserting consistent fictitious identities (names, dates, CIN numbers, cities);
- slight position variations to improve robustness;
- automatic annotation based on the known positions of the fields.

### 2. Graph Construction

| Relation     | Role                               |
| ------------ | ---------------------------------- |
| k-NN (k = 4) | Global proximity between centroids |
| Top / Bottom | Vertical alignment                 |
| Left / Right | Horizontal alignment               |

![Transformation of a CNI into a graph](assets/figures/graph_visualization.png)

### 3. Training

| Hyperparameter        | Value |
| --------------------- | ----- |
| Epochs                | 100   |
| Batch size            | 4     |
| Learning rate         | 5e-5  |
| Weight decay          | 1e-5  |
| Classifier dropout    | 0.3   |
| Attention heads (GAT) | 8     |

## Results

### Comparison of GNN Architectures

| Architecture | Precision |  Recall |    F1-score | Convergence epoch |
| ------------ | --------: | ------: | ----------: | ----------------: |
| **GGNN**     |   100.00% | 100.00% | **100.00%** |                15 |
| GCN          |    99.97% |  99.97% |      99.97% |                12 |
| GraphSAGE    |    99.89% |  99.89% |      99.89% |                18 |
| GAT          |    99.82% |  99.82% |      99.82% |                15 |

> **Interpretation.** These scores are measured on synthetic data generated from templates, whose layout is highly regular. They do not predict performance on varied real-world documents.

**Key takeaway:** GGNN achieves the best score and GCN offers an excellent trade-off between simplicity and performance. The gap between the four models remains very small (less than 0.2 points).

### Learning Curves

|                           GGNN                           |                     GCN                      |
| :------------------------------------------------------: | :------------------------------------------: |
|      ![GGNN curves](assets/figures/curves_ggnn.png)      | ![GCN curves](assets/figures/curves_gcn.png) |
|                      **GraphSAGE**                       |                   **GAT**                    |
| ![GraphSAGE curves](assets/figures/curves_graphsage.png) | ![GAT curves](assets/figures/curves_gat.png) |

### Confusion Matrices

|                         GGNN                         |                   GCN                    |
| :--------------------------------------------------: | :--------------------------------------: |
|      ![GGNN matrix](assets/figures/cm_ggnn.png)      | ![GCN matrix](assets/figures/cm_gcn.png) |
|                    **GraphSAGE**                     |                 **GAT**                  |
| ![GraphSAGE matrix](assets/figures/cm_graphsage.png) | ![GAT matrix](assets/figures/cm_gat.png) |

### Layout Detection (Detectron2)

| Metric         |   Overall |  text | table |  logo | ID_Doc |
| -------------- | --------: | ----: | ----: | ----: | -----: |
| mAP@0.5        | **91.8%** | 94.2% | 87.1% | 92.3% |  93.7% |
| mAP@0.75       |     86.4% | 89.1% | 81.2% | 87.8% |  87.5% |
| mAP@[0.5:0.95] |     83.7% | 86.3% | 78.9% | 85.1% |  84.6% |

![Layout detection examples](assets/figures/layout_detection.png)

### Robustness on Degraded Documents

| Condition         | OCR precision | GNN F1-score |
| ----------------- | ------------: | -----------: |
| Standard quality  |         97.0% |         0.98 |
| 5° rotation       |         94.2% |         0.96 |
| Slight blur       |         92.5% |         0.95 |
| Low lighting      |         89.8% |         0.93 |
| Partial occlusion |         85.1% |         0.89 |

## Experiments

The `experiments/` folder contains exploratory directions, separate from the main pipeline:

| Script                      | Direction explored                                  |
| --------------------------- | --------------------------------------------------- |
| `camembert_gat_pipeline.py` | CamemBERT embeddings combined with a GAT            |
| `kge_transe_enrichment.py`  | Enrichment with knowledge graph embeddings (TransE) |
| `data_processing_zones.py`  | Zone-based data processing                          |

````

## Installation and Usage

```bash
git clone https://github.com/<your-username>/idp-document-structuring-gnn.git
cd idp-document-structuring-gnn

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -r requirements.txt
````

Inference example:

```bash
python src/pipeline/inference.py \
    --model_path chemin/vers/modele.pth \
    --input_image chemin/vers/carte.jpg \
    --output_image results/carte_annotee.jpg
```

Model weights and datasets are not included in this repository.

## Limitations and Future Work

**Current limitations**

- The automated Detectron2 → OCR → GNN integration is not finalized.
- The GNN must be validated on real and varied documents, with templates not seen during training.
- Classification quality depends on the quality of the OCR.

**Future work**

- [ ] Finalize the end-to-end pipeline
- [ ] Evaluate on real documents and unseen layouts
- [ ] Extend the approach to invoices and other administrative documents
- [ ] Strengthen multilingual support (Arabic / French)
- [ ] Optimize inference time for deployment
