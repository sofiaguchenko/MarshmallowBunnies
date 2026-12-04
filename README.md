# 📚 Judging a Book by Its Cover

### Genre Bias & Visual Stereotypes in AI

**Team:** Marshmallow Bunnies  
**Course:** Visualization for AI  
**University:** JKU Linz

## Project Overview

Can AI recognize a book's genre from its cover, or does it rely on visual stereotypes?

We investigate how **CLIP** classifies book genres based on cover images. Our goal is to understand whether the model recognizes meaningful visual cues or relies on shortcuts such as colors, typography, and common design patterns.

Rather than focusing only on classification accuracy, we use visualizations to explore systematic errors, biases, and prediction behavior.

The project consists of two complementary phases:

- **Phase I — How does the model behave?** Investigating CLIP's predictions, classification errors, visual stereotypes, prompt sensitivity, and confidence.
- **Phase II — What did the model learn?** Exploring internal representations, genre separability, and the relationship between learned features and classification behavior.

In each phase, one pair conducts the analysis with Generative AI assistance, while the other follows the human-only track. The pairs switch roles between the two phases.

## Team

| Student              | Student ID |
| -------------------- | ---------- |
| Daryna Vorona        | k12148163  |
| Vladyslav Kravchenko | k12148132  |
| Sofiia Guchenko      | k12148479  |
| Milana Koval         | k12148486  |

## Model & Dataset

|                                | Details                                                                                               |
| ------------------------------ | ----------------------------------------------------------------------------------------------------- |
| **Model**                      | [CLIP ViT-B/32](https://huggingface.co/openai/clip-vit-base-patch32) (`openai/clip-vit-base-patch32`) |
| **Task**                       | Zero-shot image classification                                                                        |
| **Dataset**                    | BookCover30                                                                                           |
| **Subset**                     | 3,000 book covers across 6 genres                                                                     |
| **Additional Phase II subset** | 3,000 book covers across all 30 genres (AI-aided pair)                                                |

CLIP compares image representations with text descriptions of genres to predict the most likely category without additional model training.

## Phase I — Model Behavior

### Research Questions

- Which genres does CLIP confuse most frequently?
- Do visual characteristics such as brightness, colors, or faces influence predictions?
- How does changing the text prompt affect classification?
- How confident is CLIP when making incorrect predictions?

### Methodology

We treat CLIP as a black-box model and investigate its predictions through:

- **Genre Analysis:** Comparing classification accuracy and identifying common genre confusions.
- **Visual Features:** Exploring relationships between cover characteristics and predictions.
- **Prompt Sensitivity:** Comparing neutral and descriptive text prompts.
- **Confidence Analysis:** Investigating prediction confidence and high-confidence errors.
- **Interactive Exploration:** Using a Streamlit dashboard to examine individual predictions and patterns.

Our goal is to understand model behavior beyond aggregate performance metrics.

### Key findings from AI-aided pair

Using neutral prompts, CLIP achieved **62.3% accuracy**. Changing to descriptive prompts reduced accuracy to **52.3%** and changed approximately **40% of predictions**.

We also observed associations between visual features and classification errors, as well as incorrect predictions with high confidence.

For the complete analysis, figures, and conclusions, see the research report.

### Key findings from human-only pair

The human-only notebook evaluates CLIP locally on the BookCover30 subset.

The main results from the local run were:

- neutral prompt accuracy: 0.3247 (**32.47%**)
- descriptive prompt accuracy: 0.3342 (**33.42%**)
- prediction changes between prompt styles: 2613 examples

This means that prompt wording has a strong impact on model behavior: many examples changed prediction when the text prompt was reformulated. At the same time, the difference in overall accuracy between the two prompt styles is modest, which suggests that prompt engineering alone does not guarantee a large gain in performance.

The confusion patterns remain consistent with the broader project goal: visually similar genres are still difficult to distinguish and prompt wording can shift the model toward different genre interpretations.

## Phase II — Representation Analysis

### Research Questions

- How are book genres organized in CLIP's learned image representation space?
- How does genre separability evolve across the vision encoder layers?
- How are systematic classification errors related to internal representations?
- To what extent do cover text and visual stereotypes influence CLIP's predictions?
- Which image regions and semantic features contribute to classification decisions?

### Methodology

We extend the black-box analysis from Phase I by investigating CLIP's internal representations through:

- **Representation Space Analysis:** Exploring image embeddings using dimensionality reduction, cosine similarity, and hierarchical clustering.
- **Layer-wise Analysis:** Investigating how genre-related representations and separability evolve across transformer layers.
- **Systematic Error Analysis:** Connecting classification errors with the geometry of learned representations.
- **Visual and Textual Feature Analysis:** Investigating visual stereotypes and reliance on cover text through OCR-based masking and prompt comparisons.
- **Model Interpretability:** Exploring semantic concepts, patch-level saliency, and embedding neighborhoods.
- **Interactive Exploration:** Using visualizations and a Streamlit dashboard to investigate internal representations and classification behavior.

Our goal is to connect the observable behavior of CLIP with its internal representations and better understand the limitations of its learned visual features.

### Key findings from human-only pair

- Book genres exhibit partial separation in the embedding space, but substantial overlap remains.
- Genre separability generally improves across the 12 transformer layers, particularly in the later layers.
- Both History–Biography and Romance–Thriller classification errors are associated with reduced similarity to the true genre.
- The final visual projection affects these two confusion patterns differently.
- Genre centroid similarity is strongly associated with systematic classification confusion.

These findings connect the classification behavior observed in Phase I with the geometry of CLIP's internal representations, without establishing causal relationships.

### Key findings from AI-aided pair

The experiments extend the original six-genre benchmark with an additional balanced sample covering all 30 BookCover30 genres.

On the six-genre benchmark, OCR-based text masking reduced neutral-prompt accuracy from **61.10% to 53.73%**. Prompt ensembling reduced the masking-related accuracy drop from 7.37 to 3.50 percentage points.

These results suggest that cover text contributes to CLIP's classification behavior and that prompt ensembling can improve robustness to text masking.

## Analysis notebooks and reports

### Phase I — Model Behavior

- [AI-aided pair notebook](notebooks/phase1-ai-aided-pair.ipynb) — AI-assisted analysis.
- [Human-only pair notebook](notebooks/phase1-human-only.ipynb) — local CLIP evaluation and prompt comparison.
- [Research report](reports/Report_phase1-ai-aided-pair.md) — complete report for the AI-assisted run.
- [Phase I progress report](notebooks/phase1-progress-report.ipynb) — **Start Here:** The unified Phase I progress update combining AI and human-only insights.
- [Figures](reports/phase1_figures/)
- [Interactive dashboard](dashboard/dashboard.py)

### Phase II — Model Representations

**Human-only pair:**

- [Analysis notebook](notebooks/phase2-human-only-pair.ipynb) — representation geometry, layer-wise analysis, and systematic classification errors.
- [Research report](reports/Report_phase2-human-only-pair.md) — methodology, results, visualizations, and conclusions.
- [Figures](reports/phase2_figures/)

**AI-aided pair:**

- [Notebook 01 — Visual and OCR Features](phase2-ai-assisted/notebooks/01_visual_and_ocr_features.ipynb)
- [Notebook 02 — Prompt Ladder Evaluation](phase2-ai-assisted/notebooks/02_prompt_ladder_eval.ipynb)
- [Notebook 03 — Stereotype Analysis](phase2-ai-assisted/notebooks/03_stereotype_analysis.ipynb)
- [Notebook 04 — Model Internals and Saliency](phase2-ai-assisted/notebooks/04_model_internals_and_salience.ipynb)
- [Outputs and figures](phase2-ai-assisted/outputs/)
- [Interactive dashboard](phase2-ai-assisted/app/streamlit_app.py)

### Generative AI Documentation

- [Phase I AI interaction log](ai-interactions/phase1-ai-interactions.md)
- [Midpoint AI reflection](ai_reflection_midpoint.md)
- [Phase II AI interaction log](phase2-ai-assisted/ai-interactions/phase2-ai-interactions.md)

## Repository Structure

```text
MarshmallowBunnies/
├── ai-interactions/
├── dashboard/
├── data/
├── notebooks/
├── outputs/
├── reports/
│   ├── phase1_figures/
│   └── phase2_figures/
├── phase2-ai-assisted/
│   ├── ai-interactions/
│   ├── app/
│   ├── notebooks/
│   ├── outputs/
│   └── src/
├── ai_reflection_midpoint.md
├── README.md
├── requirements.txt
├── team-info.json
└── workload.json
```

## Quick setup

```bash
git clone https://github.com/sofiaguchenko/MarshmallowBunnies.git
cd MarshmallowBunnies
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Run Phase I Dashboard

```bash
python -m streamlit run dashboard/dashboard.py
```

### Run Phase II Dashboard

```bash
python -m streamlit run phase2-ai-assisted/app/streamlit_app.py
```

**Open the Jupyter Notebook:**

```bash
jupyter notebook
```

The Phase I dashboard uses saved predictions from `data/clip_predictions.csv`, so running CLIP again is not required.

The Phase II dashboard uses saved experimental results from `phase2-ai-assisted/outputs/` and additionally supports live model inference for interactive experiments.

**Dataset:** The original BookCover30 images are not included in the repository. To display individual book covers or reproduce the analysis, place the dataset in `archive/title30cat/224x224/` at the repository root, preserving the original filenames and directory structure.
