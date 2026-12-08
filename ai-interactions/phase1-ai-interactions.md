# AI Interaction Log — CLIP Book Cover Classification

**Project:** Judging a Book by Its Cover — Genre Bias & Visual Stereotypes in AI  
**Team:** Marshmallow Bunnies  
**Course:** Visualization for AI  
**AI Tool:** ChatGPT (OpenAI)  
**Scope:** AI-aided pair, Phase I

## 1. Overview

We used ChatGPT as an assistant during our investigation of CLIP's book genre classification behavior.

AI support was mainly used for planning experiments, implementing Python code, debugging, designing visualizations, and interpreting results.

We did not treat ChatGPT's suggestions as automatically correct. We executed the code ourselves, inspected the outputs, and decided which analyses were useful for our research questions.

This document summarizes important interactions and how they influenced our work. Prompt descriptions are summaries of the original requests rather than verbatim transcripts.

## 2. Research Planning and Dataset Preparation

**Prompt summary:** Help us design an interesting visual investigation using CLIP and a dataset of book covers.

**AI contribution:**

ChatGPT helped structure the project around the question of whether CLIP recognizes book genres through meaningful visual information or relies on common design stereotypes.

It suggested investigating classification errors, visual characteristics, prompt sensitivity, and confidence instead of reporting only overall accuracy.

**Our decisions:**

We selected the pretrained [CLIP ViT-B/32 model](https://huggingface.co/openai/clip-vit-base-patch32) (`openai/clip-vit-base-patch32`) from Hugging Face and a balanced subset of BookCover30 containing 3,000 covers from six genres.

We decided to investigate the model as a black box, using its inputs and outputs.

**Outcome:** A set of research questions and a reproducible experimental workflow in Jupyter Notebook.

## 3. CLIP Classification and Genre Analysis

**Prompt summary:** Help us implement zero-shot genre classification with CLIP and visualize the results.

**AI contribution:**

ChatGPT assisted with Python code for model inference, prediction processing, accuracy calculations, and visualizations of classification performance.

The analysis included genre-level accuracy and confusion patterns.

**Our decisions:**

We used the generated code as a starting point, ran the experiments locally, and examined the actual predictions before drawing conclusions.

**Outcome:**

With neutral genre prompts, CLIP achieved approximately **62.33% accuracy** on our selected dataset.

The results showed that some genres were easier to recognize than others, motivating further investigation of systematic errors.

## 4. Investigating Visual Characteristics

**Prompt summary:** Can we investigate whether visual characteristics of book covers influence CLIP's genre predictions?

**AI contribution:**

ChatGPT helped develop analyses of cover properties, including brightness and the presence of faces.

It also helped create visualizations comparing prediction patterns across groups of images.

**Our decisions:**

We focused on relationships that could be measured using our dataset and inspected the results rather than assuming that a visual feature caused a prediction.

**Outcome:**

We observed several interesting associations:

- Among History covers, those with detected faces were more frequently predicted as Biography (approximately 54.5%) than those without detected faces (approximately 23.3%).
- Darker Romance covers were more frequently predicted as Thriller (approximately 23.2% in the darkest group compared with 4.0% in the brightest group).

These observations suggest possible visual shortcuts, but they do not establish causation.

## 5. Prompt Sensitivity Experiment

**Prompt summary:** How can we test whether changing genre descriptions affects CLIP's classification results?

**AI contribution:**

ChatGPT helped implement a comparison between neutral genre prompts and more descriptive prompts.

It supported the calculation of accuracy differences, changed predictions, and visual comparisons between the two prompt strategies.

**Our decisions:**

We compared predictions for the same 3,000 images using both prompt sets, keeping the image dataset unchanged.

**Outcome:**

| Metric | Result |
|---|---|
| Neutral prompt accuracy | 62.33% |
| Descriptive prompt accuracy | 52.30% |
| Predictions changed | 1,199 / 3,000 |
| Percentage changed | 39.97% |

Descriptive prompts did not improve overall accuracy. They also increased the number of predictions assigned to History, from 486 to 1,168, including many incorrect predictions.

This became an important finding: CLIP's output depends strongly on how the candidate genres are described.

## 6. Confidence Analysis

**Prompt summary:** Help us investigate how confident CLIP is in its predictions, especially when it makes mistakes.

**AI contribution:**

ChatGPT helped structure an analysis of prediction confidence and suggested visualizing high-confidence classification errors.

**Our decisions:**

We investigated confidence alongside correctness rather than treating a high score as evidence that a prediction was correct.

We also kept confidence analysis connected to the earlier genre and prompt experiments.

**Outcome:**

We added confidence-focused visualizations and explored incorrect predictions with high model scores.

An important interpretation is that CLIP's relative similarity-based scores should not automatically be treated as calibrated probabilities of correctness.

## 7. Interactive Streamlit Dashboard

**Prompt summary:** Help us create an interactive dashboard to explore our saved CLIP predictions and investigate individual errors.

**AI contribution:**

ChatGPT helped develop a Streamlit dashboard with five main sections:

1. Model Overview
2. Genre Analysis
3. Error Explorer
4. Prompt Comparison Explorer
5. Confidence Analysis

The dashboard uses the saved results in `clip_predictions.csv`, allowing us to explore predictions without rerunning CLIP.

**Our decisions and modifications:**

We kept the dashboard as a separate Python file rather than embedding its implementation inside the notebook.

We also reorganized the repository into separate `dashboard/`, `data/`, and `notebooks/` directories.

After this change, the original relative CSV path needed to be updated. We modified the data-loading code to resolve the path relative to the project directory:

```python
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

@st.cache_data
def load_data():
    return pd.read_csv(BASE_DIR / "data" / "clip_predictions.csv")
```

**Outcome:**

The dashboard provides interactive exploration of genre predictions, errors, prompt changes, and confidence.

During development, we also examined individual covers whose predicted genres changed between prompt strategies. These examples helped connect aggregate statistics with actual model behavior.

## 8. Additional Analysis Following Midpoint Feedback

After receiving feedback from the instructor, we extended our Phase I analysis to provide more visual examples from the dataset, investigate hierarchical clustering of genre confusions, and improve the depth of our research report.

### 8.1 Hierarchical Clustering of Genre Confusions

**Prompt summary:** Help us apply hierarchical clustering to the existing confusion matrix and investigate whether reordering the genres reveals meaningful confusion patterns.

**AI contribution:**

ChatGPT suggested constructing a symmetric bidirectional confusion measure from the original row-normalized confusion matrix.

It helped implement:

- Calculation of mutual confusion rates.
- Conversion of confusion scores into dissimilarities.
- Average-linkage hierarchical clustering.
- Optimal leaf ordering.
- Dendrogram visualization.
- Verification that reordering preserves classification accuracy.

**Our decisions and verification:**

We reused the saved classification results instead of running CLIP inference again.

We executed the proposed code and inspected the resulting confusion scores, dendrogram, and genre ordering.

The clustered ordering was identical to the original ordering of the confusion matrix. Rather than modifying the method to produce a visually different matrix, we retained the actual result.

We also decided not to include two identical confusion matrices in the report. Instead, we added the dendrogram and explained why the original ordering remained unchanged.

**Outcome:**

Hierarchical clustering identified the two strongest mutual confusion patterns:

- History and Biographies & Memoirs: 20.3%.
- Romance and Mystery, Thriller & Suspense: 13.9%.

Classification accuracy remained unchanged at 62.33%.

This analysis provided additional quantitative support for the confusion patterns investigated in Phase II.

**Generated artifact:**

- `reports/phase1_figures/genre_confusion_dendrogram.png`

### 8.2 Visual Examples of Systematic Classification Errors

**Prompt summary:** Help us select and visualize actual book covers that illustrate the observed relationships between visual characteristics and classification errors.

**AI contribution:**

ChatGPT suggested selecting examples from predefined groups rather than manually choosing only covers that supported our hypotheses.

It helped implement two complementary visualizations:

- History covers with and without detected faces, comparing correct predictions with Biography predictions.
- Romance covers from the darkest and brightest brightness quartiles, comparing correct predictions with Thriller predictions.

The generated code included book titles, predicted genres, confidence scores, and relevant visual characteristics.

**Our decisions and verification:**

We verified that all 3,000 original book covers were locally available.

We repeated face detection and brightness measurements using the same methods as in the original experiments.

The resulting statistics matched our previous findings.

We used a fixed random seed (`random_state=42`) to select three examples from each of four predefined groups for both confusion patterns.

We inspected the resulting visualizations and included both supporting examples and counterexamples in the research report.

**Outcome:**

We produced 24 visual examples illustrating the two systematic confusion patterns.

An important observation was that the cover of *Lawrence of Arabia* contained a prominent portrait despite being assigned to the no-face-detected group.

We also observed correctly classified dark Romance covers and bright Romance covers incorrectly classified as Thriller.

These examples helped us recognize limitations of the feature extraction methods and avoid interpreting individual visual characteristics as deterministic explanations of CLIP's predictions.

**Generated artifacts:**

- `reports/phase1_figures/history_face_examples.png`
- `reports/phase1_figures/romance_brightness_examples.png`

### 8.3 Additional Prompt Sensitivity Analysis

**Prompt summary:** Help us investigate individual predictions that were corrected or became incorrect after changing from neutral to descriptive prompts.

**AI contribution:**

ChatGPT helped implement a genre-level comparison of corrected predictions and newly introduced errors.

It also generated visualization code for displaying book covers together with their true labels and predictions under both prompt strategies.

**Our decisions and verification:**

We reused the saved predictions from the original experiments.

We confirmed that descriptive prompts corrected 274 predictions but introduced 575 new errors.

We selected six examples from each outcome group using a fixed random seed.

We inspected the actual covers and interpreted prediction changes in relation to their visual characteristics, titles, and potential genre overlap.

**Outcome:**

The additional analysis showed that descriptive prompts improved classification performance for History and Science Fiction & Fantasy but reduced performance for the remaining four genres.

The visual examples also highlighted books with characteristics associated with multiple genres, such as *I Am Helen Keller*, which changed from Children's Books to Biography.

This helped us understand that prompt sensitivity may reflect both changes in model predictions and ambiguity between genre categories.

**Generated artifact:**

- `reports/phase1_figures/prompt_sensitivity_examples.png`

### 8.4 Visual Inspection of High-Confidence Errors

**Prompt summary:** Help us investigate and visualize classification errors with confidence scores of at least 95%.

**AI contribution:**

ChatGPT helped implement the selection of high-confidence errors, summarize their distribution across genres, and create a visualization containing the corresponding book covers.

**Our decisions and verification:**

We verified that the selected subset contained exactly 15 incorrect predictions.

Instead of selecting only a few examples, we decided to visualize all 15 cases, ordered by decreasing confidence.

We inspected their titles, visual characteristics, dataset labels, and predicted genres.

We treated possible annotation ambiguities as observations requiring further investigation rather than confirmed dataset errors.

**Outcome:**

High-confidence errors occurred across all six investigated genres.

Biographies & Memoirs accounted for six cases, with Biography-to-Thriller being the most frequent directional confusion pattern in this subset.

The highest confidence among incorrect predictions was approximately 98.89%.

The analysis revealed potential relationships with cover text, visual stereotypes, and overlapping genre characteristics, while demonstrating that high confidence does not guarantee agreement with the dataset label.

**Generated artifact:**

- `reports/phase1_figures/high_confidence_errors.png`

### 8.5 Research Report Improvement

**Prompt summary:** Help us extend the Phase I research report using the additional experimental results and the instructor's feedback.

**AI contribution:**

ChatGPT assisted with organizing the report, integrating visualizations, calculating additional descriptive metrics, and formulating interpretations of the experimental findings.

The report was extended with:

- Hierarchical clustering results.
- Directional and bidirectional genre confusion rates.
- Visual examples and counterexamples.
- More detailed analysis of face presence and brightness.
- Genre-level comparison of corrected predictions and new errors.
- Precision and recall analysis for History predictions.
- Confidence threshold and coverage analysis.
- Expanded methodological limitations.

**Our decisions and verification:**

We retained the original research questions and report structure.

We provided the actual notebook outputs and visualizations as the basis for the additional analysis.

We reviewed the proposed report content and retained interpretations consistent with the observed experimental results.

We also kept the distinction between statistical associations, qualitative observations, and causal explanations.

**Outcome:**

The updated report provides a more detailed investigation of CLIP's classification behavior and directly addresses the instructor's feedback concerning visual examples and hierarchical clustering.

The additional findings also establish a clearer connection between the black-box investigation in Phase I and the representation analysis in Phase II.

**Related artifact:**

- `reports/Report_phase1-ai-aided-pair.md`

## 9. Debugging and Limitations of AI Assistance

ChatGPT was useful for quickly proposing code and explaining possible approaches, but its outputs still required verification.

Important limitations we encountered included:

- **Code integration:** Suggested code had to be adapted to the existing notebook and data structure.
- **File paths:** Moving the dashboard and CSV into separate directories required correcting the data-loading path.
- **Interpretation:** Statistical associations between visual features and predictions could not automatically be interpreted as causal relationships.
- **Prompt sensitivity:** More detailed text prompts did not necessarily produce better classification results.
- **Reproducibility:** The dashboard depends on saved predictions, while displaying original book covers requires access to the image dataset.

- **Package compatibility:** During the additional analysis, importing Seaborn caused an error because its installed version attempted to use a Matplotlib function that was no longer available. ChatGPT suggested updating Seaborn and restarting the notebook kernel. The subsequent analysis was executed using the saved predictions, avoiding unnecessary CLIP inference.

- **Unexpected experimental results:** Hierarchical clustering returned the same genre ordering as the original confusion matrix. This demonstrated that an additional analytical method does not necessarily produce a visually different result.

- **Feature extraction limitations:** Visual inspection revealed examples where automatic face detection missed prominent portraits. Quantitative feature measurements therefore required qualitative verification.

- **Example selection:** Manually selecting only examples that support an initial hypothesis could introduce confirmation bias. We addressed this by defining groups in advance and using reproducible random sampling.

- **AI-assisted scientific writing:** Generated interpretations required review to ensure that statistical associations were not presented as causal explanations and that potential annotation ambiguities were not described as confirmed dataset errors.

These issues showed why generated code and explanations should be tested against real outputs.

## 10. Human Decisions and AI Influence


## 10. Human Decisions and AI Influence

| Activity | AI contribution | Human decision and verification |
|---|---|---|
| Research design | Suggested investigation directions | Selected research questions and scope |
| Classification | Assisted with implementation | Executed and validated experiments |
| Visual feature analysis | Suggested metrics and plots | Selected and interpreted relevant patterns |
| Prompt comparison | Helped implement comparison | Evaluated accuracy and prediction changes |
| Confidence analysis | Suggested analysis approach | Investigated errors and score interpretation |
| Dashboard | Assisted with Streamlit implementation | Organized files and adapted code |
| Debugging | Suggested fixes | Tested and applied changes |
| Hierarchical clustering | Suggested confusion-based dissimilarity and clustering implementation | Executed the analysis and retained the unchanged genre ordering |
| Systematic error examples | Suggested predefined groups and reproducible sampling | Inspected actual covers, supporting examples, and counterexamples |
| Additional prompt analysis | Assisted with genre-level outcome comparisons and visualization | Verified prediction counts and interpreted individual cases |
| High-confidence errors | Generated selection and visualization code | Verified and inspected all 15 cases |
| Research report | Assisted with organization, calculations, and scientific writing | Selected supported findings and reviewed interpretations |
| Midpoint feedback | Suggested possible implementation steps | Determined the scope of improvements and evaluated the final results |


## 11. Main Takeaways

Our experience showed that ChatGPT can support visual AI research by speeding up coding, debugging, exploration, and documentation.

However, its main value was not simply generating code. It helped us move from initial observations to more focused questions, such as why certain visual characteristics correlate with genre predictions and why descriptive prompts change the results.

The additional work following the midpoint feedback demonstrated how AI assistance can also support the refinement of an existing research project rather than only its initial development.

In particular, combining quantitative analysis with actual examples from the dataset helped us identify counterexamples, methodological limitations, and potential genre ambiguities.

We also learned that unexpected results should not be treated as failures. For example, hierarchical clustering preserved the original confusion matrix ordering, while visual inspection revealed limitations of our automatic face detection method.

AI assistance was useful for proposing analytical techniques and generating implementation code, but these suggestions still required execution, verification, and critical interpretation.

We remained responsible for executing experiments, checking the outputs, selecting meaningful findings, and interpreting limitations.

We used ChatGPT as a research assistant, not as a replacement for our own analysis and decisions.

## Related Documents

- [Phase I AI-aided notebook](../notebooks/phase1-ai-aided-pair.ipynb)
- [Phase I research report](../reports/Report_phase1-ai-aided-pair.md)
- [Phase I visualizations](../reports/phase1_figures/)
- [Midpoint GenAI reflection](../ai_reflection_midpoint.md)
