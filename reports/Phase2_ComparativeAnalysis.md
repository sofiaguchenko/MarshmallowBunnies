# Phase II — Comparative Analysis and Final Research Findings

## Judging a Book by Its Cover

**Genre Bias & Visual Stereotypes in AI**

**Team:** Marshmallow Bunnies  
**Course:** Visualization for AI — JKU Linz  
**Model:** [CLIP ViT-B/32](https://huggingface.co/openai/clip-vit-base-patch32)  
**Dataset:** BookCover30

## 1. Research Objective

Phase I asked **how the model behaves**. We studied genre classification, systematic errors, associations with cover characteristics, prompt sensitivity, and prediction confidence. Phase II asks **what the model learned** and how its internal representations relate to these observations.

The two pairs followed complementary approaches. One investigated the organization and evolution of image representations; the other examined visual and textual signals, prompt prototypes, and spatial attribution. Together, these approaches allow us to examine both the geometry of the learned representation space and the relationship between particular input characteristics and model behavior.

This report synthesizes the completed analyses rather than introducing another independent experiment. It addresses five overarching questions:

1. How clearly are book genres represented in CLIP's embedding space, and how does this structure develop across layers?
2. How does representation geometry relate to systematic genre confusion?
3. How do visual characteristics and text on book covers relate to classification behavior?
4. How do prompt wording and confidence affect the interpretation and reliability of predictions?
5. What did the two research approaches contribute, and what did we learn from using Generative AI in different phases?

## 2. Contributions and Experimental Settings

### 2.1 Role allocation

| Pair   | Members                             | Phase I          | Phase II         |
| ------ | ----------------------------------- | ---------------- | ---------------- |
| Pair A | Milana Koval, Sofiia Guchenko       | AI-aided         | Human-only track |
| Pair B | Daryna Vorona, Vladyslav Kravchenko | Human-only track | AI-aided         |

The track labels identify the course assignments. The Phase II representation analysis reuses predictions produced during the AI-aided Phase I. This combined synthesis was prepared with ChatGPT assistance and does not constitute an independent human-only artifact. The contributions of the original experiments remain attributed to their respective pairs.

### 2.2 Experimental scope

| Aspect                   | Phase II — Human-only track                                                       | Phase II — AI-aided track                                                                                   |
| ------------------------ | --------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------- |
| Main objective           | Representation geometry and layer-wise evolution                                  | Visual/textual signals, prompt sensitivity and interpretability                                             |
| Shared benchmark         | 3,000 covers, six genres; 500 per genre                                           | 3,000 covers, six genres; sampled to match Phase I                                                          |
| Additional benchmark     | —                                                                                 | 3,000 test covers, 30 genres; 100 per genre                                                                 |
| Predictions              | Reuses original Phase I neutral predictions                                       | Recomputes predictions using four prompt levels, original and text-masked covers                            |
| Internal representations | Intermediate 768-D CLS vectors and final 512-D image embeddings                   | 512-D image/text embeddings and final-layer attention gradients                                             |
| Main methods             | PCA, centroid margins, hierarchical clustering, silhouette, layer-wise similarity | OCR masking, prompt ladder, visual attributes, text prototypes, concept projections, saliency, 10-NN purity |
| Main artifacts           | Notebook, research report, saved figures                                          | Four notebooks, reusable modules, cached Parquet outputs, figures, interactive dashboard                    |

Both approaches use the same pretrained CLIP architecture without additional training. The shared six-genre benchmark includes Romance, Mystery, Thriller & Suspense, Science Fiction & Fantasy, History, Biographies & Memoirs, and Children's Books.

The AI-aided pipeline reconstructs the six-genre sample using the Phase I sampling procedure (`random_state=42`). Exact filename-level equivalence between the two saved result tables is not independently established in this synthesis. Furthermore, the original neutral-prompt accuracy is 62.33%, while the new L2 neutral-prompt run reports 61.10%. This 1.23-percentage-point difference remains unresolved; it may reflect differences in the inference pipeline or sample alignment, but the available evidence does not identify its cause. We therefore preserve each run's own predictions and do not treat its error groups as interchangeable.

### 2.3 Complementary perspectives

The human-only track asks where genre structure appears, how it changes throughout the vision encoder, and how errors relate to image-image geometry. The AI-aided track asks which input modifications alter predictions and what image-text similarity, concept directions, and patch-level attribution reveal about those predictions.

These are different but compatible forms of evidence. Neither image-centroid similarity nor saliency alone is a complete explanation of CLIP's classification mechanism.

## 3. Genre Organization in the Learned Representation Space

### 3.1 Global structure and local neighborhoods

**Human-only track.** PCA of the normalized final image embeddings reveals partial genre separation alongside substantial overlap. The first two principal components explain only 8.48% of the total variance; 150 components are needed to explain 80%. Correct and incorrect predictions overlap in the projection, and the local error-rate visualization does not reveal a single isolated error region.

![Final image embeddings colored by genre](phase2_figures/final_pca.png)

![Local classification error rates in PCA space](phase2_figures/local_error_rate.png)

**AI-aided track.** The SVD projection places images and neutral genre-text prototypes in a common two-dimensional view. The accompanying 10-nearest-neighbor analysis measures local genre consistency directly in the original 512-dimensional space, before and after OCR-based text masking.

![Representation space and text prototypes](../phase2-ai-assisted/outputs/figures/fig8_representation_space_knn.png)

| Genre                        | Original 10-NN purity | Masked 10-NN purity | Reduction (pp) |
| ---------------------------- | --------------------: | ------------------: | -------------: |
| Biographies & Memoirs        |                35.30% |              27.04% |           8.26 |
| Children's Books             |                65.74% |              52.12% |          13.62 |
| History                      |                57.66% |              42.60% |          15.06 |
| Mystery, Thriller & Suspense |                52.66% |              48.40% |           4.26 |
| Romance                      |                61.70% |              51.90% |           9.80 |
| Science Fiction & Fantasy    |                58.40% |              48.84% |           9.56 |
| **Mean across six genres**   |            **55.24%** |          **45.15%** |      **10.09** |

The neighborhood results complement the PCA findings: genre information is present, but nearest neighbors frequently belong to different genres. Text masking reduces neighborhood purity for every genre, with the largest reduction for History. This suggests that text-containing regions contribute to local representation structure, although blurring can also change non-text visual information.

**Combined interpretation.** PCA provides a global exploratory view, while neighborhood purity examines local structure in the full representation space. Both support partial organization rather than clean genre clusters. The low variance captured by PCA also limits how much can be inferred from apparent visual overlap or proximity to projected text prototypes.

### 3.2 Development across the vision encoder

**Human-only track.** The analysis extracts the initial CLS token and intermediate CLS representations across all 12 transformer layers. The initial CLS token is identical for all images and is excluded from separability measurements.

![PCA at selected transformer layers](phase2_figures/layer_pca.png)

![Cosine-based silhouette scores across layers](phase2_figures/silhouette.png)

![Intra-class versus inter-class separation gap](phase2_figures/separation_gap.png)

| Measure                                 | Layer 1 | Layer 12 |
| --------------------------------------- | ------: | -------: |
| Mean cosine-based silhouette            | −0.0655 |  +0.0157 |
| Intra/inter-class cosine similarity gap | ≈0.0002 |   0.0367 |
| Variance explained by two PCs           |  41.95% |    6.44% |

Genre separability generally increases, but not monotonically: silhouette decreases at layer 8 and becomes positive only at layers 11 and 12. The final score remains close to zero. The largest absolute increase in the similarity gap occurs at the final transformer layer.

The AI-aided track complements this result by examining final projected embeddings and final-layer attention gradients. It does not independently measure separability across all layers. Therefore, the two analyses provide different views of the model rather than two replications of the same experiment.

**Combined interpretation.** Genre-related geometric structure becomes more pronounced in later layers, but this does not establish that early layers contain no genre information. Changes in global representation geometry and the limited variance explained by two-dimensional projections must be considered.

## 4. Connecting Representation Geometry to Systematic Errors

### 4.1 Genre similarity and confusion

Phase I identified History–Biography and Romance–Thriller as the strongest mutual confusion patterns in the six-genre experiment. The human-only track investigates whether these patterns are also reflected in learned image representations.

The final image centroids are calculated by averaging normalized embeddings for each ground-truth genre and normalizing the resulting means. Hierarchical clustering uses cosine distance, average linkage, and optimal leaf ordering.

![Hierarchical clustering of image-embedding genre centroids](phase2_figures/genre_dendrogram.png)

![Image-centroid similarity and directional classification confusion](phase2_figures/similarity_vs_confusion.png)

| Genre pair           | Image-centroid cosine similarity | Mean bidirectional confusion (Phase I) |
| -------------------- | -------------------------------: | -------------------------------------: |
| History – Biography  |                           0.9502 |                                  20.3% |
| Thriller – Biography |                           0.9407 |                                  12.5% |
| Romance – Thriller   |                           0.9355 |                                  13.9% |
| History – Romance    |                           0.8096 |                                   1.2% |

Across all 15 unique genre pairs, the descriptive association between image-centroid similarity and mutual confusion is strong: Pearson r = 0.8594 and Spearman rho = 0.7632.

![Relationship between centroid similarity and confusion](phase2_figures/genre_pair_correlation.png)

The association is not exact. For example, Thriller–Biography has greater centroid similarity than Romance–Thriller but lower mutual confusion. The hierarchy nevertheless groups History with Biography and Romance with Thriller under average linkage.

**AI-aided track.** The text-prototype cosine similarity matrix provides a complementary view of the relationships among the candidate labels rather than the images assigned to those labels.

![Neutral genre text-prototype similarities](../phase2-ai-assisted/outputs/figures/fig4_text_prototype_similarity.png)

**Combined interpretation.** The image centroids describe the organization of covers belonging to each genre; text prototypes describe the actual comparison targets in zero-shot classification. CLIP selects a genre by maximizing image-text similarity, not by finding the nearest image centroid. Both spaces are relevant, but their similarities are not equivalent and cannot be directly substituted for one another. A future joint analysis could compare image-centroid similarity, text-prototype similarity and directional confusion under a single prediction run.

### 4.2 Two systematic errors do not have identical geometric patterns

The human-only track computes leave-one-out source-centroid similarities and target-centroid similarities for correctly classified covers, systematic errors and other errors. The margin is target similarity minus source similarity.

| Confusion pattern                | Correct-group mean margin | Systematic-error mean margin | Change in source similarity | Change in target similarity |
| -------------------------------- | ------------------------: | ---------------------------: | --------------------------: | --------------------------: |
| History → Biography (127 errors) |                   −0.0487 |                      −0.0097 |                     −0.0365 |                     +0.0025 |
| Romance → Thriller (68 errors)   |                   −0.0547 |                      −0.0082 |                     −0.0239 |                     +0.0226 |

![Comparison of centroid similarity changes](phase2_figures/confusion_comparison.png)

History-to-Biography errors are characterized mainly by reduced alignment with History. Romance-to-Thriller errors combine reduced alignment with Romance and increased alignment with Thriller. The mean margins remain negative for both systematic-error groups, showing that a wrong zero-shot prediction does not necessarily imply greater similarity to the corresponding image centroid.

Only 38.58% of History-to-Biography errors and 38.24% of Romance-to-Thriller errors have positive margins. Other classification errors have even higher positive-margin rates (61.84% and 60.61%, respectively). Thus, the margin is associated with prediction correctness but is not specific to a particular predicted genre. The original report's rank tests support differences between groups descriptively; shared centroids limit their inferential interpretation.

### 4.3 The role of final representation transformations

Both confusion patterns exhibit lower source similarity and higher target similarity at layer 12. The human-only track reconstructs the post-LayerNorm and projected representations from the saved CLS vectors. Reconstruction matches the saved normalized embeddings in direction (minimum cosine similarity 0.99999976).

| Stage                     | History → Biography: source / target change | Romance → Thriller: source / target change |
| ------------------------- | ------------------------------------------- | ------------------------------------------ |
| Layer 12 CLS              | −0.0213 / +0.0131                           | −0.0221 / +0.0170                          |
| Post-LayerNorm            | −0.0277 / +0.0135                           | −0.0278 / +0.0218                          |
| Final projected embedding | −0.0365 / +0.0025                           | −0.0239 / +0.0226                          |

![Systematic errors across the final representation stages](phase2_figures/final_stages.png)

The learned visual projection modifies the two patterns differently. For History–Biography, the target-similarity increase is substantially reduced, while the source-similarity reduction becomes stronger. For Romance–Thriller, both components remain pronounced. This is a representation-level finding, not evidence that projection causes individual classification errors.

## 5. Visual Stereotypes, Cover Text and Semantic Concepts

### 5.1 From Phase I correlations to Phase II visual feature analysis

Phase I observed that History covers with detected faces were more frequently predicted as Biography (54.5% versus 23.3%), and that the darkest Romance quartile was more frequently predicted as Thriller than the brightest quartile (23.2% versus 4.0%).

The AI-aided Phase II track extends these observations by comparing visual attributes of false positives with other non-target covers under text-masked L2 predictions. It measures brightness, saturation, warm-hue ratio and detected face-area ratio on the original covers. The standardized mean shift uses the comparison group's standard deviation.

![Visual attribute shifts among false positives](../phase2-ai-assisted/outputs/figures/fig2_visual_stereotypes.png)

| Predicted genre  | Attribute                | False-positive mean | Other non-target mean | Standardized shift |
| ---------------- | ------------------------ | ------------------: | --------------------: | -----------------: |
| Thriller         | HSV brightness           |               0.484 |                 0.580 |              −0.52 |
| Biography        | Detected face-area ratio |               0.015 |                 0.004 |              +0.46 |
| Children's Books | HSV brightness           |               0.625 |                 0.533 |              +0.49 |
| Sci-Fi & Fantasy | Saturation               |               0.455 |                 0.376 |              +0.42 |
| History          | Saturation               |               0.335 |                 0.393 |              −0.31 |

The darkness and face-area associations are directionally consistent with Phase I, but are not exact replications: Phase II uses different feature definitions, different comparison groups and predictions from text-masked images. Phase I used mean grayscale brightness and a binary detected-face indicator. Phase II uses HSV value and detected face area. The Mann–Whitney tests in the AI-aided notebook are exploratory; the notebook does not document a multiple-comparison correction for the 24 feature–genre comparisons.

### 5.2 Semantic concept directions

The AI-aided track defines four concept axes as normalized differences between opposing text-prompt embeddings: dark versus bright, portrait versus scenery, illustrated versus photographic, and heavy typography versus minimal text.

![Genre text-prototype alignment with selected semantic axes](../phase2-ai-assisted/outputs/figures/fig5_latent_concept_alignment.png)

| Concept axis                           | Illustrative relative alignment                          |
| -------------------------------------- | -------------------------------------------------------- |
| Dark / ominous vs. bright / cheerful   | Thriller: +0.1282; Romance: +0.0329; Children's: −0.0302 |
| Portrait / face vs. object / scenery   | Biography: −0.0826; History: −0.1061; Thriller: −0.1685  |
| Illustrated / cartoon vs. photographic | Children's: −0.0239; Thriller: −0.1716                   |

Thriller is more aligned with the dark/ominous direction than Romance, and Biography is relatively more aligned with the portrait direction than History. These comparisons add semantic context to the observed visual associations. All three listed portrait-axis scores are negative; relative alignment should not be mistaken for a positive absolute association. These axes depend on chosen phrases and are not isolated, independently validated visual factors.

### 5.3 Visual examples and counterexamples

The human-only track selects covers nearest the 10th, 50th and 90th percentiles of the centroid-margin distribution in each prediction group. This produces 18 examples spanning the two systematic confusion patterns.

![History–Biography examples across margin percentiles](phase2_figures/history_examples.png)

![Romance–Thriller examples across margin percentiles](phase2_figures/romance_examples.png)

- _Haunted by Empire_ contains a historical photograph of people but is correctly classified as History.
- _Selous Scouts_ is predicted as Biography despite being closer to the History image centroid (margin −0.0528).
- _The Midnight Hour_ has a relatively dark palette but is correctly classified as Romance.
- _Second Sight_ has atmospheric dark imagery and is predicted as Thriller, while _A Submissive's Heart_ is also predicted as Thriller despite remaining closer to the Romance centroid (margin −0.0416).

These examples are consistent with the aggregate associations while demonstrating that no single feature or centroid margin is sufficient to determine an individual prediction. Other examples, such as _Classic Mediterranean Cookbook_ labeled History and _Literacy in the Persianate World_ labeled Romance, raise questions about possible annotation ambiguity. Their labels were not independently verified.

**Combined interpretation.** Phase I feature correlations, Phase II false-positive comparisons, concept directions and individual cover examples provide complementary evidence for associations with common cover-design conventions. They do not establish that CLIP exclusively relies on stereotypical cues or that those cues cause particular errors.

## 6. Cover Text, Prompt Sensitivity and Spatial Attribution

### 6.1 OCR masking and the prompt ladder

The AI-aided track uses EasyOCR to identify text regions and Gaussian blur to obscure their contents. It evaluates four prompt levels on original and modified covers: minimal label, neutral sentence, stylistic mood, and a four-template ensemble. The ensemble averages normalized text embeddings and renormalizes each class prototype.

| Benchmark | Prompt level      | Original accuracy | Masked accuracy | Accuracy drop (pp) | Masking flip rate |
| --------- | ----------------- | ----------------: | --------------: | -----------------: | ----------------: |
| 6 genres  | L1 Minimal        |            41.67% |          39.80% |               1.87 |            27.10% |
| 6 genres  | L2 Neutral        |            61.10% |          53.73% |               7.37 |            25.70% |
| 6 genres  | L3 Stylistic mood |            60.47% |          53.20% |               7.27 |            23.97% |
| 6 genres  | L4 Ensemble       |            61.17% |          57.67% |               3.50 |            24.43% |
| 30 genres | L1 Minimal        |            25.40% |          19.57% |               5.83 |            46.80% |
| 30 genres | L2 Neutral        |            32.27% |          25.00% |               7.27 |            47.90% |
| 30 genres | L3 Stylistic mood |            33.00% |          23.93% |               9.07 |            44.17% |
| 30 genres | L4 Ensemble       |            33.93% |          25.90% |               8.03 |            46.70% |

![Per-genre OCR masking and prompt-ladder results](../phase2-ai-assisted/outputs/figures/fig1_ocr_and_prompt_sensitivity.png)

For six genres, the neutral prompt loses 7.37 percentage points after masking; the ensemble loses 3.50 points and achieves 57.67% masked accuracy. For 30 genres, the ensemble achieves the highest original and masked accuracy among the four tested levels, but its masking-related drop (8.03 pp) is larger than the neutral drop (7.27 pp). Thus, the smaller masking penalty is benchmark-specific, not a universal effect of ensembling.

The six-genre L2 masking loss varies by genre: Children's Books loses 11.8 pp, Sci-Fi & Fantasy 9.8 pp, History 8.6 pp, Biography 7.4 pp, Thriller 4.6 pp and Romance 2.0 pp. History also has the largest reduction in 10-NN purity. These observations relate changes in classification to changes in representation neighborhoods; they do not establish a one-to-one relationship between the two metrics.

The original Phase I experiments already demonstrated substantial prompt sensitivity (39.97% and 45.84% prediction changes in the six- and 30-genre settings). In Phase II, on the 30-genre benchmark, 47.97% of original predictions under L3 differ from L2, compared with 35.30% under L4. The corresponding six-genre rates are 19.83% and 24.33%. Agreement with one reference prompt does not measure robustness to every possible prompt formulation.

**Combined interpretation.** The image encoder captures information from covers that is relevant to the textual class descriptions. Altering either text-containing image regions or the class prompts changes classification behavior. This complements the human-only track's finding that image-image geometry cannot fully explain zero-shot predictions. OCR masking is an input intervention, but it is not a perfectly selective removal of linguistic information: missed text, altered texture and blurred artwork may influence the results.

### 6.2 Patch-level saliency and group comparison

The AI-aided track examines the final vision-transformer block using positive attention-gradient products for CLS-to-patch attention, averaged across heads. The resulting 7 × 7 map represents the 49 image patches and is normalized separately for each image and target score.

![Original and masked covers with target-specific saliency maps](../phase2-ai-assisted/outputs/figures/fig6_vit_patch_saliency.png)

Three examples were selected from covers that were correctly classified before masking and incorrectly classified afterwards. Their maps compare original-cover saliency for the true and alternative genre, and masked-cover saliency for the alternative genre.

To extend individual examples, the analysis samples 300 covers (50 per genre) and measures relative mean saliency in top/bottom title bands and the central image region, targeting each cover's predicted genre.

![Group-level saliency for correct and incorrect predictions](../phase2-ai-assisted/outputs/figures/fig7_group_saliency_correct_vs_error.png)

| Genre            | Title-band ratio: correct | Title-band ratio: incorrect |
| ---------------- | ------------------------: | --------------------------: |
| Biography        |                     1.035 |                       1.034 |
| Children's Books |                     1.150 |                       1.011 |
| History          |                     0.977 |                       1.060 |
| Thriller         |                     1.063 |                       1.203 |
| Romance          |                     1.095 |                       1.196 |
| Sci-Fi & Fantasy |                     1.158 |                       1.125 |

Incorrect Thriller and Romance covers have higher mean relative title-band saliency than correct covers, while the reverse holds for Children's Books and Sci-Fi & Fantasy. Biography shows almost no difference. The evidence therefore does not support a universal claim that errors are associated with more title-region saliency. The bands are spatial proxies rather than OCR-defined text regions; ratios are normalized relative saliency, not fractions of total attention. The group comparison is descriptive, with no reported uncertainty intervals or significance tests.

**Combined interpretation.** The human-only layer analysis describes when genre-related geometric differences become pronounced; final-layer attribution provides an exploratory spatial view of individual target scores. These results concern different levels of analysis. They do not jointly establish a causal path from a particular image patch to a particular layer-wise centroid shift.

## 7. Prediction Reliability and the Meaning of Margins

Phase I found a mean maximum softmax score of 0.717 for correct predictions and 0.559 for incorrect predictions. Even with confidence at least 95%, 15 of 207 retained predictions were wrong. Only 6.90% of the complete sample remained at that threshold.

The Phase II tracks examine two different kinds of margins:

| Measure         | Human-only track                                                        | AI-aided track                                                          |
| --------------- | ----------------------------------------------------------------------- | ----------------------------------------------------------------------- |
| Definition      | Target image-centroid similarity minus source image-centroid similarity | Top-1 minus top-2 image-text cosine similarity                          |
| Main purpose    | Describe geometry of specific confusion groups                          | Examine the separation of competing classification scores               |
| Interpretation  | Positive means closer to the target image centroid                      | Larger values indicate a larger gap between the top two text prototypes |
| Main limitation | Not the score used for zero-shot classification                         | Not a calibrated probability of correctness                             |

![Image-centroid margins for History errors](phase2_figures/history_margins.png)

![Image-centroid margins for Romance errors](phase2_figures/romance_margins.png)

![Image-text margin versus empirical accuracy and masking-related confusion changes](../phase2-ai-assisted/outputs/figures/fig3_calibration_and_confusion.png)

The AI-aided notebook groups image-text margins into quintiles and compares their mean values with empirical accuracy on original and masked covers. This is a diagnostic of margin and correctness, not a probability-calibration assessment. No calibration procedure or probability calibration error is reported.

**Combined interpretation.** Internal similarity measures help describe the geometry of errors and the separation of candidate scores. Neither an image-centroid margin nor a large image-text score gap guarantees correctness. For practical use, reliability must be evaluated empirically, and the coverage cost of confidence filtering should be considered.

## 8. Comparison of the Research Approaches

### 8.1 Scientific contribution and visualization design

| Dimension                    | Human-only track                                                                                      | AI-aided track                                                                                                             |
| ---------------------------- | ----------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------- |
| Main explanatory perspective | Global, local and layer-wise image geometry                                                           | Input perturbation, image-text semantics and spatial attribution                                                           |
| Strongest contribution       | Distinguishes two systematic error patterns and traces their development across representation stages | Connects text masking, prompt formulation and visual attributes to changes in predictions and representation neighborhoods |
| Quantitative validation      | Full-dimensional similarities, silhouette, centroid margins, exploratory rank tests                   | Paired original/masked comparisons, feature-group statistics, 10-NN purity, group saliency                                 |
| Visual design                | PCA scatterplots, hexbin error maps, dendrograms, similarity matrices, layer-wise curves, cover grids | Comparative bar charts, heatmaps, concept alignment, saliency overlays, SVD scatterplot, interactive dashboard             |
| Main limitation              | Associations between image representations do not directly identify the classification mechanism      | Masking, concept projections and attribution are imperfect proxies for the underlying mechanism                            |

The human-only track is deeper in its investigation of representation evolution and the geometry of two selected errors. The AI-aided track is broader in its coverage of input modalities, prompting, attribution and interactive exploration. This reflects the research objectives selected by each pair, not a controlled measurement of the effect of AI assistance.

The visualization methods are most informative when combined with numerical summaries and counterexamples. A two-dimensional projection alone can conceal high-dimensional structure; a heatmap alone does not establish a mechanism; and a bar chart alone does not explain an individual error. The project therefore benefits from combining dataset-level statistics, representation-level measurements, and individual cover inspection.

### 8.2 Generative AI workflow reflection

In Phase I, Pair A documented how ChatGPT supported experiment planning, implementation, debugging, visualization and reporting. The documented difficulties included file-path assumptions, package incompatibilities, and interpretations that required correction. Pair B independently implemented a broader 30-genre evaluation.

In Phase II, Pair B's AI interaction log documents a modular workflow with reusable source modules, sequential notebooks, cached outputs, and an interactive application. The log also records concrete problems: incorrect assumptions about the dataset's CSV format and directory layout, OpenCV/NumPy compatibility issues, Parquet serialization failures, and changes in the Transformers API. The pair corrected these problems using schema inspection, dependency adjustments, a CSV recovery step and compatibility handling. It also requested more substantive internal-model analyses when early suggestions focused mainly on black-box behavior.

Pair A's Phase II artifacts document a structured representation workflow with cached intermediate embeddings, filename-alignment checks, full-dimensional validation, leave-one-out source centroids, and systematic selection of examples. These are documented properties of the analysis, not a measure of how much time the pair spent or how independently every subsequent edit was produced.

The Phase II AI interaction log provides evidence of rapid iteration and useful assistance, but no comparable time, effort, debugging-count or standardized quality measurement was collected for both pairs. The roles were switched across phases, yet the research tasks also changed. Consequently, the project does not identify a causal effect of Generative AI on productivity or research quality.

A useful lesson is that AI-generated code and explanations should be checked against the actual data, model architecture, software environment and saved results. AI assistance can broaden exploration, but methodological decisions and interpretation remain the responsibility of the researchers. For a controlled workflow comparison, future studies should assign comparable tasks, fix evaluation conditions, and record implementation time, errors, iterations, and artifact quality using common criteria.

## 9. Integrated Answers and Final Research Conclusions

### RQ1 — How are genres organized in CLIP's learned representation space?

Genre-related information is present but not cleanly separated. Global PCA shows partial overlap, while full-space neighborhood purity and silhouette provide quantitative context. Later layers exhibit more pronounced genre-related geometry, although silhouette remains close to zero. OCR masking reduces local genre consistency, suggesting that text-containing regions contribute to this structure.

### RQ2 — How does representation geometry relate to systematic errors?

Image-centroid similarity is strongly associated with mutual confusion across the six genres. Both examined systematic errors exhibit reduced alignment with the true genre, but Romance–Thriller additionally shows a substantial increase in target-genre similarity. The final visual projection modifies the two patterns differently. Image-centroid geometry cannot independently explain individual or directional errors because CLIP classifies against text prototypes.

### RQ3 — How do visual and textual features relate to predictions?

Darkness and detected-face associations observed in Phase I are complemented by the Phase II visual-feature and concept-axis analyses. OCR masking changes accuracy and neighborhood structure, and final-layer attribution provides exploratory spatial evidence. Counterexamples demonstrate that the associations are not deterministic. Cover text, design conventions and possible genre overlap should be considered jointly rather than interpreted as isolated causal factors.

### RQ4 — How do prompts and confidence affect reliability?

Both Phase I analyses found substantial prompt sensitivity, and the Phase II prompt ladder demonstrates that the effects depend on the benchmark and formulation. Prompt ensembling provides the highest original and masked accuracy among the four tested levels in both Phase II benchmarks, but reduces the masking penalty relative to L2 only in the six-genre setting. High confidence and large score margins are not guarantees of correctness, and confidence filtering can severely reduce coverage.

### RQ5 — What did the two research workflows contribute?

The representation-focused analysis explains relationships among genres and errors in high-dimensional spaces and across model stages. The AI-assisted analysis extends the investigation to text-containing regions, prompt prototypes, concept axes and patch-level attribution. Their combination provides a more complete account than either approach alone. The documented workflows reveal the importance of validation and critical interpretation with or without AI assistance, but do not support a causal ranking of the two research processes.

## 10. Limitations and Future Work

- **Experimental alignment:** The shared six-genre benchmark was designed to match Phase I, but the two neutral-prompt accuracies differ. Verify filename alignment, candidate-label strings, preprocessing, and prediction-level agreement before directly combining their error groups.
- **Dataset scope:** One pretrained architecture and a single book-cover dataset limit generalization. The additional 30-genre experiment is a stratified test sample, not the original full Phase I test split.
- **Dataset labels:** Books may span multiple genres, and apparent annotation inconsistencies were not independently verified.
- **Representation analysis:** PCA preserves limited variance, centroids obscure subgroups, and shared centroids/genres introduce statistical dependence. Layer-wise absolute similarity differences are influenced by global geometry.
- **OCR and visual features:** OCR can miss stylized text, blurring may change visual content, and face detection is imperfect. Masking-related accuracy changes are not a proven lower bound on semantic text reliance.
- **Concepts and saliency:** Prompt-defined axes depend on wording. Final-layer attention-gradient maps have coarse spatial resolution and provide target-specific attribution rather than causal evidence. Fixed title bands are not exact text masks.
- **Statistics and reliability:** Feature-group tests are exploratory; multiple comparisons and uncertainty should be addressed in future work. Raw softmax scores and top-two margins are not established calibrated probabilities.
- **Workflow comparison:** Different tasks and unmeasured effort prevent a controlled assessment of GenAI's effect. The final synthesis itself is AI-assisted.

A natural next step would be to harmonize the prediction pipelines and compare, at the individual-image level, centroid margins, image-text margins, text masking, concept alignment and saliency. Controlled visual perturbations and suitable matched non-text masking controls could help distinguish text content from general image degradation. A common experiment protocol would also improve the comparison between research workflows.

## 11. Overall Project Conclusion

The project began with the question of whether CLIP recognizes book genres from their covers or relies on common visual stereotypes. Phase I established systematic classification errors, associations with face presence and brightness, substantial prompt sensitivity, and high-confidence mistakes. Phase II connected these observations to image-representation geometry, the development of genre-related structure across layers, text-prototype and concept alignment, and the effects of modifying text-containing regions.

The combined evidence supports a nuanced conclusion: **CLIP encodes genre-related information, but its representations remain overlapping and its predictions are sensitive to visual and textual signals and the way candidate genres are described.** Different systematic errors exhibit different geometric characteristics. The results do not establish a single causal mechanism or demonstrate that CLIP understands literary genres in the same way as a human reader.

The main achievement of the project is the connection between observable model behavior and internal representation analysis. By combining quantitative measurements, visualizations, individual examples, and critical evaluation of limitations, the team develops a more informative understanding of zero-shot classification than accuracy alone could provide.

## Source Artifacts

### Phase I

- [Combined Phase I progress report](../notebooks/phase1-progress-report.ipynb)
- [AI-aided research report](Report_phase1-ai-aided-pair.md)
- [Human-only notebook](../notebooks/phase1-human-only.ipynb)
- [Midpoint GenAI reflection](../ai_reflection_midpoint.md)
- [AI interaction log](../ai-interactions/phase1-ai-interactions.md)

### Phase II — Human-only track

- [Representation analysis notebook](../notebooks/phase2-human-only-pair.ipynb)
- [Representation analysis research report](Report_phase2-human-only-pair.md)
- [Saved figures](phase2_figures/)

### Phase II — AI-aided track

- [Notebook 01 — Visual and OCR Features](../phase2-ai-assisted/notebooks/01_visual_and_ocr_features.ipynb)
- [Notebook 02 — Prompt Ladder Evaluation](../phase2-ai-assisted/notebooks/02_prompt_ladder_eval.ipynb)
- [Notebook 03 — Stereotype Analysis](../phase2-ai-assisted/notebooks/03_stereotype_analysis.ipynb)
- [Notebook 04 — Model Internals and Salience](../phase2-ai-assisted/notebooks/04_model_internals_and_salience.ipynb)
- [CLIP evaluation implementation](../phase2-ai-assisted/src/clip_eval.py)
- [Visual feature and OCR implementation](../phase2-ai-assisted/src/visual_features.py)
- [Saved figures](../phase2-ai-assisted/outputs/figures/)
- [Interactive dashboard](../phase2-ai-assisted/app/streamlit_app.py)
- [AI interaction log](../ai-interactions/phase2-ai-interactions.md)
