
# Phase II Research Report — Representation Analysis

## Judging a Book by Its Cover
**Genre Bias & Visual Stereotypes in AI**

**Team:** Marshmallow Bunnies  
**Track:** Human-only Pair (course track designation; see AI-use note below)  
**Model:** [CLIP ViT-B/32](https://huggingface.co/openai/clip-vit-base-patch32)  
**Dataset:** BookCover30

## 1. Research Objective

Phase I examined CLIP as a black-box classifier, identifying systematic genre confusion, associations with visual characteristics, prompt sensitivity, and confidence-related limitations. Phase II investigates the internal image representations underlying these observed behaviors. The objective is not to improve accuracy, but to understand representation geometry and its relationship to classification errors.

We address three research questions:

1. **RQ1:** How are different book genres organized in CLIP's learned image representation space?
2. **RQ2:** How does genre separability evolve across the layers of the vision encoder?
3. **RQ3:** How are systematic classification errors related to the structure of learned representations?

Two complementary techniques are used: dimensionality reduction of final image embeddings, supported by quantitative centroid analysis, and layer-wise representation analysis of intermediate CLS tokens. A combined analysis examines the transformations between the final transformer output and the projected image embedding.

## 2. Dataset and Methodology

We reuse the same balanced sample of **3,000 book covers**, with 500 images from each of six genres: Romance, Mystery, Thriller & Suspense, Science Fiction & Fantasy, History, Biographies & Memoirs, and Children's Books. The pretrained CLIP model is used without additional training or fine-tuning. Original Phase I neutral-prompt predictions are retained (62.33% accuracy; 1,870 correct and 1,130 incorrect predictions).

### 2.1 Internal representations

CLIP's vision encoder processes 224 × 224 images as 49 non-overlapping 32 × 32 patches and one CLS token. It contains 12 transformer layers, 12 attention heads and a hidden size of 768. The final visual projection produces a 512-dimensional embedding in the shared image-text space.

![Sample book cover used for preliminary exploration](phase2_figures/sample_cover.png)

The initial CLS token and the outputs of all twelve layers are extracted for every cover. A preliminary activation heatmap for one example illustrates changing activation patterns across layers. It is exploratory: individual dimensions cannot be interpreted directly as semantic features. The color scale uses the 99th percentile of absolute activations to reduce the influence of extreme values.

![CLS activation heatmap](phase2_figures/cls_activation.png)

### 2.2 Extraction and validation

| Representation | Shape |
|---|---|
| Intermediate CLS representations | 3,000 × 13 × 768 |
| Final image embeddings | 3,000 × 512 |
| L2-normalized image embeddings | 3,000 × 512 |

Representations are cached together with image filenames and the model identifier. The notebook validates shapes, filename alignment, normalization and finite values. The cache can be regenerated from the original data. All figures in this report are taken directly from the saved notebook outputs.

## 3. Technique I — Representation Space Visualization

### 3.1 Genre structure in final image embeddings

Principal Component Analysis (PCA) projects the normalized 512-dimensional embeddings into two dimensions. Each point represents one cover, colored by its ground-truth genre.

![PCA of final image embeddings](phase2_figures/final_pca.png)

Genres occupy partially distinct regions, but considerable overlap remains. PC1 explains 4.46% and PC2 4.02% of the total variance, giving **8.48%** in two dimensions. This limited coverage motivates quantitative analysis in the original embedding space.

![Cumulative explained variance](phase2_figures/cumulative_variance.png)

| Explained variance | Principal components required |
|---|---:|
| 50% | 50 |
| 80% | 150 |
| 90% | 231 |
| 95% | 304 |
| 99% | 421 |

The variance is distributed across many directions; the two-dimensional projection is an exploratory view rather than a complete description of the representation geometry.

### 3.2 Classification errors in representation space

The same PCA coordinates are colored according to prediction correctness. Correct and incorrect covers overlap substantially, without clearly isolated error regions.

![Correct and incorrect predictions](phase2_figures/prediction_correctness.png)

To reduce the influence of overplotting, a hexagonal-bin visualization calculates the mean error indicator in each bin. Bins contain at least ten observations; the global error rate is 37.67%.

![Local error rates in PCA space](phase2_figures/local_error_rate.png)

Local error rates are heterogeneous, with elevated rates in some central regions and lower rates in some peripheral regions. However, genre composition and the limited PCA projection may influence these observations.

### 3.3 History–Biography confusion

Phase I identified 127 History covers incorrectly predicted as Biographies & Memoirs. The following visualization compares these covers with correctly classified History covers, other History errors, and true Biography covers.

![History–Biography confusion in PCA space](phase2_figures/history_pca.png)

Many History-to-Biography errors appear in overlapping regions, but some remain among correctly classified History covers. To quantify the pattern, we calculate cosine similarity to genre centroids in the original 512-dimensional space. The source centroid is calculated using a leave-one-out approach so each source image is excluded from its own reference. Centroids are normalized before computing cosine similarities.

For an image vector v, the similarity margin is defined as **Δ = cosine(v, target centroid) − cosine(v, source centroid)**. A positive value indicates greater similarity to the target image centroid, not necessarily a target prediction.

| Prediction group | Count | History similarity | Biography similarity | Mean margin | Median margin | SD |
|---|---:|---:|---:|---:|---:|---:|
| Correct History | 297 | 0.6660 | 0.6173 | −0.0487 | −0.0492 | 0.0324 |
| History → Biography | 127 | 0.6295 | 0.6198 | −0.0097 | −0.0106 | 0.0334 |
| Other errors | 76 | 0.6212 | 0.6260 | +0.0048 | +0.0032 | 0.0277 |

Compared with correctly classified History covers, the systematic error group shows a reduction of 0.0365 in History similarity but an increase of only 0.0025 in Biography similarity. The dominant descriptive difference is therefore reduced alignment with the true genre rather than increased alignment with the target genre.

![History similarity margin distributions](phase2_figures/history_margins.png)

| Prediction group | Positive margins | Percentage |
|---|---:|---:|
| Correct History | 22 / 297 | 7.41% |
| History → Biography | 49 / 127 | 38.58% |
| Other errors | 47 / 76 | 61.84% |

The highest positive-margin rate occurs among other errors. Image-centroid proximity is therefore not a specific indicator of a Biography prediction.

The Kruskal–Wallis test yields H = 165.8513 and p = 9.6794e−37. Pairwise two-sided Mann–Whitney U tests use Bonferroni correction and rank-biserial correlation (r) as an effect size.

| Comparison | U | Adjusted p | r |
|---|---:|---:|---:|
| Correct vs. History → Biography | 7,733 | 1.8593e−21 | −0.590 |
| Correct vs. other errors | 2,401 | 9.6747e−26 | −0.787 |
| History → Biography vs. other errors | 3,629 | 0.00942 | −0.248 |

All comparisons have adjusted p-values below 0.05 under the nominal tests. The largest rank differences involve correct predictions. Shared reference centroids introduce dependence, so these tests are exploratory rather than definitive inferential evidence.

### 3.4 Romance–Thriller confusion

Phase I found that darker Romance covers were more frequently predicted as Thriller. We apply the same representation analysis to the 68 Romance-to-Thriller errors, comparing them with correct Romance predictions, other Romance errors and true Thriller covers.

![Romance–Thriller confusion in PCA space](phase2_figures/romance_pca.png)

The systematic errors are distributed across overlapping regions, including areas occupied by correctly classified Romance covers. Their relationship to the target genre is not obvious from the PCA alone.

| Prediction group | Count | Romance similarity | Thriller similarity | Mean margin | Median margin | SD |
|---|---:|---:|---:|---:|---:|---:|
| Correct Romance | 366 | 0.6649 | 0.6102 | −0.0547 | −0.0563 | 0.0323 |
| Romance → Thriller | 68 | 0.6410 | 0.6328 | −0.0082 | −0.0098 | 0.0328 |
| Other errors | 66 | 0.5993 | 0.6044 | +0.0051 | +0.0075 | 0.0375 |

Unlike History–Biography, this error group exhibits both reduced true-genre similarity (−0.0239) and increased target-genre similarity (+0.0226), with comparable magnitudes.

![Romance similarity margin distributions](phase2_figures/romance_margins.png)

| Prediction group | Positive margins | Percentage |
|---|---:|---:|
| Correct Romance | 21 / 366 | 5.74% |
| Romance → Thriller | 26 / 68 | 38.24% |
| Other errors | 40 / 66 | 60.61% |

The Kruskal–Wallis test yields H = 156.4116 and p = 1.0856e−34.

| Comparison | U | Adjusted p | r |
|---|---:|---:|---:|
| Correct vs. Romance → Thriller | 3,898 | 6.9712e−19 | −0.687 |
| Correct vs. other errors | 2,812 | 9.7845e−23 | −0.767 |
| Romance → Thriller vs. other errors | 1,725 | 0.06308 | −0.231 |

Both comparisons involving correct predictions have adjusted p-values below 0.05. The difference between the two error groups does not reach this threshold after correction. This does not establish equivalence. As above, these tests are exploratory.

### 3.5 Comparison of systematic confusion patterns

| Confusion pattern | True-genre change | Target-genre change | Margin change |
|---|---:|---:|---:|
| History → Biography | −0.0365 | +0.0025 | +0.0390 |
| Romance → Thriller | −0.0239 | +0.0226 | +0.0465 |

![Comparison of changes in centroid similarity](phase2_figures/confusion_comparison.png)

Both patterns share reduced alignment with the true genre and a higher mean similarity margin relative to correct predictions. However, increased target alignment is considerably more pronounced for Romance–Thriller. The positive-margin rates are remarkably similar across corresponding groups in both pairs, suggesting that the margin is more closely associated with correctness than with a specific predicted genre. These are descriptive comparisons, not a formal test of differences between the two pairs.

### 3.6 Visual examples of systematic classification errors

In response to midpoint feedback, we complement the quantitative analysis with actual book covers. Within each of the three prediction groups for each source genre, we select the observation nearest to the 10th, 50th and 90th percentiles of the similarity margin. This produces nine examples per genre (18 in total), systematically spanning each group's distribution rather than selecting only examples that support our interpretation. The figures display the dataset label, CLIP prediction, both centroid similarities and the margin.

![History–Biography examples selected by similarity-margin percentiles](phase2_figures/history_examples.png)

The History examples include architectural imagery, historical photographs and portraits. A correctly classified cover, *Haunted by Empire*, contains a historical photograph of people and has a margin close to zero (−0.0048). *Selous Scouts* is predicted as Biography despite being closer to the History centroid (−0.0528); *Manila Men in the New World* includes a prominent portrait and has a margin of −0.0106. These examples provide context for the Phase I observation about faces, but show why neither the presence of people nor centroid proximity is sufficient to determine the predicted genre. *WAR*, with a prominent face, is predicted as Thriller despite a positive Biography–History margin (+0.0386).

An unexpected example is *Classic Mediterranean Cookbook*, labeled History and predicted as Biography (+0.0271). Its apparent culinary subject matter raises the possibility of ambiguous or inconsistent genre annotations; no independent label verification was performed.

![Romance–Thriller examples selected by similarity-margin percentiles](phase2_figures/romance_examples.png)

Correctly classified Romance covers include romantic imagery, human figures and genre-related typography. *The Midnight Hour*, with a relatively dark purple palette, remains correctly classified (−0.0094). In contrast, *Second Sight* has atmospheric, dark imagery and is predicted as Thriller (−0.0098), while *Sharpshooter* contains action-related imagery and has a positive margin (+0.0292). *A Submissive's Heart* remains closer to the Romance centroid (−0.0416) despite a Thriller prediction. These examples complement the Phase I brightness analysis and illustrate exceptions to a simple brightness-based explanation. Brightness was not newly quantified for these selected examples.

*Literacy in the Persianate World*, labeled Romance and predicted as Biography (+0.0453), appears to have an academic or cultural subject matter. Together with the cookbook example, it motivates caution about the dataset labels. The 18 examples provide qualitative context; they do not establish the prevalence or causal influence of individual visual characteristics.

### 3.7 Hierarchical clustering of genre representations

Following the midpoint recommendation to use hierarchical clustering, we extend the idea to the final image representation space. For each of the six genres, we average its normalized image embeddings and L2-normalize the resulting centroid. We compute pairwise cosine distances (1 − cosine similarity) between these centroids, apply average-linkage hierarchical clustering with optimal leaf ordering, and display the resulting dendrogram and reordered similarity matrix. The clustering uses ground-truth genre assignments and embeddings, not model predictions.

![Hierarchical clustering of genre centroids](phase2_figures/genre_dendrogram.png)

History and Biographies & Memoirs merge first at a cosine distance of approximately 0.0498 (similarity 0.9502). Romance and Thriller form another cluster at distance 0.0645 (similarity 0.9355). Science Fiction & Fantasy subsequently joins the Romance–Thriller cluster, and Children's Books joins the hierarchy last. Although Biography–Thriller has a higher pairwise similarity (0.9407) than Romance–Thriller, average linkage considers distances across existing clusters.

![Hierarchically clustered genre similarity matrix](phase2_figures/clustered_genre_similarity.png)

The hierarchy aligns with the two confusion patterns investigated in detail, providing complementary descriptive evidence. It describes six aggregate centroids rather than the distribution of all covers within each genre.

### 3.8 Representation similarity and classification behavior

We use the centroid-derived genre order for both the similarity matrix and the Phase I confusion matrix. The latter is normalized by true genre, so each row sums to 100%. The similarity matrix is symmetric, whereas the confusion matrix is directional. In the comparison figure, the similarity color scale is explicitly restricted to 0.8–1.0 to make differences among the high similarities visible.

![Genre similarity and classification confusion in the same clustered order](phase2_figures/similarity_vs_confusion.png)

For each of the 15 unique genre pairs, we compute mean bidirectional confusion as the average of the two directional error percentages. With 500 covers per genre, the two directions have equal weight.

| Genre pair | Centroid similarity | Mean bidirectional confusion |
|---|---:|---:|
| Biography – History | 0.9502 | 20.3% |
| Thriller – Biography | 0.9407 | 12.5% |
| Thriller – Romance | 0.9355 | 13.9% |
| Sci-Fi & Fantasy – Thriller | 0.9211 | 10.9% |
| Sci-Fi & Fantasy – Biography | 0.8954 | 3.8% |
| Children's – Sci-Fi & Fantasy | 0.8933 | 4.7% |
| Sci-Fi & Fantasy – Romance | 0.8922 | 7.4% |
| Children's – Biography | 0.8919 | 8.4% |
| Romance – Biography | 0.8879 | 5.8% |
| Thriller – History | 0.8733 | 4.1% |
| Sci-Fi & Fantasy – History | 0.8692 | 8.3% |
| Children's – Thriller | 0.8643 | 2.6% |
| Children's – History | 0.8640 | 5.3% |
| Children's – Romance | 0.8488 | 3.8% |
| Romance – History | 0.8096 | 1.2% |

History–Biography exhibits both the highest centroid similarity and the highest bidirectional confusion. Romance–Thriller also exhibits high similarity and frequent confusion. History–Romance has the lowest value on both measures. However, the relationship is imperfect: for example, Sci-Fi & Fantasy–Biography has higher centroid similarity but lower mean confusion than Sci-Fi & Fantasy–History.

History–Biography is asymmetric: 25.4% of History covers are predicted as Biography, compared with 15.2% in the reverse direction. Romance–Thriller is nearly symmetric (13.6% and 14.2%). Symmetric centroid similarity cannot by itself explain the direction of errors.

![Relationship between centroid similarity and bidirectional confusion across 15 pairs](phase2_figures/genre_pair_correlation.png)

Across all 15 pairs, **Pearson r = 0.8594** and **Spearman rho = 0.7632**, showing a strong positive descriptive association between genre centroid similarity and confusion frequency. Genre pairs share genres and therefore are not independent observations; no inferential significance claim is made. These findings connect the Phase I black-box observations to Phase II representation geometry without establishing causality.

## 4. Technique II — Layer-wise Representation Analysis

### 4.1 Layer-wise PCA

Each 768-dimensional CLS vector is L2-normalized separately at each stage. The initial CLS representation is identical across all 3,000 images (maximum absolute difference 0.0), so it is excluded from genre separability analysis. Layers 1–12 are analyzed.

Independent PCA projections at layers 1, 4, 8 and 12 illustrate changes in genre structure. The same genre colors are retained; coordinate systems are not shared across layers.

![PCA across selected transformer layers](phase2_figures/layer_pca.png)

| Layer | PC1 | PC2 | Total explained variance |
|---|---:|---:|---:|
| 1 | 24.72% | 17.23% | 41.95% |
| 4 | 15.39% | 12.04% | 27.43% |
| 8 | 7.42% | 6.50% | 13.91% |
| 12 | 3.68% | 2.77% | 6.44% |

Early projections exhibit substantial genre overlap; later projections show more visible genre-related structure despite decreasing variance captured by two components. Explained variance is not a separability measure, and these observations require validation in the original space.

### 4.2 Quantitative genre separability

The silhouette score is calculated for every layer using ground-truth genre labels and cosine distance in the original 768-dimensional space. For each image, the score compares its mean distance to its own genre with its minimum mean distance to another genre. Scores near zero indicate substantial overlap; negative scores indicate that the nearest alternative genre is closer on average for the corresponding observations.

![Layer-wise silhouette scores](phase2_figures/silhouette.png)

| Layer | Silhouette score | Change from previous layer |
|---|---:|---:|
| 1 | −0.0655 | — |
| 2 | −0.0459 | +0.0196 |
| 3 | −0.0397 | +0.0062 |
| 4 | −0.0230 | +0.0167 |
| 5 | −0.0190 | +0.0040 |
| 6 | −0.0150 | +0.0041 |
| 7 | −0.0094 | +0.0056 |
| 8 | −0.0172 | −0.0078 |
| 9 | −0.0128 | +0.0044 |
| 10 | −0.0021 | +0.0107 |
| 11 | +0.0101 | +0.0122 |
| 12 | +0.0157 | +0.0056 |

The score improves overall by approximately 0.0812, with the largest adjacent increases at transitions 1–2, 3–4 and 10–11. The decrease at layer 8 demonstrates non-monotonic development. Only layers 11 and 12 have positive mean scores, and the final score remains close to zero: genre groups are not well-isolated clusters.

### 4.3 Intra-class and inter-class cosine similarity

For each layer, we compute cosine similarity for all distinct image pairs. Intra-class similarity averages pairs from the same genre; inter-class similarity averages pairs from different genres. Self-pairs and duplicate pair orderings are excluded. Their difference defines the separation gap.

![Intra-class and inter-class similarity](phase2_figures/intra_inter.png)

![Separation gap across layers](phase2_figures/separation_gap.png)

| Layer | Intra-class | Inter-class | Separation gap |
|---|---:|---:|---:|
| 1 | 0.9969 | 0.9967 | 0.0002 |
| 2 | 0.9974 | 0.9972 | 0.0002 |
| 3 | 0.9967 | 0.9965 | 0.0003 |
| 4 | 0.9921 | 0.9915 | 0.0007 |
| 5 | 0.9824 | 0.9811 | 0.0012 |
| 6 | 0.9707 | 0.9690 | 0.0018 |
| 7 | 0.9696 | 0.9679 | 0.0017 |
| 8 | 0.9702 | 0.9682 | 0.0019 |
| 9 | 0.9779 | 0.9761 | 0.0018 |
| 10 | 0.9647 | 0.9614 | 0.0033 |
| 11 | 0.9143 | 0.9043 | 0.0100 |
| 12 | 0.3880 | 0.3513 | 0.0367 |

Both similarities generally decrease, but inter-class similarity decreases more strongly overall. The largest absolute gap increase occurs at the final layer. This suggests increasing relative distinction between same-genre and different-genre pairs rather than increasing absolute within-genre similarity. The sharp decline in both measures also indicates a change in global representation geometry; absolute gap increases alone do not establish stronger semantic encoding.

### 4.4 Layer-wise systematic confusion analysis

The two confusion pairs from Technique I are examined at each transformer layer using the same leave-one-out centroid methodology. Prediction groups remain fixed according to Phase I final predictions; no classification is performed at intermediate layers.

![Evolution of similarity margins](phase2_figures/layer_margins.png)

Differences in mean margins are small at early and middle layers, become more visible at layers 10–11 and are largest at layer 12. Romance–Thriller exhibits somewhat earlier differences on the chosen absolute similarity scale.

![Evolution of source and target similarity changes](phase2_figures/layer_confusion_changes.png)

| Layer | History → Biography margin change | Romance → Thriller margin change |
|---|---:|---:|
| 4 | ≈0.0000 | 0.0004 |
| 8 | 0.0003 | 0.0010 |
| 10 | 0.0010 | 0.0023 |
| 11 | 0.0030 | 0.0060 |
| 12 | 0.0344 | 0.0390 |

At layer 12 both confusion pairs show lower source similarity and higher target similarity than their correctly classified counterparts. This contrasts with the final projected History–Biography pattern and motivates examining the final representation transformations separately.

## 5. Combined Analysis — Final Representation Transformations

The last transformer CLS vector undergoes post-LayerNorm and a learned visual projection before L2 normalization of the final image embedding. We reconstruct the pooled and projected representations directly from the cached raw CLS vectors using the model's existing layers, without repeating image inference.

The reconstructed normalized embeddings have a mean cosine similarity of 1.0 and a minimum of 0.99999976 to the saved normalized embeddings, validating the reconstruction in terms of vector direction.

| Representation stage | Confusion pattern | Source change | Target change | Margin change |
|---|---|---:|---:|---:|
| Layer 12 CLS | History → Biography | −0.0213 | +0.0131 | +0.0344 |
| Post-LayerNorm | History → Biography | −0.0277 | +0.0135 | +0.0412 |
| Final embedding | History → Biography | −0.0365 | +0.0025 | +0.0390 |
| Layer 12 CLS | Romance → Thriller | −0.0221 | +0.0170 | +0.0390 |
| Post-LayerNorm | Romance → Thriller | −0.0278 | +0.0218 | +0.0496 |
| Final embedding | Romance → Thriller | −0.0239 | +0.0226 | +0.0465 |

![Comparison of final representation stages](phase2_figures/final_stages.png)

Post-LayerNorm increases the absolute mean margin difference for both pairs. The learned projection then modifies their geometry differently. For History–Biography, it strengthens the reduction in source similarity while substantially reducing the increase in target similarity. For Romance–Thriller, both components remain pronounced after projection.

This comparison locates the emergence of the different final-space patterns within the representation transformations, without establishing that these geometric changes cause individual predictions.

## 6. Answers to Research Questions

**RQ1 — Representation structure.** Final image embeddings exhibit partial genre separation and substantial overlap. Two-dimensional PCA explains only 8.48% of the variance. For History and Romance, correct predictions exhibit greater average true-genre centroid similarity than the investigated error groups. Hierarchical clustering reveals close History–Biography and Romance–Thriller clusters, consistent with the two selected systematic confusions.

**RQ2 — Layer-wise evolution.** Genre separability generally improves, but not monotonically. Mean silhouette scores rise from −0.0655 to 0.0157, while the absolute intra/inter-class similarity gap increases from approximately 0.0002 to 0.0367. Later layers exhibit more pronounced genre-related geometry, although separation remains weak.

**RQ3 — Systematic errors.** Both investigated error patterns exhibit reduced alignment with the true genre. History–Biography primarily shows a source-similarity reduction in the final embedding, while Romance–Thriller combines this with increased target similarity. The largest absolute margin differences appear in later layers, and the final projection modifies the two patterns differently. Across all 15 genre pairs, centroid similarity is positively associated with bidirectional confusion (Pearson r = 0.8594; Spearman rho = 0.7632). Visual examples illustrate recurring characteristics, counterexamples and potential annotation ambiguities; neither centroid proximity nor these examples explain individual predictions causally.

## 7. Limitations

- **Dimensionality reduction:** Two-dimensional PCA retains limited variance; independently fitted layer projections do not share coordinate axes.
- **Centroids:** A single centroid may obscure diversity and subgroups within a genre.
- **Statistical independence:** Leave-one-out excludes self-contributions but does not eliminate dependence induced by shared centroids. Nominal statistical tests are exploratory.
- **Layer comparability:** Absolute cosine differences depend on global representation geometry; small early differences do not establish the absence of genre information.
- **Scope:** One pretrained architecture and one balanced six-genre sample limit generalization; detailed individual-error analyses focus on two selected confusion patterns.
- **Dataset annotations:** Some selected titles and covers appear inconsistent with their assigned genres. These possible ambiguities were not independently verified.
- **Qualitative examples:** Percentile-based selection spans the margin distributions, but 18 examples cannot establish the prevalence or causal influence of visual features.
- **Dependence between genre pairs:** The 15 pairs share six genres, so the correlation coefficients are descriptive rather than independent-sample inferential evidence.
- **Classification mechanism:** Image-centroid similarity differs from CLIP's image-text similarity used for zero-shot predictions.
- **Causality:** Associations do not establish causal explanations for errors or identify which visual features the network uses.

## 8. Conclusion

Phase II extends the behavioral analysis of Phase I by examining the geometry of internal representations. Genre-related structure becomes more visible in later layers, but meaningful overlap persists. Both investigated systematic errors show lower average similarity to the true genre; their relationships with target genres differ after the final learned projection. Hierarchical clustering and the comparison of reordered similarity and confusion matrices further connect representation geometry with classification behavior across all six genres. The strong descriptive correlations and the systematically selected cover examples strengthen the connection to Phase I while exposing counterexamples and potential annotation ambiguities. Combining visual and quantitative techniques reveals these distinctions more clearly than either a two-dimensional projection or a final accuracy measure alone.
