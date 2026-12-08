
# Phase I Research Report — AI-Aided Pair

## Judging a Book by Its Cover
**Genre Bias & Visual Stereotypes in AI**

**Team:** Marshmallow Bunnies  
**Model:** [CLIP ViT-B/32](https://huggingface.co/openai/clip-vit-base-patch32)  
**Dataset:** BookCover30

## 1. Research Objective

This project investigates how CLIP classifies book covers into genres and whether its predictions are associated with visual stereotypes.

We focus on four research questions:

1. Which book genres does CLIP classify most accurately, and which genres are frequently confused?
2. Are visual features such as faces and brightness associated with classification errors?
3. How does changing text prompts affect predictions?
4. How reliable are CLIP's confidence scores?

We analyze CLIP as a black-box model, using its predictions and outputs without examining its internal representations.

## 2. Dataset and Methodology

We use a balanced subset of the BookCover30 dataset containing **3,000 book covers**, with 500 images from each of six genres:

- Romance
- Mystery, Thriller & Suspense
- Science Fiction & Fantasy
- History
- Biographies & Memoirs
- Children's Books

We use the pretrained CLIP ViT-B/32 model for zero-shot classification. Each cover is compared with text descriptions of the six genres, and the genre with the highest similarity score is selected.

Our analysis includes confusion matrices, visual inspection of classification errors, face detection, brightness measurements, prompt comparisons, and confidence analysis. The covers were sampled from the training split, with 500 images per genre and a fixed random seed (`random_state=42`). No fine-tuning was performed.

The figure below provides context for the diversity of cover design in the six selected genres. Five covers per genre were randomly sampled with the same fixed seed. These examples illustrate the presence of varied typography, illustrations, portraits, and photographic imagery; they are not a measurement of feature prevalence.

![Sample Book Covers by Genre](phase1_figures/output_10_0.png)

The neutral template is `A book cover of a {genre} book.` The descriptive templates instead specify genre-related themes, such as a romantic love story, a mysterious crime thriller, or a historical nonfiction book. Both prompt sets are evaluated on the same images, so differences between their predictions reflect the change in text descriptions under the fixed experimental setup.

## 3. Genre Classification Performance

With neutral text prompts, CLIP achieved an overall classification accuracy of **62.33%**.

The highest accuracy was observed for Romance (73.2%) and Children's Books (68.2%). Science Fiction & Fantasy had the lowest accuracy (51.4%).

The balanced dataset makes per-genre accuracy directly comparable: each percentage corresponds to 500 covers. The overall accuracy corresponds to 1,870 correct and 1,130 incorrect predictions; the uniform random baseline for six balanced classes is 16.67%.

| Genre | Correct predictions | Neutral accuracy |
|---|---:|---:|
| Romance | 366 | 73.2% |
| Children's Books | 341 | 68.2% |
| Mystery, Thriller & Suspense | 309 | 61.8% |
| Biographies & Memoirs | 300 | 60.0% |
| History | 297 | 59.4% |
| Science Fiction & Fantasy | 257 | 51.4% |

The confusion matrix revealed systematic errors between genres. For example, 127 History covers were classified as Biographies & Memoirs.

![CLIP Genre Classification Confusion Matrix](phase1_figures/output_19_0.png)

These findings suggest that CLIP recognizes genre-related visual patterns, but that similarities in cover design can lead to confusion.

### 3.1 Hierarchically Clustered Confusion Matrix

Following the midpoint feedback, we apply hierarchical clustering to the original confusion matrix to investigate whether classification errors form meaningful groups of genres.

First, we normalize the confusion matrix by true genre. For each pair of genres, we calculate a symmetric bidirectional confusion score by averaging the confusion rates in both directions.

We convert these scores into dissimilarities using `distance = 1 - similarity` and apply average-linkage hierarchical clustering with optimal leaf ordering.

![Hierarchical Clustering of Genre Confusions](phase1_figures/genre_confusion_dendrogram.png)

The clustering reveals two particularly notable genre pairs:

- **History and Biographies & Memoirs:** the strongest mutual confusion, with an average bidirectional confusion rate of 20.3%.
- **Romance and Mystery, Thriller & Suspense:** the second strongest mutual confusion, with an average bidirectional confusion rate of 13.9%.

Science Fiction & Fantasy subsequently joins the Romance–Thriller group, while Children's Books joins the History–Biography group at a higher dissimilarity.

The hierarchy should be interpreted as an exploratory description of relative confusion patterns rather than evidence of clearly separated genre clusters. The score measures prediction confusion, not semantic similarity. For History–Biography, the directional rates are 127/500 (25.4%) from History to Biography and 76/500 (15.2%) in the reverse direction; their mean is 20.3%. For Romance–Thriller, the corresponding rates are 68/500 (13.6%) and 71/500 (14.2%), giving 13.9%. These directional differences would be hidden if only the symmetric score were reported.

The ordering obtained through hierarchical clustering coincides with the original ordering of the confusion matrix. Therefore, reordering does not change its visual appearance. Nevertheless, the dendrogram provides a quantitative description of the confusion-based relationships between genres and highlights the strongest mutual confusion patterns.

This analysis provides additional quantitative support for the selection of History–Biography and Romance–Thriller as the two systematic confusion patterns investigated in Phase II.

## 4. Visual Features and Classification Errors

### 4.1 Face Presence

We investigated whether History book covers containing detectable human faces were more likely to be classified as Biographies & Memoirs.

Among 500 History covers, the face detector identified faces in 33 images.

- With a detected face, 54.5% were predicted as Biographies & Memoirs.
- Without a detected face, 23.3% were predicted as Biographies & Memoirs.

![Face Presence and Genre Confusion](phase1_figures/output_26_0.png)

The underlying counts are 18/33 with a detected face and 109/467 without one, corresponding to a difference of approximately 31.2 percentage points and a rate ratio of 2.34. Despite the higher conditional rate, 109 of the 127 History-to-Biography errors occurred without a detected face, partly because that group is much larger. Thus, detected faces are neither necessary nor sufficient for this error pattern.

The results show an association between detected faces and Biography predictions. However, face detection is imperfect, and this experiment does not establish a causal relationship.

### 4.2 Cover Brightness

We investigated whether darker Romance book covers were more frequently misclassified as Mystery, Thriller & Suspense.

We calculated average grayscale brightness and divided the 500 Romance covers into four equally sized groups.

| Brightness group | Predicted as Thriller |
|---|---:|
| Darkest | 23.2% |
| Dark | 16.8% |
| Bright | 10.4% |
| Brightest | 4.0% |

![Romance Cover Brightness and Thriller Predictions](phase1_figures/output_31_0.png)

The darkest Romance covers were 5.8 times as likely to receive Thriller predictions as the brightest covers (29/125 versus 5/125), a difference of 19.2 percentage points. Correct Romance predictions also increased across the brightness quartiles: 80, 87, 93, and 106 out of 125 (64.0%, 69.6%, 74.4%, and 84.8%). The monotonic pattern is consistent with an association between brightness and classification behavior, but brightness may covary with typography, subject matter, or other design characteristics.

This suggests that darker visual styles are associated with Thriller predictions, although brightness alone cannot explain the model's behavior.

### 4.3 Visual Examples of Systematic Classification Errors

Following the midpoint feedback, we complement the quantitative analysis with actual book covers from the dataset.

For each confusion pattern, we randomly select three examples from each of four predefined groups using a fixed random seed (`random_state=42`), yielding 12 examples per pattern. The groups cross the feature of interest with the correct prediction or the selected systematic error. Other error types are not included in these grids. This allows us to illustrate both the observed associations and their counterexamples without manually selecting only covers that support our hypotheses.

#### History–Biography Confusion

We compare correctly classified History covers and History covers misclassified as Biographies & Memoirs, with and without detected faces.

![Visual Examples of History–Biography Confusion](phase1_figures/history_face_examples.png)

Several misclassified covers contain portraits or images of people, such as *A Moveable Empire*. However, covers containing portraits can also be classified correctly, as illustrated by *The Mantle of the Prophet*.

An interesting counterexample is *Lawrence of Arabia*, which contains a prominent portrait despite being assigned to the no-face-detected group. This illustrates a limitation of the face detection method.

Other covers, such as *African Independence* and *Kuwait*, are misclassified as Biographies & Memoirs without obvious portraits.

These examples suggest that face presence alone cannot explain the observed classification errors. Other visual or textual characteristics may also contribute to the predictions.

#### Romance–Thriller Confusion

We compare correctly classified Romance covers and Romance covers misclassified as Mystery, Thriller & Suspense from the darkest and brightest brightness quartiles.

![Visual Examples of Romance–Thriller Confusion](phase1_figures/romance_brightness_examples.png)

Several dark covers, including *Darkest Before Dawn* and *The Sect*, are incorrectly classified as Thriller, illustrating the association identified in the quantitative analysis.

However, dark covers such as *Blood Fire* are also classified correctly as Romance.

Conversely, relatively bright covers such as *When Dreams Cross* and *Forbidden Fruit* are misclassified as Thriller.

These counterexamples demonstrate that brightness is associated with classification behavior but is not sufficient to explain individual predictions.

#### Interpretation

The visual examples complement the aggregate statistics by illustrating recurring visual characteristics, exceptions, and limitations of the feature extraction methods.

Together, the quantitative and qualitative analyses suggest that CLIP's classification behavior cannot be explained by a single visual characteristic.

The selected examples are illustrative rather than representative of the prevalence of individual visual features, and they do not establish causal relationships.

## 5. Prompt Sensitivity

We compared neutral genre prompts with more descriptive prompts containing genre-related themes.

The results were:

| Prompt type | Overall accuracy |
|---|---:|
| Neutral | 62.33% |
| Descriptive | 52.30% |

Changing the prompts altered **1,199 out of 3,000 predictions (39.97%)**.

Descriptive prompts improved classification accuracy for History and Science Fiction & Fantasy, but reduced performance for several other genres.

![Genre Accuracy Comparison](phase1_figures/output_38_1.png)

The overall accuracy declines by 10.03 percentage points. The largest genre-level losses are Thriller (35.4 percentage points) and Romance (31.8 percentage points), while History gains 25.8 percentage points and Science Fiction & Fantasy gains 12.0.

A particularly interesting result was the increase in History predictions from 486 with neutral prompts to 1,168 with descriptive prompts.

![Changes in Genre Predictions](phase1_figures/output_40_1.png)

![True Genres of Books Predicted as History](phase1_figures/output_46_1.png)

The additional History predictions are not predominantly improvements: correct History predictions increase from 297 to 426 (+129), whereas incorrect History predictions increase from 189 to 742 (+553). The proportion of History predictions that match the dataset label falls from 61.1% (297/486) to 36.5% (426/1,168), even as History recall improves from 59.4% to 85.2%. The largest increases in false History predictions originate from Biographies & Memoirs (+182), Thriller (+160), and Romance (+94). This demonstrates why recall alone can obscure a substantial increase in false positives.

This indicates that CLIP is highly sensitive to prompt wording. More detailed descriptions do not necessarily improve overall classification performance and can shift predictions strongly toward particular genres.

## 6. Corrected Predictions and New Errors

We examined how individual predictions changed after switching to descriptive prompts.

| Prediction outcome | Number of covers |
|---|---:|
| Correct with both prompts | 1,295 |
| Corrected by descriptive prompts | 274 |
| New errors from descriptive prompts | 575 |
| Incorrect with both prompts | 856 |

![Impact of Descriptive Prompts](phase1_figures/output_42_2.png)

Although descriptive prompts corrected 274 previous errors, they introduced 575 new errors, resulting in 301 fewer correct predictions overall. Among the 1,199 changed predictions, 849 (274 + 575) switch correctness status, while the remaining 350 change from one incorrect genre to another. This distinction matters: prediction instability is not equivalent to a change in accuracy.

We also inspected examples of changed predictions to explore possible visual patterns.

These results show that prompt changes can help individual cases while reducing overall performance.

### 6.1 Visual Examples of Changed Predictions

Following the midpoint feedback, we complement the aggregate prompt sensitivity results with individual examples from the dataset.

The impact of descriptive prompts differs substantially across genres:

| Genre | Corrected predictions | New errors | Net change in correct predictions |
|---|---:|---:|---:|
| Romance | 3 | 162 | -159 |
| Mystery, Thriller & Suspense | 6 | 183 | -177 |
| Science Fiction & Fantasy | 78 | 18 | +60 |
| History | 138 | 9 | +129 |
| Biographies & Memoirs | 37 | 138 | -101 |
| Children's Books | 12 | 65 | -53 |
| **Total** | **274** | **575** | **-301** |

History and Science Fiction & Fantasy benefit from descriptive prompts, while the remaining four genres experience a reduction in classification accuracy.

To illustrate these changes, we randomly select six examples from each prediction outcome group using a fixed random seed.

![Visual Examples of Prompt Sensitivity](phase1_figures/prompt_sensitivity_examples.png)

#### Corrected Predictions

Examples such as *South Sudan: A Slow Liberation* and *Lady of Magick* illustrate cases where descriptive prompts help CLIP assign the correct genre.

The illustrated cover of *Something Like Summer* is initially classified as Children's Books but correctly classified as Romance after changing the prompt.

#### New Classification Errors

Several examples demonstrate how descriptive prompts introduce new errors.

*Lost City: The Discovery of Machu Picchu*, originally classified correctly as Children's Books, is predicted as History after changing the prompt.

Similarly, *Living in Two Worlds* changes from a correct Biography prediction to History.

Another notable example is *I Am Helen Keller*, which changes from Children's Books to Biography. The cover combines a child-oriented illustrative style with biographical subject matter, making both categories plausible interpretations.

#### Interpretation

These examples illustrate that classification depends not only on visual characteristics but also on how the available genre categories are described.

Descriptive prompts may emphasize particular themes while reducing the importance of other genre-related characteristics.

Moreover, some books exhibit characteristics associated with multiple genres, highlighting a limitation of single-label classification.

The visual examples provide qualitative context for the observed prediction changes but do not establish which individual features caused the model's decisions.

## 7. Confidence and Model Reliability

We compared CLIP's confidence scores for correct and incorrect predictions. Confidence is defined as the maximum softmax score across the six candidate genres using the neutral prompt set.

Correct predictions had an average confidence of **0.717**, compared with **0.559** for incorrect predictions.

Higher-confidence predictions generally had lower error rates:

- At confidence of at least 90%, the error rate was 10.84%.
- At confidence of at least 95%, the error rate was 7.25%.

| Minimum confidence | Retained predictions | Incorrect predictions | Error rate | Coverage of 3,000 covers |
|---|---:|---:|---:|---:|
| 70% | 1,306 | 259 | 19.83% | 43.53% |
| 80% | 881 | 136 | 15.44% | 29.37% |
| 90% | 452 | 49 | 10.84% | 15.07% |
| 95% | 207 | 15 | 7.25% | 6.90% |

Increasing the threshold reduces the observed error rate but also sharply reduces coverage. At 95%, only 207 of the 3,000 predictions are retained; 192 are correct and 15 are incorrect. Thus, filtering by confidence trades coverage for reliability on this sample and does not establish probability calibration.

However, 15 predictions with confidence of at least 95% were still incorrect.

These findings suggest that confidence is associated with prediction correctness, but high confidence does not guarantee a correct classification. CLIP's softmax scores should not automatically be interpreted as calibrated probabilities.

![Confidence Distribution for Correct and Incorrect Predictions](phase1_figures/output_51_1.png)

### 7.1 Visual Examples of High-Confidence Errors

To further investigate model reliability, we examine all 15 incorrect predictions with confidence scores of at least 95%.

The errors occur across all six genres, with Biographies & Memoirs accounting for six cases. The most frequent directional confusion pattern within this subset is Biography → Thriller, occurring in four cases. The highest incorrect confidence is 98.89%. These counts describe the selected errors, not genre-specific conditional error rates.

![High-Confidence Classification Errors](phase1_figures/high_confidence_errors.png)

Several examples illustrate potential sources of classification ambiguity.

*Memoirs Illustrating the History of Jacobinism* is incorrectly classified as Biography with 98.89% confidence. The word "Memoirs" in the title may be associated with the predicted genre.

*Exposing Jack the Stripper* is classified as Thriller with 98.39% confidence. Its dark visual style and crime-related subject matter are consistent with common Thriller characteristics.

Another interesting example is *A Humble Romance and Other Stories*, which is labeled as Mystery, Thriller & Suspense but classified as Romance with 98.05% confidence. The explicit reference to Romance in the title raises questions about potential genre overlap or annotation ambiguity.

Similarly, *The Red Files* is incorrectly classified as Thriller with 97.73% confidence. Its dark background and contrasting red typography are consistent with the visual patterns investigated in the brightness analysis.

Finally, *Anne Frank (DK Biography)* is labeled as Children's Books but classified as Biography with 95.24% confidence. Both categories appear plausible given the subject matter and intended audience.

These examples demonstrate that high confidence does not guarantee agreement with the dataset label. Visual stereotypes, textual content, overlapping genre characteristics, and potential annotation ambiguities may all contribute to classification errors.

However, the visual inspection does not establish which specific features caused the predictions, and the possible annotation ambiguities were not independently verified.

The analysis also motivates further investigation of the role of cover text and internal representations in Phase II.

## 8. Interactive Dashboard

We developed a Streamlit dashboard to explore the saved classification results interactively.

The dashboard provides an overview of classification performance, genre-level analysis, an error explorer, prompt comparisons, and confidence analysis.

It allows users to investigate individual predictions and visually examine model behavior without rerunning CLIP inference.

The dashboard source code is available in [`dashboard/dashboard.py`](../dashboard/dashboard.py).

The analysis and saved outputs are available in the [Phase I AI-aided notebook](../notebooks/phase1-ai-aided-pair.ipynb). This report documents the AI-aided pair's contribution.

## 9. Limitations

Our investigation has several limitations.

First, we used a balanced subset of six genres rather than the complete BookCover30 dataset. Results may differ for other genres or sampling strategies.

Second, face detection and average brightness provide only simplified measurements of visual characteristics. They cannot fully describe cover design or establish which features CLIP actually uses.

The visual examples reveal that some covers containing prominent portraits were assigned to the no-face-detected group, illustrating the limitations of automatic face detection.

Third, we compared only two sets of prompts. Other formulations could produce different results.

Fourth, hierarchical clustering depends on the selected confusion-based dissimilarity measure and linkage method. The resulting hierarchy describes mutual classification errors rather than semantic similarity between genres.

Fifth, the selected visual examples illustrate observed patterns and counterexamples but do not establish causal relationships between individual cover characteristics and model predictions.

Some examples also reveal potentially overlapping genre characteristics or annotation ambiguities. However, the dataset labels were not independently verified.

Finally, high softmax confidence does not necessarily represent a calibrated probability of correctness. The subset of 15 high-confidence errors is too small to support broad genre-specific conclusions about model reliability.

## 10. Conclusion

Our experiments show that CLIP can identify visual patterns associated with book genres, but its predictions have important limitations.

We observed systematic confusion between genres, associations between visual characteristics and classification errors, and substantial sensitivity to prompt wording.

Hierarchical clustering confirmed History–Biography and Romance–Thriller as the two strongest mutual confusion patterns among the six investigated genres.

The additional visual examples illustrate these patterns while revealing counterexamples, limitations of automatic feature extraction, and potential genre ambiguities. In particular, the 31.2-percentage-point difference for detected faces and the 19.2-percentage-point difference between the extreme brightness quartiles quantify the observed associations without identifying causal mechanisms.

Descriptive prompts lead to 301 fewer correct predictions despite improving two genres. The increase in History recall is accompanied by a decrease in precision, illustrating the trade-off between category coverage and false positives. We also found that CLIP can produce incorrect predictions with high confidence. Some of these errors involve covers with characteristics associated with multiple genres, highlighting the limitations of single-label classification.

Our findings suggest that CLIP's classification behavior depends on both the visual appearance of book covers and the text descriptions used for classification. However, black-box analysis alone cannot fully explain how the model develops these associations.

These findings motivate Phase II, where we investigate CLIP's internal representations, genre separability, visual and textual features, and their relationship to systematic classification errors.
