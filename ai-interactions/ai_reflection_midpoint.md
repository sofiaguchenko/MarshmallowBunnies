
# GenAI Reflection — Midpoint

**Project:** Judging a Book by Its Cover — Genre Bias & Visual Stereotypes in AI  
**Team:** Marshmallow Bunnies  
**Course:** Visualization for AI  
**Scope:** Phase I

**AI-aided pair:**
- Milana Koval — k12148486
- Sofiia Guchenko — k12148479

**Human-only pair:**
- Daryna Vorona — k12148163
- Vladyslav Kravchenko — k12148132

## 1. How We Used Generative AI

During our project, we used ChatGPT as an assistant for planning experiments, writing Python code, debugging, creating visualizations, and interpreting results.

Our research focuses on how CLIP classifies book covers into different genres and whether its predictions are associated with visual stereotypes.

ChatGPT helped us turn general research questions into smaller, testable experiments. Instead of focusing only on classification accuracy, we investigated systematic classification errors, cover brightness, the presence of faces, prompt sensitivity, and prediction confidence.

We also used ChatGPT to develop an interactive Streamlit dashboard for exploring individual book covers, classification errors, and aggregate results.

Following the midpoint feedback, AI assistance was also used to implement hierarchical clustering, create additional visualizations, select illustrative examples from the dataset, and improve the research report.

Throughout the process, we remained responsible for selecting the research direction, executing the experiments, checking the results, and deciding which conclusions were supported by the data.

## 2. What Worked Well

The biggest advantage of using ChatGPT was saving time during implementation and debugging.

It helped us write code for data processing and visualizations without having to build every component from scratch. This allowed us to spend more time exploring the model's behavior.

ChatGPT was particularly useful for suggesting follow-up analyses. For example, after observing frequent confusion between History and Biographies & Memoirs, we investigated whether detected faces were associated with this error pattern.

Similarly, we investigated whether darker Romance covers were more frequently classified as Mystery, Thriller & Suspense.

These experiments helped us move from general observations to measurable research questions.

Another useful aspect was the interactive workflow. We could share errors, unexpected results, or visualizations, ask for explanations, and improve the code step by step.

AI assistance was also helpful when responding to the midpoint feedback. It supported the implementation of hierarchical clustering and the creation of visual examples that connected quantitative findings with actual book covers.

## 3. Challenges and Limitations

Not every AI suggestion worked immediately.

Some code needed modifications to fit our notebook, existing variables, package versions, and file structure.

For example, after moving the dashboard and prediction data into separate folders, we had to adjust the file paths.

During the additional analysis, we also encountered a compatibility issue between Seaborn and Matplotlib. Resolving this required updating the environment rather than changing the experimental methodology.

Another challenge was interpreting the results correctly. ChatGPT could suggest plausible explanations for classification patterns, but these explanations were not always supported by the data.

For example, the association between detected faces and Biography predictions does not prove that CLIP specifically uses faces when making its decisions.

We also learned that more complex approaches are not necessarily better. In our six-genre experiment, descriptive prompts reduced classification accuracy compared with neutral prompts.

Similarly, hierarchical clustering produced exactly the same genre ordering as the original confusion matrix. Rather than changing the method to obtain a different visualization, we retained the result and interpreted what it actually showed.

These experiences demonstrated that AI-generated suggestions should be treated as starting points rather than final solutions.

## 4. How We Verified AI Outputs

We did not rely only on ChatGPT's explanations.

We executed the generated code, inspected the visualizations, checked numerical results, and compared the findings with our research questions.

When something did not work, we provided the error messages or outputs and investigated the suggested corrections.

We also used fixed random seeds to make dataset sampling and the selection of visual examples reproducible.

During the additional analysis, we verified that hierarchical clustering preserved the original predictions and classification accuracy.

We deliberately included counterexamples in our visual analysis. For instance, some dark Romance covers were classified correctly, while some bright Romance covers were incorrectly classified as Thriller.

We also identified a book cover containing a prominent portrait that was not recognized by the automatic face detector.

These examples helped us recognize the limitations of our feature extraction methods and avoid overly simplified explanations of model behavior.

For confidence analysis, we distinguished between CLIP's softmax scores and calibrated probabilities of correctness.

Verification was an essential part of our workflow. AI assistance helped generate possible approaches, but the experimental results determined which interpretations were appropriate.

## 5. How GenAI Influenced Our Research

ChatGPT influenced both our workflow and the direction of our investigation.

It helped us move from general classification performance to more specific questions about systematic errors, visual characteristics, prompt sensitivity, and model reliability.

The prompt comparison experiment was particularly interesting because descriptive prompts produced worse overall accuracy and changed approximately 40% of predictions in our six-genre experiment.

This encouraged us to investigate not only overall accuracy but also corrected predictions, newly introduced errors, and changes in genre-specific performance.

AI assistance also helped us organize the results into an interactive dashboard, making it easier to explore individual errors alongside overall statistics.

The additional analysis following the midpoint feedback further demonstrated the usefulness of combining quantitative results with qualitative examples.

However, the final decisions about which experiments to conduct, which results to include, and how cautiously to interpret them remained ours.

## 6. Comparison of AI-Aided and Human-Only Approaches

### 6.1 Research Scope and Methodology

Both pairs investigated the same pretrained CLIP ViT-B/32 model and used the BookCover30 dataset.

However, the pairs independently developed their experimental workflows and selected different evaluation settings.

The AI-aided pair focused on a balanced subset of 3,000 book covers from six selected genres. This narrower scope allowed for a detailed investigation of specific confusion patterns and visual characteristics.

The human-only pair evaluated 5,700 book covers from the test split across all 30 genres. This provided a broader assessment of CLIP's zero-shot classification performance.

The pairs also used different neutral and descriptive prompt formulations.

| Aspect | AI-aided pair | Human-only pair |
|---|---|---|
| Model | CLIP ViT-B/32 | CLIP ViT-B/32 |
| Dataset | BookCover30 | BookCover30 |
| Dataset split | Training | Test |
| Number of covers | 3,000 | 5,700 |
| Number of genres | 6 | 30 |
| Research focus | Detailed model behavior analysis | Broad classification evaluation |
| Visual analysis | Confusion matrices, visual features, prompt sensitivity, confidence, and individual examples | Confusion matrices, prompt comparison, confidence, and classification performance |
| Implementation | Generative AI-assisted development | Independent implementation without Generative AI |

The two approaches therefore provide complementary perspectives on the same model.

### 6.2 Comparison of Experimental Results

| Metric | AI-aided pair | Human-only pair |
|---|---:|---:|
| Neutral prompt accuracy | 62.33% | 32.47% |
| Descriptive prompt accuracy | 52.30% | 33.42% |
| Accuracy change | -10.03 percentage points | +0.95 percentage points |
| Changed predictions | 1,199 | 2,613 |
| Prediction change rate | 39.97% | 45.84% |

The AI-aided experiment achieved higher absolute classification accuracy. However, this difference cannot be attributed directly to the use of Generative AI.

The human-only pair evaluated a larger dataset with 30 candidate genres instead of six. The dataset splits, selected images, and prompt formulations also differed.

Therefore, the results do not constitute a controlled comparison of the effect of Generative AI assistance on classification accuracy.

An interesting shared finding is that both pairs observed substantial prompt sensitivity.

Changing the prompt formulation affected approximately 40% of predictions in the AI-aided experiment and approximately 46% in the human-only experiment.

However, descriptive prompts affected overall accuracy differently. They reduced accuracy in the AI-aided experiment but slightly improved it in the human-only experiment.

This suggests that the usefulness of descriptive prompts depends on the specific wording and evaluation setting, rather than descriptive prompts being universally better or worse.

### 6.3 Comparison of Research Workflows

The AI-assisted workflow allowed us to quickly explore additional research directions, implement multiple experiments, and develop an interactive dashboard.

ChatGPT was especially useful for moving from an observed confusion pattern to a measurable hypothesis and a corresponding visualization.

The human-only workflow demonstrated that a systematic CLIP evaluation could also be implemented independently. It included dataset validation, model setup, prediction generation, confidence analysis, and prompt comparison.

The broader category coverage of the human-only analysis was an important complementary contribution to the project.

While our AI-assisted workflow helped us investigate selected patterns in greater detail, the human-only workflow provided a wider view of classification behavior across the complete category space.

Both approaches required technical understanding, implementation decisions, debugging, and interpretation of experimental results.

AI assistance did not remove the need to understand the model or verify the generated code.

### 6.4 Advantages and Limitations of Both Approaches

| Aspect | AI-aided approach | Human-only approach |
|---|---|---|
| Experiment design | Rapid generation of possible research directions | Independently developed research questions and experimental decisions |
| Implementation | Assistance with code generation and debugging | Direct implementation and debugging by the researchers |
| Exploration | Multiple targeted follow-up experiments | Broader evaluation across the full category space |
| Visualizations | Detailed feature analysis, individual examples, and interactive dashboard | Classification and prompt comparison visualizations |
| Main strengths | Rapid iteration and targeted exploration | Independent implementation and broader evaluation scope |
| Main limitations | Generated code and interpretations require verification | The completed analysis covers fewer targeted visual-feature investigations |

We did not systematically measure implementation time, debugging effort, or the number of iterations required by each pair.

Therefore, although the AI-aided pair experienced AI assistance as helpful for saving time, we cannot quantitatively conclude that one workflow was faster or more efficient than the other.

The comparison is primarily based on the documented workflows, experimental scope, and resulting research artifacts.

### 6.5 What We Learned from Comparing Both Pairs

The comparison showed that using Generative AI does not automatically lead to better research results.

The research scope, experimental design, evaluation methodology, and quality of verification remain important regardless of whether AI assistance is used.

Both pairs independently identified prompt sensitivity as an important limitation of CLIP, despite using different datasets and prompt formulations.

The different research approaches also complemented each other. The human-only pair provided a broader evaluation, while the AI-aided pair investigated specific behavioral patterns in greater detail.

Combining both perspectives gave us a more complete understanding of the model than either analysis alone.

## 7. What We Would Do Differently

If we repeated this project, we would define our research questions and evaluation criteria more clearly before implementing the experiments.

We would also agree on a common evaluation setting between the two pairs, including:

- The same dataset split.
- The same image subset.
- The same candidate genres.
- The same initial prompt templates.
- Comparable evaluation metrics.

This would make the experimental results more directly comparable and reduce the influence of differences in experimental design.

To evaluate the impact of Generative AI assistance more systematically, we would also document the time spent on implementation, debugging, experimentation, and interpretation.

We would organize our code and files earlier to avoid integration problems later.

When using ChatGPT, we would provide more context about our existing code and ask for smaller changes instead of large code blocks. This would make the suggestions easier to test and integrate.

Finally, we would document important AI interactions throughout the project rather than reconstructing them afterwards.

## 8. Implications for Phase II

In Phase II, the pairs switch roles between the AI-aided and human-only tracks.

We aim to apply the lessons learned during Phase I by improving experiment documentation, defining clearer evaluation criteria, and distinguishing observed results from possible explanations.

## 9. Conclusion

Using ChatGPT was helpful for our project, especially for coding, debugging, visualization, and exploring new research directions.

At the same time, we learned that AI-generated code and interpretations require careful verification. Some suggestions needed corrections, and not every proposed approach improved our results.

The comparison with the human-only pair demonstrated that both workflows can produce valuable research contributions.

The AI-aided and human-only approaches differed in their experimental scope and depth of analysis, but both identified important limitations of CLIP's zero-shot classification behavior.

Our findings do not establish that Generative AI assistance leads to better model performance or better research quality. Instead, they demonstrate how AI assistance can support research when combined with independent reasoning, experimental validation, and critical interpretation.

Our main takeaway is that **Generative AI is most useful as a collaborative assistant when we actively test its suggestions, question its explanations, and make our own research decisions.**

## Related Documents

- [Phase I AI-aided research report](reports/Report_phase1-ai-aided-pair.md)
- [Phase I AI-aided notebook](notebooks/phase1-ai-aided-pair.ipynb)
- [Phase I human-only notebook](notebooks/phase1-human-only.ipynb)
- [Combined Phase I progress report](notebooks/phase1-progress-report.ipynb)
- [Phase I AI interaction log](ai-interactions/phase1-ai-interactions.md)
