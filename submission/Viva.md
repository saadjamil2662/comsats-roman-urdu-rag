# Viva guide for the three retrieval methods

## A 30-second introduction

Students often type Urdu in Latin letters, while university policies use English. I compared three ways of finding the right English passage for a Roman Urdu question. The system sends the best three passages to Qwen for a bilingual answer with citations. I measured how often the evidence gets through, how quickly the search runs and how much informal spelling affects retrieval.

## Demonstrate one real question

Open the app. Show the full question first, then choose the chat version and press Compare all three.

- H14 asks “UAPSC ko apni findings aur recommendations kitne din mein head ko deni hoti hain?”
- H14N asks “uapsc fndngs head ko ktne din me deni hn?”
- Both target Plagiarism:p14:0. The committee has 60 days. The policy was outside project fine-tuning.

| Method | Full spelling | Chat spelling | What to explain |
|---|---:|---:|---|
| C | 1 | 2 | The cross-encoder moved the passage down one place. |
| D | 2 | 2 | The passage stayed in the same position. |
| E | 1 | 2 | Fusion still gave the generator the evidence. |

A lower rank number is better. All six results place the passage in the top three. This example illustrates the mechanism. Use the 46 matched pairs for claims about spelling. The app labels recorded answers and fresh local searches separately.

## C explained as a two-stage search

BM25 scores shared words, giving uncommon terms more influence. The E5 encoder converts the question into a numerical vector. FAISS finds similar passage vectors. Each method supplies up to 50 candidates. A result at rank r contributes 1/(60+r) to its combined score. This lets us combine positions when the original scores use different scales.

The top 15 form the shortlist. A multilingual MiniLM cross-encoder puts the question and one passage into the same transformer input. Attention can connect individual words on both sides. The model emits one relevance score per pair. Sorting those scores gives the final order. It cannot recover a target outside its shortlist.

For each synthetic question, the reranker dataset has one positive and three high-ranking alternatives treated as negatives. With 52,200 questions that makes 208,800 labels before splitting. Binary cross-entropy trains the model to assign high scores to positives and low scores to negatives. A hard negative can be a passage about an appeal deadline when the question asks about the reporting deadline. Some alternatives might be valid, a source of label noise.

## D explained as spelling-aware search

First, contrastive training teaches multilingual E5 to match questions to the right passages. Other passages in the batch act as distractors. Then D keeps the 242 training passage vectors fixed and adapts the query encoder. For 46,565 training pairs, a clean query and its noisy variant share a target. We shorten words and drop vowels or characters to imitate informal typing.

The loss combines cross-entropy over 50 times the normalized similarity scores and 0.5 times the average of one minus the cosine similarity of the two queries. The first term teaches the correct destination. The second encourages spelling variants to stay close. Consistency alone could make every question look alike. Retrieval loss discourages that failure.

At inference D embeds the question once. A single FAISS search compares it against 292 indexed passages. The training pairs add no extra spelling-generation step at runtime. D still makes mistakes when abbreviations are ambiguous.

## E explained as a weighted vote

Four lists contribute internally. Two are C and D. The others come from original and domain-tuned E5. The system presents only the fused result as E. Removing an internal list changes the learned feature vector and requires recalibration.

For each list we record its best score, the gap to second place, the gap to fifth place and how many lists share its first result. That gives 16 features. Question length and vowel fraction make 18. The code standardizes them and fits four logistic regression models on 592 separate clean/noisy calibration pairs, or 1,184 inputs. Each model estimates whether its list ranks the target first. All four see the same 18 features.

A passage at rank r receives p²/(10+r) from a list with confidence p. At rank 2, a list with p = 0.8 gives about 0.0533. A list with p = 0.4 gives about 0.0133. Squaring the confidence gives the more confident list four times the influence in this example. Sum all contributions and sort. Confidence estimates can be wrong, especially when models share the same error.

## Numbers to defend

- The experiment used 52,200 pairs, with 46,980 fitting questions, 4,620 validation questions and 600 reserved for calibration. Filtering left 592 calibration pairs.
- We selected these methods after comparing three-passage recall in a broader study. These results reuse the original benchmark. There is no fresh independent confirmation set.
- Three methods times 185 questions gives 555 evaluation records. The 139 clean questions and 46 noisy variants represent 139 distinct intents.
- C found the target first 124 times. D and E each retrieved 166 of 185 targets in the top five. E reached 158 of 185 in the top three, ten more than C.
- On the same 46 questions, C fell from 44 to 29 top-five hits with noisy spelling. D and E each went from 42 to 37.
- The two reserved documents supplied 40 questions. All methods found 35 targets in their top five. D led on this subset at three passages with 32, followed by E with 31 and C with 29.
- Timings measure retrieval on Modal. They exclude answer generation and differ from laptop performance.

## Questions to expect

**Why three passages?** This is the context budget used in the experiment. Recall@3 measures how often the labeled evidence reaches Qwen. Testing other budgets would be a useful ablation.

**Is 85.4% answer accuracy?** No. The metric checks passage presence. A generator can misread a retrieved rule, and a different passage can also contain the correct answer.

**Why can C win first place while E wins at three?** A method can miss first place but put many targets second or third. C had 124 first-place hits and 24 more at ranks two and three. E had 117 first-place hits and 41 more at ranks two and three.

**What counts as unseen?** Neither reserved PDF participated in project fine-tuning, mining or calibration. Both entered the index before evaluation. Related topics may occur elsewhere, and the foundation models' prior exposure is unknown.

**What would improve the study?** Collect real student queries, let independent bilingual reviewers mark all valid passages and answer quality, and test additional policy documents. The current questions are AI-authored and Qwen also graded answer support.

