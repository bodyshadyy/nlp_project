# Project 4: Text Summarizer

**Student names:** شروق أحمد فاروق إبراهيم، عبدالرحمن شادي
**Course:** Advanced Machine Learning

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/bodyshadyy/nlp_project/blob/main/Practical.ipynb)

📄 Full documentation: [NLP Documentation.pdf](NLP%20Documentation.pdf)

## 1. Problem

Reading long articles takes time. This project makes a shorter version of an article by choosing its most important sentences. The sentences are copied from the article without rewriting (extractive summarization).

- **Input:** an English article and the number of sentences.
- **Output:** the chosen sentences, in their original order.

## 2. Dataset

**BBC News Summary:** real BBC news articles from 2004–2005, each with an extractive reference summary. After removing repeated articles, 2059 articles were used: 1647 for training and 412 for testing.

The notebook downloads the dataset automatically from [this repository](https://github.com/kysgattu/Evaluating-Cross-Domain-Adaptability-Of-Text-Summarizer-News-Article-Summarization).

## 3. NLP pipeline

1. Split the article into sentences.
2. Convert to lowercase and split into words (tokenization).
3. Remove stop words.
4. Represent each sentence with TF-IDF.
5. Measure the similarity between sentences with cosine similarity.

## 4. Methods and their weaknesses

| Method | Idea | Weakness |
|---|---|---|
| **Lead** | Takes the first sentences | Ignores the content |
| **TextRank** | A sentence similar to many others is important | Does not learn from data |
| **Logistic Regression (improvement)** | Learns from 6 sentence features | Simple linear model; does not understand meaning |

The six features are: TextRank score, position in the article, length, TF-IDF weight, word frequency score, and the rank of that frequency score. During training, a sentence is labelled 1 if it appears in the reference summary and 0 otherwise.

## 5. Evaluation

**ROUGE-1** compares the words of the produced summary with the words of the reference summary. **ROUGE-2** compares pairs of consecutive words.

- **Precision:** the share of the produced words that are in the reference summary.
- **Recall:** the share of the reference words that the summary captured.
- **F1:** a balance between precision and recall. It is reported here as Summary Accuracy (ROUGE-1 F1).

All methods choose the same share of sentences (41%, learned from the training data).

## 6. Results on the test set (%)

| Method | Summary Accuracy (ROUGE-1 F1) | ROUGE-1 Precision | ROUGE-1 Recall | ROUGE-2 F1 |
|---|---|---|---|---|
| Lead | 62.6 | 67.9 | 59.1 | 49.6 |
| TextRank | 81.7 | 83.0 | 81.1 | 75.4 |
| Logistic Regression | 81.7 | 84.6 | 79.8 | 75.5 |

## 7. Comparison

Both TextRank and Logistic Regression are far better than Lead. Compared with TextRank, Logistic Regression raises precision (83.0 → 84.6) but lowers recall (81.1 → 79.8), so the F1 score is the same (81.7). The improvement is therefore limited to precision.

## 8. Interface

The interface was built with **Gradio**. The user writes an article or chooses one from the dataset, sets the number of sentences and the method, and gets the summary with the chosen sentences highlighted. It also shows statistics (sentences and words before and after) and, for dataset articles, the reference summary.

## 9. Limitations

The project requires extractive summarization: the system gives each sentence a score and copies the highest-scoring sentences from the article as they are. This approach has these drawbacks:

- It does not understand the meaning of the article.
- It cannot write the summary in its own words or rephrase sentences.
- It cannot combine ideas from different sentences.
- The summary may not flow naturally.
- The reference summaries in the dataset are also selected sentences, not summaries written from a person's understanding.

### Better approach (improvement): Abstractive summarization

We should use abstractive summarization. It writes new sentences based on the meaning of the text, which is closer to how people summarize. It can be built with a model such as BART or T5 and trained on human-written summaries. It needs more computing power and its output must be checked, because it can add information that is not in the article.

### Other limitations

1. It may select sentences that repeat the same information, because it does not check them against each other.

## 10. How to run

Open [`Practical.ipynb`](Practical.ipynb) in Google Colab (badge above) or Jupyter and run all cells. The first cell installs the dependencies (`rouge-score`, `gradio>=6`) and downloads the dataset; the last cell launches the Gradio interface.

Main libraries: pandas, NumPy, scikit-learn, NetworkX, rouge-score, Gradio, Matplotlib.
