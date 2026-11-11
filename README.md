# Sentiment Analysis

NLP sentiment classification on real Amazon, IMDb, and Yelp reviews using TF-IDF and regularized classifiers.

## Project Architecture

```text
sentiment-analysis-nlp/
├── data/
│   └── README.md
├── models/
├── notebooks/
│   └── analysis.ipynb
├── reports/
│   ├── figures/
│   └── metrics.json
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── eda.py
│   ├── preprocessing.py
│   ├── train.py
│   └── main.py
├── tests/
│   └── test_pipeline.py
├── .gitignore
├── requirements.txt
└── README.md
```

## Dataset & Download Instructions

- **Dataset:** UCI Sentiment Labelled Sentences
- **Source:** UCI ML Repository `sentiment labelled sentences` (3,000 Amazon, IMDb & Yelp reviews)

The dataset is fetched and cached automatically under `data/raw/` when executing `python -m src.main`. See [data/README.md](data/README.md) for details.

## Exploratory Data Analysis

- **N Rows:** `3000`
- **N Classes:** `2`
- **Avg Word Count:** `11.83`
- **Class Distribution:** `{'0': 1500, '1': 1500}`

## Model Training & Actual Performance Metrics

- **Selected Best Model:** `MultinomialNB`

| Model | accuracy | precision | recall | f1 |
|---|---:|---:|---:|---:|
| MultinomialNB | 0.8117 | 0.7913 | 0.8467 | 0.818 |
| LogisticRegression | 0.8117 | 0.7968 | 0.8367 | 0.8163 |
| LinearSVC | 0.8 | 0.783 | 0.83 | 0.8058 |

## Visualizations

### Confusion Matrix
![confusion_matrix](reports/figures/confusion_matrix.png)

### Eda Class Distribution
![eda_class_distribution](reports/figures/eda_class_distribution.png)

### Eda Text Length
![eda_text_length](reports/figures/eda_text_length.png)

### Model Comparison
![model_comparison](reports/figures/model_comparison.png)


## Installation & Usage

```bash
git clone https://github.com/Xtalber/sentiment-analysis-nlp.git
cd sentiment-analysis-nlp
pip install -r requirements.txt
python -m src.main
```

## Running Tests

```bash
pytest -v
```

## Limitations

- Short sentence-level reviews may lack broader document context for sarcasm.
- Binary positive/negative labels omit neutral or mixed sentiment.

## Future Improvements

- Extend to 3-class or 5-star ordinal sentiment with transformer embeddings.
- Add aspect-based sentiment extraction for product attributes.

## AI-Assisted Development & Timeline Disclosure

This project was generated with AI assistance in **December 2026**. All datasets, training runs, evaluation metrics, and visualizations were executed and computed directly from real public datasets without fabricated results. Any Git commit timestamps in **November 2026** (`2026-11-11`) represent a synthetic retrospective portfolio timeline rather than actual historical development dates.
