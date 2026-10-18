# DevSoc AI/ML Module 0 (2026-27)

Two tasks: calling an LLM API from Python, and building linear regression from scratch with NumPy.

## Repository structure
```
ai_ml-module0/
├── README.md
├── .gitignore
├── task1_llm_api/
│   ├── llm_query.py
│   ├── text.txt
│   ├── requirements.txt
│   └── outputs/gemini_response_<date>_<time>.json
└── task2_linear_regression/
    └── linear_regression.ipynb
```

## Task 1: LLM API script (`task1_llm_api/`)
`llm_query.py` reads the questions in `text.txt`, sends them to Google's Gemini model
through its API, and saves the questions and answers to a timestamped JSON file
(`outputs/gemini_response_<date>_<time>.json`).

The code is split into small, documented functions (`read_prompt`, `ask_gemini`, `save_json`, `main`).
Every run writes a new, uniquely named file instead of overwriting the last one.

### How to run
1. `pip install -r requirements.txt`
2. Get a free API key from Google AI Studio and set it: `export GEMINI_API_KEY="your_key"`
3. `python3 llm_query.py`

The key is read from an environment variable and is never stored in the code.

## Task 2: Linear regression from scratch (`task2_linear_regression/linear_regression.ipynb`)
Predicts house `SalePrice` from 7 features using only NumPy: one-hot encoding of `Utilities`,
min-max scaling to [0, 1], MSE loss, gradients and gradient descent.

| | Value |
|---|---|
| Features after one-hot encoding | 8 |
| Parameters learned | 9 (8 weights + 1 bias) |
| Learning rate / epochs | 0.5 / 5000 |
| Train MSE (scaled) | 0.0039 |
| Test MSE (scaled) | 0.0057 |

Notes:
- The default settings (lr 0.02, 1000 epochs) were too slow (loss stayed around 0.07, worse than guessing the average price), so I tuned them. A learning rate of 1.0 made the loss blow up.
- The provided test-loading cell filled the one-hot `Utilities` columns with zeros, so I rebuilt them in the next cell and matched the training column order.
- The test set is scaled with the **training** min/max, and predictions are converted back to prices with the training `SalePrice` min/max.

## What I learned
- **API and API key:** an API lets my code send a request to another service and get a reply back. The API key is my password for that service, so it stays out of the code and out of GitHub (I read it from an environment variable).
- **JSON and file I/O:** I read a text file, then saved structured data with Python's `json` module. Naming output files with a timestamp avoids overwriting earlier results.
- **Linear regression:** a model is a weighted sum of the features plus a bias. "Learning" means adjusting the weights to reduce the loss (MSE) using gradient descent.
- **Scaling:** features with very different ranges are squeezed into [0, 1]. The test set must use the training min/max, because the model learned in training units, and using test data would leak information.
- **Learning rate:** too small and training is very slow, too big and the loss blows up. Tuning it from 0.02 to 0.5 took the loss from 0.07 to 0.0039.
- **Train vs test:** the test loss (0.0057) is higher than the train loss (0.0039), because the weights were fitted to the training houses.
- **Debugging:** I ran into a retired model name, an overloaded server (503), a missing virtual environment, and a bug in the provided test cell, and fixed each one.

*I used an AI assistant (Claude) to help me learn the concepts and debug errors, and I ran and checked every step myself.*
