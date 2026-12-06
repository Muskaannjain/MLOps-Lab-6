# MLOps Lab 6 – Handwritten Digits API with FastAPI

Lab Assignment 6 for MLOps (IE-7374), Northeastern University.

Based on API_Labs/FastAPI_Labs from the course repo: https://github.com/raminmohammadi/MLOps

## What this project does

This project reads a handwritten digit from a tiny 8x8 picture and tells you which digit (0 to 9) it is. The picture is sent as 64 pixel values, each from 0 to 16, using the scikit-learn digits dataset (1,797 images). A training script compares three models, keeps the best one, and saves it only if it scores well enough on a test set it never learned from. The best model was an SVM, which scored 98% accuracy on the test set. A FastAPI app then serves the saved model with endpoints for health, model information, a single prediction and a batch of predictions. The app is strict: anything wrong in a request is rejected with a clear error instead of being fixed or guessed.

## Customizations I Made

Compared to the original lab, which trains one decision tree on Iris and serves it with a single `/predict` endpoint:

- **Dataset:** Replaced Iris with the digits dataset built into scikit-learn (64 inputs and 10 classes instead of 4 and 3). The data is checked before training for missing, infinite or out-of-range values, wrong labels and conflicting duplicates, and training stops with a clear error if anything is wrong.
- **No leakage, one saved pipeline:** The data is split first, and the scaler and every model learn from the training part only. The scaler is saved inside one pipeline with the model, so the API can never send unscaled pixels to it. The original split the data but never used the test part, and saved only the bare model. This is the same kind of bug I found in the Docker lab, where the scaler was never saved.
- **Three models and a quality gate:** Logistic regression, an SVM and a random forest are compared with cross-validation on the training part, and the best one is kept. If its test accuracy is below `MIN_TEST_ACCURACY` (default 0.95), training stops with an error and saves nothing. The original trained one tree and never scored it.
- **More endpoints:** The original had a health ping and a `/predict` that returned only a class number. Mine has `/health`, `/model-info` (model name, version, scores, feature names and ranges), `/predict` (the digit and the probability of every digit) and `/predict/batch` (up to `MAX_BATCH_SIZE`, default 100).
- **Strict input checks:** The original used plain Pydantic floats, which quietly accept the text "5.1", turn `true` into 1.0, accept NaN and infinity, and ignore unknown fields. Mine uses strict types and rejects missing or unknown fields, text such as "5", "1_0" or "1e2", true and false, null, NaN, infinity, numbers outside 0 to 16, a wrong number of pixels, empty or too-large batches, and bodies over the size limit, including chunked uploads that do not say their size. A bad image in a batch rejects the whole batch, and the error names its position.
- **One error format:** Every error has the same JSON shape (a code, a message and a list of problems) with the correct status code, and it never repeats back what was sent. The original wrapped everything in `except Exception` and returned the raw error text with a 500, which hid real mistakes and leaked internals.
- **Fails clearly and runs anywhere:** The original read the model file on every request, using a path (`../model/iris_model.pkl`) that only worked from inside `src/`, and a missing file showed up as a confusing 500. Mine loads and checks the model once at startup and refuses to start with a clear message if anything is wrong. The port comes from `PORT`, and the app says so if the port is already taken, for IPv4 and IPv6 addresses alike. I also fixed his README, which gives two different run commands (`uvicorn app:main` and `uvicorn main:app`), and the first one is wrong.
- **Pinned libraries:** The original pins two libraries and installs `fastapi[all]`. Mine pins every library, and the trained model is not committed, because a saved model only works with the scikit-learn version that made it.
- **Tests:** The original has no tests. Mine has 262 pytest tests using FastAPI's `TestClient`, covering every endpoint, every kind of bad input above, training, the quality gate, startup checks and port problems. A fuzz test sends over 2,000 random bad requests and checks the answer is always a clean error and never a 500. I also broke the code on purpose in several ways and checked that the tests failed each time, and a final read-through of my own code found and fixed three silent failures (a crashed cross-validation fold scored as "not a number", class labels read from a file instead of the model, and a missing metadata field showing up as null).

## How To Run

1. In the project folder, create and activate a virtual environment and install the libraries:
```
python3 -m venv venv
source venv/bin/activate
pip install -r requirements-dev.txt
```
2. Train the model. This prints the comparison and saves the best model to `model/`:
```
python -m src.train
```
3. Start the API:
```
python -m src.main
```
4. Open http://127.0.0.1:8000/docs. If port 8000 is busy, run `PORT=8001 python -m src.main` and open http://127.0.0.1:8001/docs instead.

![The docs page](screenshots/1-docs-page.png)

The interactive docs page lists all four endpoints.

5. In the docs, open `POST /predict`, click "Try it out" and then "Execute". The box is already filled with a real image of a zero.

![A successful prediction](screenshots/2-predict-success.png)

A valid image returns the predicted digit, the confidence and the probability of every digit.

6. Change one value to the text "5" and another to 17, then execute again.

![A rejected request](screenshots/3-predict-rejected.png)

The bad input is rejected with a 422 error that names both problems.

7. Run the tests:
```
pytest
```

![All tests passing](screenshots/4-all-tests-passing.png)

All 262 tests pass.

8. To see the quality gate block a weak model, ask for an accuracy that no model can reach. This trains into a temporary folder, so your real model is untouched:
```
MODEL_DIR=/tmp/gate_demo MIN_TEST_ACCURACY=1 python -m src.train
```

![The quality gate blocking a model](screenshots/5-quality-gate-blocks-model.png)

Training fails with an error, the exit code is 1, and the output folder is never created.

9. To see the missing-model error, run `MODEL_DIR=/tmp/empty python -m src.main`. The app stops and tells you to train the model first.

## What I Learned

I learned that the most important part of an API is what it refuses. By default, Pydantic is helpful in a way that hides mistakes: it turns the text "5" into a number and `true` into 1.0, and it ignores fields it does not know. Strict types, a fixed range, a size limit and a clear error for every case mean the model only ever sees input I decided is valid. I also learned that a lot of silent failures live in the small defaults of libraries, such as cross-validation turning a crash into "not a number", or an SVM whose prediction can disagree with its own probabilities. Writing the fuzz test and breaking my own code on purpose showed me which checks were really working. Finally, I learned that anything the model needs at prediction time, like the scaler, has to be saved together with it, and that the app should check this at startup and refuse to run if anything is off.
