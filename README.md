# MLOps Lab 6 – Handwritten Digits API with FastAPI

Lab Assignment 6 for MLOps (IE-7374), Northeastern University.

Based on API_Labs/FastAPI_Labs from the course repo: https://github.com/raminmohammadi/MLOps

## What this project does

This project reads a handwritten digit from a tiny 8x8 picture and tells you which digit (0 to 9) it is. The picture is sent as 64 pixel values, each from 0 to 16, using the scikit-learn digits dataset (1,797 images). A training script compares three models, keeps the best one, and saves it only if it scores well enough on a test set it never learned from. The best model was an SVM, which scored 98% accuracy on the test set. A FastAPI app then serves the saved model with endpoints for health, model information, a single prediction and a batch of predictions. The app is strict: anything wrong in a request is rejected with a clear error instead of being fixed or guessed.

## Customizations I Made

Compared to the original lab, which trains one decision tree on Iris and serves it with a single `/predict` endpoint:

- **Dataset:** Replaced Iris with the digits dataset built into scikit-learn. It has 64 inputs instead of 4 and 10 classes instead of 3, so a request now holds a list of 64 pixels. Before training, the data is checked for missing, infinite, negative or too-large values, wrong labels, too few images in a class, and the same image appearing with two labels. Training stops with a clear error if anything is wrong.
- **Split first, no leakage:** The data is split into train and test before anything learns from it. The original split the data but never used the test part, so the model was never scored. In mine, the scaler and every model learn from the training part only, and the test part is used once at the end for the final score.
- **Scaler and model saved together:** The scaler is inside one saved pipeline with the model, so the API can never send unscaled pixels to the model. The original saved only the bare model, with nowhere to keep a preprocessing step. This is the same kind of bug I found in the Docker lab, where the scaler was never saved.
- **Three models compared:** Logistic regression, an SVM and a random forest are compared with 5-fold cross-validation on the training part only, and the best one is kept. The SVM's probabilities come from a calibration step. The prediction is always the most probable class, so the prediction and the probabilities can never disagree.
- **Quality gate:** If the final test accuracy is below `MIN_TEST_ACCURACY` (default 0.95), training stops with an error and saves nothing. A model that crashes during training also stops the whole run, instead of being scored as "not a number".
- **More endpoints:** The original had a health ping at `/` and `/predict`, which returned only a class number. Mine has `/health`, `/model-info` (model name, version, test scores, the 64 feature names with their ranges, the input range and the batch limit), `/predict` (the digit, the confidence and the probability of every digit) and `/predict/batch` (many images at once, up to `MAX_BATCH_SIZE`, default 100).
- **Strict input checks:** The original used plain Pydantic floats, which quietly accept the text "5.1", turn `true` into 1.0, accept NaN and infinity, accept any size of number, and ignore unknown fields. Mine uses strict Pydantic types. The API rejects missing fields, unknown fields, text such as "5", "1_0" or "1e2", true and false, null, NaN, infinity, numbers outside 0 to 16, numbers too big for a float, a wrong number of pixels, empty batches, too-large batches and bodies that are too big. A bad image inside a batch rejects the whole batch and the error names its position, for example `body.samples.2.pixels.10`.
- **One error format:** Every error uses the same JSON shape, with a code, a message and a list of problems, and the correct status code: 400 for broken JSON, 413 for a body that is too large, 415 for a body that is not JSON, 422 for invalid input, 404 and 405 for wrong routes and methods, and 500 for real server faults. The error never repeats back what was sent, and a 500 never shows internal details. The original wrapped everything in `except Exception` and returned the raw error text with a 500, which hid real mistakes and leaked internals.
- **Missing model fails clearly:** The original loaded the model file from disk on every request, with a path (`../model/iris_model.pkl`) that only worked if you started from inside `src/`. A missing file showed up later as a confusing 500 error. Mine loads the model once when the app starts and checks it: the files exist, the file matches its fingerprint, the scikit-learn version matches, the features match, the scaler is inside, and one test prediction works. If anything is wrong, the app refuses to start with a message that says what to do.
- **Configurable port:** The original had no port setting. Mine reads `PORT` (default 8000), and also `HOST`, `MODEL_DIR`, `MIN_TEST_ACCURACY` and `MAX_BATCH_SIZE`. A value that is set but invalid is an error, never replaced by a default. If the port is already taken, the app says so and suggests another one.
- **Fixed the run commands:** The original README gives two different commands (`uvicorn app:main` and `uvicorn main:app`), and the first one is wrong. Its imports and paths only work from inside `src/`. Mine runs from the project folder with `python -m src.train` and `python -m src.main`, and paths no longer depend on where you start.
- **Pinned libraries:** The original pins two libraries and installs `fastapi[all]`. Mine pins every library, including the ones installed behind the scenes, and keeps the packages for tests and screenshots in a separate file. The trained model is not committed, because it is rebuilt with one command and a saved model only works with the scikit-learn version that made it.
- **Tests:** The original has no tests. Mine has 248 pytest tests using FastAPI's `TestClient`. They cover every endpoint, normal requests, every kind of bad input above, the data checks, the training script, the quality gate, the model checks at startup, the settings, and the port problems. A fuzz test sends over 2,000 random bad requests to `/predict` and `/predict/batch`, including random bytes and broken JSON, plus 150 random paths and methods, and checks that the answer is always a clean error and never a 500. I also broke the code on purpose in several ways (turning off strict mode, the batch limit, the size limit and the quality gate, and fitting the scaler on all the data) and checked that the tests failed each time.
- **Audit of my own code:** A final read-through found that cross-validation would turn a crashed fold into "not a number" and carry on, that class labels were read from a file instead of from the model itself, and that a missing field in the metadata would quietly show up as null. I fixed all three and added tests for them.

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

All 248 tests pass.

8. To see the quality gate block a weak model, ask for an accuracy that no model can reach. This trains into a temporary folder, so your real model is untouched:
```
MODEL_DIR=/tmp/gate_demo MIN_TEST_ACCURACY=1 python -m src.train
```

![The quality gate blocking a model](screenshots/5-quality-gate-blocks-model.png)

Training fails with an error, the exit code is 1, and the output folder is never created.

9. To see the missing-model error, run `MODEL_DIR=/tmp/empty python -m src.main`. The app stops and tells you to train the model first.

## What I Learned

I learned that the most important part of an API is what it refuses. By default, Pydantic is helpful in a way that hides mistakes: it turns the text "5" into a number and `true` into 1.0, and it ignores fields it does not know. Strict types, a fixed range, a size limit and a clear error for every case mean the model only ever sees input I decided is valid. I also learned that a lot of silent failures live in the small defaults of libraries, such as cross-validation turning a crash into "not a number", or an SVM whose prediction can disagree with its own probabilities. Writing the fuzz test and breaking my own code on purpose showed me which checks were really working. Finally, I learned that anything the model needs at prediction time, like the scaler, has to be saved together with it, and that the app should check this at startup and refuse to run if anything is off.
