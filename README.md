# Freight rate prediction

Predicts the posted rate of 12,000 freight loads from November and December 2025, using labelled loads from January to October.

On a September-October holdout, the average error on normal loads is 1.5% ($36). See `report.docx` for the validation approach and results.

## Run it

Needs Python 3.12 or newer. The input files go in `data/`, with the names listed below.

```bash
python -m pip install -r requirements.txt
python main.py
python score.py --predictions validation_predictions.csv --december-predictions december_predictions.csv
```

`python main.py` takes about a minute. Add `--skip-cv` to skip validation and only write the predictions. With [uv](https://docs.astral.sh/uv/), run `uv sync` and put `uv run` in front of each `python`.

`python test_main.py` runs a quick self-check. The notebook also needs `ipykernel`, which `uv sync` installs.

## Files

| File | Contents |
|---|---|
| `main.py` | Cleaning, features, model, validation and prediction |
| `main.ipynb` | Data exploration and figures |
| `test_main.py` | Self-check on synthetic loads |
| `validation_predictions.csv` | Final predictions: `load_id,predicted_rate` |
| `december_predictions.csv` | The 31 fixed December rows, filled in |
| `scorer_results/candidate_december.png` | Chart from `score.py` |
| `results/` | Validation metrics and holdout predictions |
| `report.docx`, `report.pdf` | Report |

Inputs: `data/train-test.csv`, `data/validation.csv`, `data/validation-predictions-template.csv`, `data/december-chart-inputs.csv`.

---

## Original brief

See `Freight_Rate_ML_Assessment.pdf` for the assessment instructions.

### What to do

1. Train and validate your model using `data/train_test.csv`.
2. Predict every load in `data/validation.csv`. Each load has a unique `load_id`.
3. Fill the matching `predicted_rate` values in `data/validation_predictions_template.csv` and save it as `validation_predictions.csv`.
4. Predict every row in `data/december_chart_inputs.csv` by filling its `predicted_rate` column.
5. Install the scorer requirements and run:

```bash
python -m pip install -r requirements.txt
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```

The scorer validates both files and creates `scorer_results/candidate_december.png`.

### Submit

- GitHub repository containing your code, dependencies, and run instructions
- `validation_predictions.csv`
- PDF or DOCX report containing your validation, data split approach and `candidate_december.png`
- 2-3 minute Loom link