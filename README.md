# Responsible AI: Predictive Maintenance with Environmental Awareness

## Project Description
This project demonstrates a Responsible AI approach to predictive maintenance by predicting the Remaining Useful Life (RUL) of turbofan engines using the CMaps dataset. It incorporates environmental impact assessment by tracking CO₂ emissions during model training, highlighting trade-offs between accuracy and sustainability.

## Objectives
- Develop and compare AI models (Linear Regression, Random Forest, Gradient Boosting) for RUL prediction.
- Quantify environmental impact using CodeCarbon emissions tracking.
- Visualize the balance between model performance (MAE, MSE) and CO₂ emissions.
- Promote Responsible AI principles by considering both accuracy and ecological footprint in model selection.

## Directory layout
- `CMaps/` - original datasets and raw files
- `data/` - processed and derived datasets
- `src/` - source modules and scripts (package-initialized)
- `models/` - trained model artifacts
- `metrics/` - evaluation outputs and plots

## MLOps Features
- **Experiment tracking**: MLflow-based experiment logging for parameters, metrics, and artifacts.
- **Model versioning & registry**: Saved model artifacts with version metadata stored in `models/` and trackable via MLflow.
- **Automated training pipelines**: `src/train.py` supports configurable training runs and reproducible entry points.
- **Data validation & preprocessing**: Structured preprocessing in `src/preprocess.py` to ensure repeatable data transforms.
- **Evaluation & monitoring**: `src/evaluate.py` produces evaluation artifacts, plots in `metrics/`, and logging for later monitoring.
- **CI/CD readiness**: Basic GitHub Actions workflow in `.github/workflows/ci.yml` for smoke tests; ready to extend for tests and packaging.


## Quickstart
1. Prerequisites: Python 3.7+ and Git
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Run training (example):

```bash
python -m src.train
python -m src.evaluate
```
Alternatively, You could just check out main.ipynb and run all cells. 

4. Data: the repository includes `CMaps/train_FD001.txt` (the FD001 training file) used by the code. Other dataset files (FD002/FD003/FD004, test files, and RUL files) are not included to keep the repo small — you can download them from the original dataset link in the References section if needed.

## Key Results and Insights
- **Models Compared**: Linear Regression (low emissions, moderate accuracy), Random Forest (highest accuracy, highest emissions), Gradient Boosting (99.5% of RF accuracy, 25% of RF emissions).
- **Visualization**: Scatter plot of CO₂ emissions vs. Mean Absolute Error (MAE) illustrates trade-offs.
- **Measure environmental cost**: Each training run logs CO₂ emissions so you can evaluate the ecological cost of higher-performing models.
- **Model selection with constraints**: Use the included visualization and numeric summaries to choose models under accuracy-emissions constraints.
- **Documentation for stakeholders**: Evaluation artifacts and a model card template help communicate model capabilities, limitations, and intended uses.

## License
This project is licensed under the MIT License — see the `LICENSE` file for details.

## References
- CMaps Dataset: https://ti.arc.nasa.gov/tech/dash/groups/pcoe/prognostic-data-repository/
- CodeCarbon: https://codecarbon.io/
