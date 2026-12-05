# BSPlabproject

Biomedical sensor data analysis and visualization project.

## Features

- Loads `photonics_surgical_navigation_3243K.csv` when it is available.
- Generates reproducible synthetic data when the dataset is missing.
- Calculates mean, variance, skewness, and kurtosis for each numeric feature.
- Runs PCA and plots eigenvalues and cumulative explained variance.
- Compares class balance before and after SMOTE.
- Defines a bidirectional LSTM-based `HybridQLSTM` model.

## Requirements

- Python 3.10 or newer
- NumPy
- Pandas
- Matplotlib
- Seaborn
- SciPy
- Scikit-learn
- Imbalanced-learn
- PyTorch

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

## Run

Place `photonics_surgical_navigation_3243K.csv` in the project root, then run:

```bash
python main.py
```

The CSV must contain a `Target` column. If the file is absent, the script automatically uses synthetic data.

## Output

The script creates:

- `statistical_profiling.png`
- `eigen_analysis.png`
- `smote_comparison.png`