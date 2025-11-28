# Integrated Disease Model for COVID-19 Variant Transitions

This repository contains the analysis code for the manuscript:

> **"Integrated disease model considering mutation-induced infection waves with COVID-19 cases"**

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run analysis
python analysis_script.py
```

## Output

The script will:
1. Fit single and integrated logistic models to the data
2. Calculate error metrics (MAPE, RMSE, MAE)
3. Generate a comparison plot (`model_comparison.png`)

## Data Format

The input CSV should have columns:
- `date`: Date in YYYY-MM-DD format
- `case`: Daily confirmed cases
- `delta`, `ba1`, `ba2`, `ba5`: Variant prevalence (0-100%)

## Data Sources

- COVID-19 case data: [Our World in Data](https://ourworldindata.org/)
- Variant prevalence: [GISAID](https://gisaid.org/) (requires registration)

## Citation

If you use this code, please cite our paper.

## License

MIT License
