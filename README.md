# Training data corruption and decision cost in credit default prediction

Code and results for the thesis "The Effect of Training Data Corruption on Decision Costs in Credit Default Prediction" (Muhammed Özlü, İzmir Bakırçay University, 2026).

## Data
UCI "Default of Credit Card Clients" (Yeh, 2009): https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients
Download `default of credit card clients.xls` and put it in this folder (the file is not included here).

## Scripts (run in this order)
python credit_corruption_experiment.py --data "default of credit card clients.xls" --check
python credit_corruption_experiment.py --test
python credit_corruption_experiment.py --data "default of credit card clients.xls" --full
python -u threshold_analysis.py --data "default of credit card clients.xls"        # Section 4.6
python -u extra_checks.py --data "default of credit card clients.xls"              # Section 4.7
python -u final_analyses.py --data "default of credit card clients.xls" --main results --out results_final

## Results
- results/        raw results (one row per training) and summary tables of the main experiment
- results_final/  flag rates (Table 5), estimated noise rate and test-set threshold (Section 4.6), Nadeau-Bengio intervals (Section 4.7), Figures 1-2

## Environment
Python 3.12.10, pandas 3.0.3, NumPy 2.4.6, SciPy 1.18.0, scikit-learn 1.9.0, matplotlib 3.11.0.
In the code and output files, the "inaccurate values" corruption is named `inconsistent`.