# Steel Plate Fault Classification

A machine learning project that classifies steel plate defects into 7 categories.

## Dataset
Steel Plates Faults Dataset — UCI Machine Learning Repository  
1941 samples, 17 features (after feature selection), 7 defect classes

## Models
- Logistic Regression
- SVM
- Random Forest
- Gradient Boosting

## Project Structure
├── data/raw/          # Raw dataset
├── models/            # Saved trained models
├── notebooks/         # Jupyter notebook
├── src/               # Python scripts
│   ├── preprocess.py  
│   ├── train.py       
│   ├── evaluate.py    
│   └── predict.py     
└── requirements.txt

## How to Run

Install dependencies:
pip install -r requirements.txt

Run the full pipeline:
python src/evaluate.py

Run inference:
python src/predict.py

## Author
Abdullah Abbas — Al-Hussein Technical University
