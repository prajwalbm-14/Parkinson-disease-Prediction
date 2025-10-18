# Parkinson's Disease Prediction

## Project Overview
In this project I developed a machine learning system to predict Parkinson's disease using biomedical voice features. The goal was to build a reliable classifier that distinguishes between Parkinson's-positive and healthy individuals based on voice and clinical parameters extracted from the dataset.

## Dataset
- **Source:** Parkinson's dataset (voice measurements).  
- **Target:** Binary label indicating presence (1) or absence (0) of Parkinson's disease.  
- **Key features used:** MDVP:Fo(Hz), MDVP:Fhi(Hz), MDVP:Flo(Hz), Jitter(%), Jitter(Abs), Shimmer, NHR, HNR, RPDE, DFA, Spread1, Spread2, PPE, and others.

## Preprocessing
- Checked for missing values and data consistency.  
- Addressed class imbalance using **SMOTE** (Synthetic Minority Over-sampling Technique).  
- Applied **StandardScaler** to normalize features before training.  
- Selected relevant features through correlation analysis and model-based importance ranking.

## Models Trained
I trained and compared the following models (with hyperparameter tuning and cross-validation):
- Logistic Regression
- Random Forest
- Support Vector Machine (SVM)
- XGBoost
- Artificial Neural Network (ANN) + PCA

## Results (Selected)
Below are the models and their F1-scores on the test set:

| Model                     | F1-Score  |
|---------------------------|-----------|
| Logistic Regression       | 0.940639  |
| Random Forest             | 0.941704  |
| Support Vector Machine    | 0.956522  |
| XGBoost                   | 0.977578  |
| ANN + PCA                 | 0.965217  |

**Best model:** XGBoost achieved the highest F1-score (0.977578), showing the best balance between precision and recall for this task.

## Evaluation Metrics
- Accuracy  
- Precision  
- Recall (Sensitivity)  
- F1-Score  
- ROC-AUC  
- Confusion Matrix

I focused on **F1-Score** and **Recall** due to the medical nature of the task, prioritizing the reduction of false negatives.

## Challenges Faced
- Data imbalance between classes — handled with SMOTE.  
- Feature correlation and redundancy — addressed using correlation analysis and feature importance methods.  
- Overfitting in powerful learners — mitigated using cross-validation and hyperparameter tuning.  
- Noise and variability in voice recordings — careful preprocessing required.

## How to Run (instructions)
1. Install required packages (recommend using a virtual environment):
```bash
pip install -r requirements.txt
```
2. Load the dataset (ensure `parkinsons.csv` is placed in the `data/` folder).  
3. Run the notebook or training script (example):
```bash
jupyter notebook Parkinson_disease_prediction.ipynb
```
or
```bash
python train_model.py
```
4. Use the saved model and scaler (`model.joblib` and `scaler.joblib`) to make predictions on new samples.

## Files Included (in project)
- `Parkinson_disease_prediction.ipynb` — Jupyter notebook with preprocessing, training, and evaluation.  
- `requirements.txt` — Python dependencies.  
- `model.joblib` — Trained model file (if exported).  
- `scaler.joblib` — Saved scaler/pipeline (if exported).  
- `README.md` — This file.

## Future Work
- Add more diverse and larger datasets for better generalization.  
- Combine voice features with gait or handwriting data for multimodal prediction.  
- Deploy the best model through a web interface (Streamlit/Flask) for clinician use.  
- Integrate SHAP explanations for per-prediction interpretability.

## Acknowledgements
I am deeply thankful to **my Ghanshyam Tripathi Sir** for their continuous support, constructive feedback, and expert guidance throughout the project. Their mentorship greatly helped me at every stage of the work and motivated me to complete the project successfully.

## License & Notes
- This project is for academic purposes. Ensure patient data privacy and follow ethical guidelines when using real clinical data.
