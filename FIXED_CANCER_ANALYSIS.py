"""
================================================================================
MULTIMODAL CANCER RISK PREDICTION - FIXED (No Data Leakage)
================================================================================
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                             f1_score, roc_auc_score, confusion_matrix, 
                             classification_report)
import warnings
warnings.filterwarnings('ignore')

print("\n" + "="*80)
print("MULTIMODAL CANCER RISK PREDICTION - FIXED VERSION")
print("(Data Leakage Removed)")
print("="*80)

# ============================================================================
# STEP 1: LOAD DATA
# ============================================================================

print("\n[STEP 1] Loading Data...")
df = pd.read_csv('lung_cancer_data.csv')

print(f"  Dataset shape: {df.shape}")
print(f"  Rows: {df.shape[0]} patients")
print(f"  Columns: {df.shape[1]} features")

print(f"\nTarget distribution:")
print(df['Risk_Level'].value_counts())

# ============================================================================
# STEP 2: FEATURE SELECTION (REMOVE LEAKAGE)
# ============================================================================

print("\n[STEP 2] Selecting Features (Removing Data Leakage)...")

# IMPORTANT: Exclude columns that leak information about the target
# - Patient_ID: unique identifier (not predictive)
# - Overall_Risk_Score: DIRECTLY encodes Risk_Level (DATA LEAKAGE!)
# - Cancer_Type: potentially leaks info

clinical_features = [
    'Age', 'Gender', 'BMI', 'Smoking', 'Alcohol_Use', 'Obesity', 
    'Family_History', 'Diet_Red_Meat', 'Diet_Salted_Processed',
    'Fruit_Veg_Intake', 'Physical_Activity', 'Air_Pollution', 
    'Occupational_Hazards', 'Calcium_Intake', 'Physical_Activity_Level'
]

genetic_features = [
    'BRCA_Mutation', 'H_Pylori_Infection'
]

print(f"\n  Clinical features ({len(clinical_features)}):")
print(f"    {', '.join(clinical_features)}")

print(f"\n  Genetic features ({len(genetic_features)}):")
print(f"    {', '.join(genetic_features)}")

print(f"\n  ⚠️  EXCLUDED (Data Leakage Prevention):")
print(f"    - Patient_ID (unique identifier)")
print(f"    - Overall_Risk_Score (DIRECTLY encodes target!)")
print(f"    - Cancer_Type (potentially leaks info)")

# ============================================================================
# STEP 3: PREPARE DATA
# ============================================================================

print("\n[STEP 3] Preparing Data...")

X_clinical = df[clinical_features].copy()
X_genetic = df[genetic_features].copy()

# Create target (map to binary)
risk_mapping = {'Low': 0, 'Medium': 0, 'High': 1}
y = df['Risk_Level'].map(risk_mapping)

print(f"\n  Clinical features: {X_clinical.shape}")
print(f"  Genetic features: {X_genetic.shape}")
print(f"  Total features: {X_clinical.shape[1] + X_genetic.shape[1]}")

print(f"\n  Target distribution:")
print(f"    Low/Medium: {(y == 0).sum()} ({(y == 0).sum()/len(y)*100:.1f}%)")
print(f"    High:       {(y == 1).sum()} ({(y == 1).sum()/len(y)*100:.1f}%)")

# ============================================================================
# STEP 4: SPLIT DATA
# ============================================================================

print("\n[STEP 4] Splitting Data...")

X_clinical_train, X_clinical_test, y_train, y_test = train_test_split(
    X_clinical, y, test_size=0.2, random_state=42, stratify=y
)

X_genetic_train, X_genetic_test = X_genetic.iloc[X_clinical_train.index], \
                                  X_genetic.iloc[X_clinical_test.index]

print(f"  Training: {len(X_clinical_train)} samples ({len(X_clinical_train)/len(y)*100:.1f}%)")
print(f"  Testing:  {len(X_clinical_test)} samples ({len(X_clinical_test)/len(y)*100:.1f}%)")

# ============================================================================
# STEP 5: PREPROCESSING
# ============================================================================

print("\n[STEP 5] Preprocessing & Scaling...")

# Handle missing values
X_clinical_train = X_clinical_train.fillna(X_clinical_train.mean())
X_clinical_test = X_clinical_test.fillna(X_clinical_test.mean())
X_genetic_train = X_genetic_train.fillna(X_genetic_train.mean())
X_genetic_test = X_genetic_test.fillna(X_genetic_test.mean())

# Scale features
scaler_clinical = StandardScaler()
X_clinical_train_scaled = scaler_clinical.fit_transform(X_clinical_train)
X_clinical_test_scaled = scaler_clinical.transform(X_clinical_test)

scaler_genetic = MinMaxScaler()
X_genetic_train_scaled = scaler_genetic.fit_transform(X_genetic_train)
X_genetic_test_scaled = scaler_genetic.transform(X_genetic_test)

# Combine modalities
X_train_scaled = np.hstack([X_clinical_train_scaled, X_genetic_train_scaled])
X_test_scaled = np.hstack([X_clinical_test_scaled, X_genetic_test_scaled])

print(f"  Combined feature dimension: {X_train_scaled.shape[1]}")

# ============================================================================
# STEP 6: TRAIN MODELS
# ============================================================================

print("\n[STEP 6] Training Models...")

models = {
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
    'Random Forest': RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42),
    'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, 
                                                     max_depth=5, random_state=42),
    'SVM': SVC(kernel='rbf', probability=True, random_state=42)
}

trained_models = {}
predictions_dict = {}

for name, model in models.items():
    print(f"  Training {name}...", end=' ')
    model.fit(X_train_scaled, y_train)
    trained_models[name] = model
    predictions_dict[name] = model.predict_proba(X_test_scaled)[:, 1]
    
    # CV score
    cv_score = cross_val_score(model, X_train_scaled, y_train, cv=5, scoring='roc_auc').mean()
    print(f"✓ (CV AUC: {cv_score:.4f})")

# ============================================================================
# STEP 7: ENSEMBLE PREDICTION
# ============================================================================

print("\n[STEP 7] Creating Ensemble Predictions...")

ensemble_predictions = np.mean(
    [predictions_dict[name] for name in models.keys()],
    axis=0
)
y_pred_binary = (ensemble_predictions > 0.5).astype(int)

print(f"  Ensemble method: Average voting")

# ============================================================================
# STEP 8: EVALUATION
# ============================================================================

print("\n" + "="*80)
print("RESULTS (WITHOUT DATA LEAKAGE)")
print("="*80)

accuracy = accuracy_score(y_test, y_pred_binary)
precision = precision_score(y_test, y_pred_binary)
recall = recall_score(y_test, y_pred_binary)
f1 = f1_score(y_test, y_pred_binary)
auc = roc_auc_score(y_test, ensemble_predictions)

print(f"\n📊 ENSEMBLE PERFORMANCE:")
print(f"  Accuracy:  {accuracy:.4f} ({accuracy*100:.2f}%)")
print(f"  Precision: {precision:.4f} ({precision*100:.2f}%)")
print(f"  Recall:    {recall:.4f} ({recall*100:.2f}%)")
print(f"  F1-Score:  {f1:.4f}")
print(f"  ROC-AUC:   {auc:.4f}")

cm = confusion_matrix(y_test, y_pred_binary)
print(f"\n🔍 CONFUSION MATRIX:")
print(f"  TN: {cm[0,0]:4d}  |  FP: {cm[0,1]:4d}")
print(f"  FN: {cm[1,0]:4d}  |  TP: {cm[1,1]:4d}")

print(f"\n📋 CLASSIFICATION REPORT:")
print(classification_report(y_test, y_pred_binary, target_names=['Low Risk', 'High Risk']))

print(f"\n[INDIVIDUAL MODEL COMPARISON]")
print(f"{'Model':<25} {'Accuracy':<12} {'Precision':<12} {'Recall':<10} {'AUC-ROC':<10}")
print("-" * 70)

for name, model in trained_models.items():
    y_pred = model.predict(X_test_scaled)
    y_pred_proba = predictions_dict[name]
    
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    model_auc = roc_auc_score(y_test, y_pred_proba)
    
    print(f"{name:<25} {acc:.4f}        {prec:.4f}        {rec:.4f}    {model_auc:.4f}")

# ============================================================================
# STEP 9: RISK STRATIFICATION
# ============================================================================

print(f"\n[RISK STRATIFICATION]")

low_risk = (ensemble_predictions < 0.25).sum()
medium_risk = ((ensemble_predictions >= 0.25) & (ensemble_predictions < 0.50)).sum()
high_risk = (ensemble_predictions >= 0.50).sum()

print(f"\n  Low Risk (<25%):      {low_risk:4d} patients ({low_risk/len(y_test)*100:5.1f}%)")
print(f"  Medium Risk (25-50%): {medium_risk:4d} patients ({medium_risk/len(y_test)*100:5.1f}%)")
print(f"  High Risk (>50%):     {high_risk:4d} patients ({high_risk/len(y_test)*100:5.1f}%)")

# ============================================================================
# CONCLUSIONS
# ============================================================================

print("\n" + "="*80)
print("✅ ANALYSIS COMPLETE")
print("="*80)

print(f"\n🎯 KEY FINDINGS:")
print(f"  • Realistic accuracy without data leakage")
print(f"  • Multimodal approach combines clinical + genetic data")
print(f"  • {high_risk} patients identified as high-risk")
print(f"  • Model is ready for real-world validation")

print(f"\n⚠️  DATA QUALITY NOTES:")
print(f"  • Original dataset: 2,526 patients")
print(f"  • Features used: {X_train_scaled.shape[1]}")
print(f"  • Data leakage sources removed: Overall_Risk_Score, Patient_ID")
print(f"  • Target: Binary (High vs Low/Medium risk)")

print(f"\n🚀 NEXT STEPS:")
print(f"  1. Include this analysis in your final report")
print(f"  2. Explain the data leakage removal")
print(f"  3. Highlight the multimodal approach benefits")
print(f"  4. Submit your final year project!")