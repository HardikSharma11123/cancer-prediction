"""
MULTIMODAL LUNG CANCER PREDICTION SYSTEM
Using Clinical Data and Genetic Information with Machine Learning

This is a comprehensive implementation guide for building a multimodal ML system
that integrates clinical and genetic data for lung cancer prediction.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import (confusion_matrix, accuracy_score, precision_score, 
                             recall_score, f1_score, roc_auc_score, roc_curve)
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Tuple, Dict, List
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# PART 1: DATA LOADING AND EXPLORATION
# ============================================================================

class DataLoader:
    """Load and explore clinical and genetic data"""
    
    @staticmethod
    def load_clinical_data(filepath: str) -> pd.DataFrame:
        """
        Load clinical data
        
        Expected columns:
        - Age: Patient age (int)
        - Gender: Male/Female (categorical)
        - SmokingHistory: Former/Current/Never (categorical)
        - PackYears: Smoking pack-years (float)
        - ChestPain: Binary indicator (0/1)
        - Cough: Binary indicator (0/1)
        - Hemoptysis: Blood in cough (0/1)
        - FamilyHistoryLungCancer: Binary (0/1)
        - OccupationalExposure: Binary (0/1)
        - RecentWeightLoss: Binary (0/1)
        - LungFunction_FEV1: Lung function test result (float)
        - LungFunction_FVC: Lung function test result (float)
        - BMI: Body mass index (float)
        - CancerStage: Target variable (0=No Cancer, 1=Cancer)
        """
        df = pd.read_csv(filepath)
        print(f"Clinical Data Shape: {df.shape}")
        print(f"Columns: {df.columns.tolist()}")
        print(f"Missing values:\n{df.isnull().sum()}")
        return df
    
    @staticmethod
    def load_genetic_data(filepath: str) -> pd.DataFrame:
        """
        Load genetic/genomic data
        
        Expected columns:
        - PatientID: Unique identifier
        - KRAS_Mutation: Binary (presence/absence)
        - TP53_Mutation: Binary (presence/absence)
        - EGFR_Mutation: Binary (presence/absence)
        - ALK_Rearrangement: Binary (presence/absence)
        - PD_L1_Expression: Continuous (0-100% or normalized)
        - TMB_Score: Tumor mutation burden (continuous)
        - CancerStage: Target variable
        """
        df = pd.read_csv(filepath)
        print(f"Genetic Data Shape: {df.shape}")
        print(f"Columns: {df.columns.tolist()}")
        return df
    
    @staticmethod
    def merge_multimodal_data(clinical_df: pd.DataFrame, 
                             genetic_df: pd.DataFrame,
                             merge_key: str = 'PatientID') -> pd.DataFrame:
        """Merge clinical and genetic data into unified dataset"""
        merged = pd.merge(clinical_df, genetic_df, 
                         on=merge_key, how='inner', 
                         suffixes=('_clinical', '_genetic'))
        print(f"Merged Multimodal Data Shape: {merged.shape}")
        print(f"Total Features: {len(merged.columns)}")
        return merged


# ============================================================================
# PART 2: FEATURE ENGINEERING FOR MULTIMODAL DATA
# ============================================================================

class FeatureEngineer:
    """Create and select features from clinical and genetic data"""
    
    @staticmethod
    def create_clinical_features(df: pd.DataFrame) -> pd.DataFrame:
        """
        Create derived features from raw clinical data
        
        Features include:
        - Interaction terms (e.g., Age × SmokingHistory)
        - Polynomial features (e.g., Age²)
        - Aggregation (e.g., symptom count)
        """
        df_features = df.copy()
        
        # 1. Age-based features
        df_features['Age_squared'] = df_features['Age'] ** 2
        df_features['Age_group'] = pd.cut(df_features['Age'], 
                                          bins=[0, 40, 50, 60, 70, 100],
                                          labels=['<40', '40-50', '50-60', '60-70', '>70'])
        
        # 2. Smoking interaction features
        if 'SmokingHistory' in df_features.columns and 'PackYears' in df_features.columns:
            # Encode smoking status
            smoking_map = {'Never': 0, 'Former': 1, 'Current': 2}
            df_features['SmokingStatus_encoded'] = df_features['SmokingHistory'].map(smoking_map)
            
            # Interaction: Age × Smoking intensity
            df_features['Age_SmokingRisk'] = (df_features['Age'] / 10) * \
                                             (df_features['PackYears'] / 10)
        
        # 3. Symptom aggregation
        symptom_cols = ['ChestPain', 'Cough', 'Hemoptysis']
        if all(col in df_features.columns for col in symptom_cols):
            df_features['Symptom_Count'] = df_features[symptom_cols].sum(axis=1)
        
        # 4. Lung function ratio
        if 'LungFunction_FEV1' in df_features.columns and 'LungFunction_FVC' in df_features.columns:
            df_features['FEV1_FVC_Ratio'] = (df_features['LungFunction_FEV1'] / 
                                            df_features['LungFunction_FVC'])
        
        # 5. Risk score based on clinical features
        risk_score = 0
        if 'FamilyHistoryLungCancer' in df_features.columns:
            risk_score += df_features['FamilyHistoryLungCancer'] * 2
        if 'OccupationalExposure' in df_features.columns:
            risk_score += df_features['OccupationalExposure'] * 1.5
        if 'RecentWeightLoss' in df_features.columns:
            risk_score += df_features['RecentWeightLoss'] * 1.5
        df_features['Clinical_RiskScore'] = risk_score
        
        return df_features
    
    @staticmethod
    def create_genetic_features(df: pd.DataFrame) -> pd.DataFrame:
        """
        Create derived features from genetic data
        
        Features include:
        - Mutation burden (count of mutations)
        - Mutation patterns
        - Combined biomarker scores
        """
        df_features = df.copy()
        
        # 1. Mutation burden (total number of mutations)
        mutation_cols = ['KRAS_Mutation', 'TP53_Mutation', 'EGFR_Mutation', 'ALK_Rearrangement']
        if all(col in df_features.columns for col in mutation_cols):
            df_features['Mutation_Count'] = df_features[mutation_cols].sum(axis=1)
        
        # 2. High-risk mutation patterns
        if 'TP53_Mutation' in df_features.columns and 'KRAS_Mutation' in df_features.columns:
            df_features['TP53_KRAS_Cooccurrence'] = (
                (df_features['TP53_Mutation'] == 1) & 
                (df_features['KRAS_Mutation'] == 1)
            ).astype(int)
        
        # 3. TMB Risk Stratification
        if 'TMB_Score' in df_features.columns:
            df_features['TMB_Risk_High'] = (df_features['TMB_Score'] > 
                                           df_features['TMB_Score'].quantile(0.75)).astype(int)
        
        # 4. Immunotherapy prediction (PD-L1 × TMB)
        if 'PD_L1_Expression' in df_features.columns and 'TMB_Score' in df_features.columns:
            df_features['Immunotherapy_Score'] = (df_features['PD_L1_Expression'] / 100) * \
                                                 (df_features['TMB_Score'] / 
                                                 df_features['TMB_Score'].max())
        
        return df_features
    
    @staticmethod
    def select_important_features(X: pd.DataFrame, y: pd.Series, 
                                 method: str = 'random_forest',
                                 n_features: int = 15) -> List[str]:
        """
        Select most important features using multiple methods
        
        Methods:
        - random_forest: Feature importance from Random Forest
        - correlation: Features with highest correlation to target
        - variance: Features with highest variance
        """
        
        if method == 'random_forest':
            rf = RandomForestClassifier(n_estimators=100, random_state=42)
            rf.fit(X.fillna(X.mean()), y)
            importances = pd.Series(rf.feature_importances_, index=X.columns)
            return importances.nlargest(n_features).index.tolist()
        
        elif method == 'correlation':
            correlations = X.fillna(X.mean()).corrwith(y).abs()
            return correlations.nlargest(n_features).index.tolist()
        
        elif method == 'variance':
            variances = X.fillna(X.mean()).var()
            return variances.nlargest(n_features).index.tolist()


# ============================================================================
# PART 3: DATA PREPROCESSING AND SCALING
# ============================================================================

class DataPreprocessor:
    """Handle missing values, encoding, and scaling for multimodal data"""
    
    def __init__(self):
        self.scaler_clinical = StandardScaler()
        self.scaler_genetic = MinMaxScaler()  # Genetic data needs 0-1 range
        self.feature_names = None
    
    def handle_missing_values(self, df: pd.DataFrame, strategy: str = 'mean') -> pd.DataFrame:
        """
        Handle missing values in dataset
        
        Strategies:
        - mean: Fill with column mean
        - median: Fill with column median
        - forward_fill: Forward fill for time-series
        - drop: Drop rows with missing values
        """
        df_clean = df.copy()
        
        if strategy == 'mean':
            numeric_cols = df_clean.select_dtypes(include=[np.number]).columns
            df_clean[numeric_cols] = df_clean[numeric_cols].fillna(df_clean[numeric_cols].mean())
        
        elif strategy == 'median':
            numeric_cols = df_clean.select_dtypes(include=[np.number]).columns
            df_clean[numeric_cols] = df_clean[numeric_cols].fillna(df_clean[numeric_cols].median())
        
        elif strategy == 'drop':
            df_clean = df_clean.dropna()
        
        return df_clean
    
    def encode_categorical_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """One-hot encode categorical features"""
        df_encoded = pd.get_dummies(df, columns=df.select_dtypes(include=['object']).columns,
                                   drop_first=True)
        return df_encoded
    
    def scale_multimodal_features(self, X_train: pd.DataFrame, 
                                 X_test: pd.DataFrame,
                                 clinical_features: List[str],
                                 genetic_features: List[str]) -> Tuple:
        """
        Scale clinical and genetic features separately using appropriate scalers
        
        Clinical data: StandardScaler (mean=0, std=1) - good for normally distributed data
        Genetic data: MinMaxScaler (0-1 range) - preserves binary nature of mutations
        """
        
        # Separate features
        X_train_clinical = X_train[clinical_features]
        X_train_genetic = X_train[genetic_features]
        X_test_clinical = X_test[clinical_features]
        X_test_genetic = X_test[genetic_features]
        
        # Scale each modality
        X_train_clinical_scaled = self.scaler_clinical.fit_transform(X_train_clinical)
        X_train_genetic_scaled = self.scaler_genetic.fit_transform(X_train_genetic)
        X_test_clinical_scaled = self.scaler_clinical.transform(X_test_clinical)
        X_test_genetic_scaled = self.scaler_genetic.transform(X_test_genetic)
        
        # Concatenate scaled features
        X_train_scaled = np.hstack([X_train_clinical_scaled, X_train_genetic_scaled])
        X_test_scaled = np.hstack([X_test_clinical_scaled, X_test_genetic_scaled])
        
        return X_train_scaled, X_test_scaled


# ============================================================================
# PART 4: MACHINE LEARNING MODELS
# ============================================================================

class MultimodalModelEnsemble:
    """Ensemble of ML models trained on multimodal data"""
    
    def __init__(self):
        self.models = {
            'logistic_regression': LogisticRegression(max_iter=1000, random_state=42),
            'random_forest': RandomForestClassifier(n_estimators=100, 
                                                   max_depth=10, 
                                                   random_state=42),
            'gradient_boosting': GradientBoostingClassifier(n_estimators=100,
                                                           learning_rate=0.1,
                                                           max_depth=5,
                                                           random_state=42),
            'svm': SVC(kernel='rbf', probability=True, random_state=42)
        }
        self.trained_models = {}
        self.predictions = {}
    
    def train_all_models(self, X_train: np.ndarray, y_train: np.ndarray):
        """Train all models on multimodal training data"""
        print("\n" + "="*60)
        print("TRAINING MULTIMODAL MODELS")
        print("="*60)
        
        for name, model in self.models.items():
            print(f"\nTraining {name}...")
            model.fit(X_train, y_train)
            self.trained_models[name] = model
            print(f"  ✓ {name} trained successfully")
    
    def predict(self, X_test: np.ndarray) -> Dict[str, np.ndarray]:
        """Generate predictions from all models"""
        for name, model in self.trained_models.items():
            self.predictions[name] = model.predict_proba(X_test)[:, 1]
        return self.predictions
    
    def ensemble_prediction(self, X_test: np.ndarray, 
                          method: str = 'average') -> np.ndarray:
        """
        Combine predictions from multiple models
        
        Methods:
        - average: Average probability predictions
        - weighted_average: Weighted by model performance
        - voting: Hard voting (majority)
        """
        if not self.predictions:
            self.predict(X_test)
        
        predictions_array = np.array([pred for pred in self.predictions.values()])
        
        if method == 'average':
            return predictions_array.mean(axis=0)
        
        elif method == 'weighted_average':
            # Weight models by their training accuracy
            weights = []
            for name, model in self.trained_models.items():
                acc = model.score(X_test, np.zeros(len(X_test)))  # Placeholder
                weights.append(acc)
            weights = np.array(weights) / np.sum(weights)
            return np.average(predictions_array, axis=0, weights=weights)
        
        elif method == 'voting':
            hard_votes = (predictions_array > 0.5).astype(int)
            return hard_votes.mean(axis=0) > 0.5


# ============================================================================
# PART 5: MODEL EVALUATION AND METRICS
# ============================================================================

class ModelEvaluator:
    """Comprehensive evaluation of model performance"""
    
    @staticmethod
    def compute_metrics(y_true: np.ndarray, 
                       y_pred: np.ndarray,
                       y_pred_proba: np.ndarray = None) -> Dict[str, float]:
        """Calculate comprehensive evaluation metrics"""
        
        metrics = {
            'Accuracy': accuracy_score(y_true, y_pred),
            'Precision': precision_score(y_true, y_pred),
            'Recall': recall_score(y_true, y_pred),
            'F1-Score': f1_score(y_true, y_pred),
        }
        
        if y_pred_proba is not None:
            metrics['ROC-AUC'] = roc_auc_score(y_true, y_pred_proba)
        
        return metrics
    
    @staticmethod
    def print_evaluation_report(y_true: np.ndarray, 
                               y_pred: np.ndarray,
                               y_pred_proba: np.ndarray = None,
                               model_name: str = "Model"):
        """Print formatted evaluation report"""
        
        metrics = ModelEvaluator.compute_metrics(y_true, y_pred, y_pred_proba)
        cm = confusion_matrix(y_true, y_pred)
        
        print(f"\n{'='*60}")
        print(f"EVALUATION REPORT: {model_name}")
        print(f"{'='*60}")
        print(f"\nAccuracy:  {metrics['Accuracy']:.4f}")
        print(f"Precision: {metrics['Precision']:.4f}")
        print(f"Recall:    {metrics['Recall']:.4f}")
        print(f"F1-Score:  {metrics['F1-Score']:.4f}")
        if 'ROC-AUC' in metrics:
            print(f"ROC-AUC:   {metrics['ROC-AUC']:.4f}")
        
        print(f"\nConfusion Matrix:")
        print(cm)
        print(f"\nTrue Negatives:  {cm[0,0]}")
        print(f"False Positives: {cm[0,1]}")
        print(f"False Negatives: {cm[1,0]}")
        print(f"True Positives:  {cm[1,1]}")
        
        return metrics
    
    @staticmethod
    def plot_roc_curve(y_true: np.ndarray, y_pred_proba: np.ndarray, 
                      model_name: str = "Model"):
        """Plot ROC curve for model evaluation"""
        
        fpr, tpr, thresholds = roc_curve(y_true, y_pred_proba)
        roc_auc = roc_auc_score(y_true, y_pred_proba)
        
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2, 
                label=f'ROC curve (AUC = {roc_auc:.4f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random Classifier')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title(f'ROC Curve - {model_name}')
        plt.legend(loc="lower right")
        plt.grid(True, alpha=0.3)
        
        return plt
    
    @staticmethod
    def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, 
                             model_name: str = "Model"):
        """Visualize confusion matrix"""
        
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['No Cancer', 'Cancer'],
                   yticklabels=['No Cancer', 'Cancer'])
        plt.title(f'Confusion Matrix - {model_name}')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        
        return plt


# ============================================================================
# PART 6: COMPLETE PIPELINE
# ============================================================================

class MultimodalPipeline:
    """Complete end-to-end multimodal cancer prediction pipeline"""
    
    def __init__(self, test_size: float = 0.2, random_state: int = 42):
        self.test_size = test_size
        self.random_state = random_state
        self.preprocessor = None
        self.ensemble = None
    
    def run_complete_pipeline(self, 
                             clinical_csv: str,
                             genetic_csv: str,
                             merge_key: str = 'PatientID',
                             target_column: str = 'CancerStage') -> Dict:
        """Execute complete pipeline from data loading to evaluation"""
        
        print("\n" + "="*60)
        print("MULTIMODAL LUNG CANCER PREDICTION PIPELINE")
        print("="*60)
        
        # 1. Load data
        print("\n[STEP 1] Loading Data...")
        data_loader = DataLoader()
        clinical_df = data_loader.load_clinical_data(clinical_csv)
        genetic_df = data_loader.load_genetic_data(genetic_csv)
        df = data_loader.merge_multimodal_data(clinical_df, genetic_df, merge_key)
        
        # 2. Feature engineering
        print("\n[STEP 2] Feature Engineering...")
        feature_engineer = FeatureEngineer()
        clinical_features_derived = feature_engineer.create_clinical_features(clinical_df)
        genetic_features_derived = feature_engineer.create_genetic_features(genetic_df)
        print(f"  Clinical features created: {len(clinical_features_derived.columns)}")
        print(f"  Genetic features created: {len(genetic_features_derived.columns)}")
        
        # 3. Prepare X and y
        print("\n[STEP 3] Preparing Data...")
        X = df.drop(columns=[target_column, merge_key])
        y = df[target_column]
        print(f"  Features: {X.shape[1]}")
        print(f"  Samples: {X.shape[0]}")
        print(f"  Target distribution:\n{y.value_counts()}")
        
        # 4. Train-test split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=self.test_size, random_state=self.random_state, stratify=y
        )
        print(f"  Train: {X_train.shape[0]}, Test: {X_test.shape[0]}")
        
        # 5. Preprocessing
        print("\n[STEP 4] Preprocessing...")
        self.preprocessor = DataPreprocessor()
        X_train_clean = self.preprocessor.handle_missing_values(X_train)
        X_test_clean = self.preprocessor.handle_missing_values(X_test)
        X_train_encoded = self.preprocessor.encode_categorical_features(X_train_clean)
        X_test_encoded = self.preprocessor.encode_categorical_features(X_test_clean)
        
        # Define feature types
        clinical_features = [col for col in X_train_encoded.columns if 'clinical' in col.lower()]
        genetic_features = [col for col in X_train_encoded.columns if 'genetic' in col.lower() or 
                           col in ['Mutation_Count', 'TMB_Risk_High', 'Immunotherapy_Score']]
        
        # 6. Scale features
        X_train_scaled, X_test_scaled = self.preprocessor.scale_multimodal_features(
            X_train_encoded, X_test_encoded, clinical_features, genetic_features
        )
        
        # 7. Train models
        print("\n[STEP 5] Training Ensemble Models...")
        self.ensemble = MultimodalModelEnsemble()
        self.ensemble.train_all_models(X_train_scaled, y_train.values)
        
        # 8. Evaluate individual models
        print("\n[STEP 6] Evaluating Individual Models...")
        evaluator = ModelEvaluator()
        individual_results = {}
        
        for name, model in self.ensemble.trained_models.items():
            y_pred = model.predict(X_test_scaled)
            y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
            metrics = evaluator.print_evaluation_report(y_test, y_pred, y_pred_proba, name)
            individual_results[name] = metrics
        
        # 9. Ensemble prediction
        print("\n[STEP 7] Ensemble Prediction...")
        y_pred_ensemble = self.ensemble.ensemble_prediction(X_test_scaled, method='average')
        y_pred_ensemble_binary = (y_pred_ensemble > 0.5).astype(int)
        evaluator.print_evaluation_report(y_test, y_pred_ensemble_binary, 
                                         y_pred_ensemble, "ENSEMBLE MODEL")
        
        # 10. Return results
        results = {
            'individual_models': individual_results,
            'ensemble_predictions': y_pred_ensemble,
            'test_labels': y_test.values,
            'X_test_scaled': X_test_scaled,
            'models': self.ensemble.trained_models,
            'preprocessor': self.preprocessor
        }
        
        print("\n" + "="*60)
        print("PIPELINE EXECUTION COMPLETED")
        print("="*60)
        
        return results


# ============================================================================
# PART 7: EXAMPLE USAGE
# ============================================================================

if __name__ == "__main__":
    """
    Example usage of the multimodal pipeline
    
    NOTE: Replace 'clinical_data.csv' and 'genetic_data.csv' with actual file paths
    """
    
    # Initialize pipeline
    pipeline = MultimodalPipeline(test_size=0.2, random_state=42)
    
    # Run complete pipeline
    # results = pipeline.run_complete_pipeline(
    #     clinical_csv='clinical_data.csv',
    #     genetic_csv='genetic_data.csv',
    #     merge_key='PatientID',
    #     target_column='CancerStage'
    # )
    
    # Access results
    # individual_models = results['individual_models']
    # ensemble_predictions = results['ensemble_predictions']
    # test_labels = results['test_labels']
    
    print("\n✓ Multimodal Lung Cancer Prediction System Ready!")
    print("✓ All components configured and ready for use")
    print("\nTo run the pipeline:")
    print("  pipeline = MultimodalPipeline()")
    print("  results = pipeline.run_complete_pipeline(")
    print("      clinical_csv='path/to/clinical_data.csv',")
    print("      genetic_csv='path/to/genetic_data.csv'")
    print("  )")