import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, classification_report, roc_curve)
import pickle
import warnings
warnings.filterwarnings('ignore')

#1. Load Preprocessed Data
print("Loading preprocessed data...")
X_train = pd.read_csv('X_train.csv')
X_test = pd.read_csv('X_test.csv')
y_train = pd.read_csv('y_train.csv').values.ravel()
y_test = pd.read_csv('y_test.csv').values.ravel()

print(f"Training samples: {X_train.shape[0]}")
print(f"Test samples: {X_test.shape[0]}")
print(f"Features: {X_train.shape[1]}")

#2. Define Models
print("INITIALIZING MACHINE LEARNING MODELS")

models = {
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
    'Decision Tree': DecisionTreeClassifier(max_depth=10, random_state=42),
    'Random Forest': RandomForestClassifier(n_estimators=100, max_depth=15, random_state=42, n_jobs=-1),
    'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=5, random_state=42),
    'XGBoost': XGBClassifier(n_estimators=100, learning_rate=0.1, max_depth=5, random_state=42, use_label_encoder=False, eval_metric='logloss'),
    'K-Nearest Neighbors': KNeighborsClassifier(n_neighbors=5),
    'Support Vector Machine': SVC(kernel='rbf', probability=True, random_state=42)
}

#3. Train and Evaluate results
results = []

for name, model in models.items():
    print(f"\n{'='*60}")
    print(f"Training {name}...")
    
    # Train model
    model.fit(X_train, y_train)
    
    # Predictions
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else None
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_pred_proba) if y_pred_proba is not None else None
    
    results.append({
        'Model': name,
        'Accuracy': accuracy,
        'Precision': precision,
        'Recall': recall,
        'F1-Score': f1,
        'ROC-AUC': roc_auc
    })
    
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-Score:  {f1:.4f}")
    if roc_auc:
        print(f"ROC-AUC:   {roc_auc:.4f}")

#4. Results Comparision
results_df = pd.DataFrame(results)
results_df = results_df.sort_values('F1-Score', ascending=False)

print("MODEL COMPARISON RESULTS")
print(results_df.to_string(index=False))

# Save results
results_df.to_csv('model_results.csv', index=False)
print("\n Results saved to 'model_results.csv'")

#5. Visualize Model Comparision
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# Accuracy comparison
results_df.plot(x='Model', y='Accuracy', kind='bar', ax=axes[0,0], 
               color='#3498db', legend=False)
axes[0,0].set_title('Model Accuracy Comparison', fontsize=14, fontweight='bold')
axes[0,0].set_ylabel('Accuracy')
axes[0,0].set_xticklabels(results_df['Model'], rotation=45, ha='right')
axes[0,0].set_ylim([0.7, 1.0])
axes[0,0].grid(axis='y', alpha=0.3)

# Precision comparison
results_df.plot(x='Model', y='Precision', kind='bar', ax=axes[0,1], 
               color='#2ecc71', legend=False)
axes[0,1].set_title('Model Precision Comparison', fontsize=14, fontweight='bold')
axes[0,1].set_ylabel('Precision')
axes[0,1].set_xticklabels(results_df['Model'], rotation=45, ha='right')
axes[0,1].set_ylim([0.5, 1.0])
axes[0,1].grid(axis='y', alpha=0.3)

# Recall comparison
results_df.plot(x='Model', y='Recall', kind='bar', ax=axes[1,0], 
               color='#e74c3c', legend=False)
axes[1,0].set_title('Model Recall Comparison', fontsize=14, fontweight='bold')
axes[1,0].set_ylabel('Recall')
axes[1,0].set_xticklabels(results_df['Model'], rotation=45, ha='right')
axes[1,0].set_ylim([0.4, 0.9])
axes[1,0].grid(axis='y', alpha=0.3)

# F1-Score comparison
results_df.plot(x='Model', y='F1-Score', kind='bar', ax=axes[1,1], 
               color='#f39c12', legend=False)
axes[1,1].set_title('Model F1-Score Comparison', fontsize=14, fontweight='bold')
axes[1,1].set_ylim([0.5, 0.9])
axes[1,1].grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('model_comparison.png', dpi=300, bbox_inches='tight')
plt.show()

#6. Best Model Detailed Analysis
best_model_name = results_df.iloc[0]['Model']
best_model = models[best_model_name]

print(f"\n{'='*60}")
print(f"DETAILED ANALYSIS - BEST MODEL: {best_model_name}")
print("="*60)

y_pred_best = best_model.predict(X_test)
y_pred_proba_best = best_model.predict_proba(X_test)[:, 1]

# Classification report
print("\nClassification Report:")
print(classification_report(y_test, y_pred_best, 
                          target_names=['No Churn', 'Churn']))

# Confusion matrix
cm = confusion_matrix(y_test, y_pred_best)

fig, axes = plt.subplots(1, 2, figsize=(15, 5))

# Confusion matrix heatmap
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0],
           xticklabels=['No Churn', 'Churn'],
           yticklabels=['No Churn', 'Churn'])
axes[0].set_title(f'Confusion Matrix - {best_model_name}', 
                 fontsize=14, fontweight='bold')
axes[0].set_ylabel('Actual')
axes[0].set_xlabel('Predicted')

# ROC Curve
fpr, tpr, thresholds = roc_curve(y_test, y_pred_proba_best)
roc_auc = roc_auc_score(y_test, y_pred_proba_best)

axes[1].plot(fpr, tpr, color='#e74c3c', linewidth=2, 
            label=f'ROC Curve (AUC = {roc_auc:.3f})')
axes[1].plot([0, 1], [0, 1], color='gray', linestyle='--', linewidth=1)
axes[1].set_xlim([0.0, 1.0])
axes[1].set_ylim([0.0, 1.05])
axes[1].set_xlabel('False Positive Rate', fontsize=12)
axes[1].set_ylabel('True Positive Rate', fontsize=12)
axes[1].set_title(f'ROC Curve - {best_model_name}', 
                 fontsize=14, fontweight='bold')
axes[1].legend(loc="lower right")
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig('best_model_analysis.png', dpi=300, bbox_inches='tight')
plt.show()

#7. Feature Importance
if hasattr(best_model, 'feature_importances_'):
    feature_importance = pd.DataFrame({
        'Feature': X_train.columns,
        'Importance': best_model.feature_importances_
    }).sort_values('Importance', ascending=False)
    
    print("\nTop 20 Most Important Features:")
    print(feature_importance.head(20).to_string(index=False))
    
    # Plot top 15 features
    plt.figure(figsize=(10, 8))
    top_features = feature_importance.head(15)
    plt.barh(range(len(top_features)), top_features['Importance'], color='#9b59b6')
    plt.yticks(range(len(top_features)), top_features['Feature'])
    plt.xlabel('Feature Importance', fontsize=12)
    plt.title(f'Top 15 Feature Importances - {best_model_name}', 
             fontsize=14, fontweight='bold')
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig('feature_importance.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    feature_importance.to_csv('feature_importance.csv', index=False)
    print("\n✓ Feature importance saved to 'feature_importance.csv'")

#8. Save Best Model
with open('best_churn_model.pkl', 'wb') as f:
    pickle.dump(best_model, f)

print(f"\n✓ Best model ({best_model_name}) saved to 'best_churn_model.pkl'")

#9. Churn Probability  Dustribution
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.hist(y_pred_proba_best[y_test == 0], bins=50, alpha=0.7, 
        label='No Churn', color='#2ecc71')
plt.hist(y_pred_proba_best[y_test == 1], bins=50, alpha=0.7, 
        label='Churn', color='#e74c3c')
plt.xlabel('Predicted Churn Probability', fontsize=12)
plt.ylabel('Frequency', fontsize=12)
plt.title('Churn Probability Distribution', fontsize=14, fontweight='bold')
plt.legend()
plt.grid(alpha=0.3)

plt.subplot(1, 2, 2)
churn_proba_df = pd.DataFrame({
    'Actual': y_test,
    'Probability': y_pred_proba_best
})
churn_proba_df.boxplot(column='Probability', by='Actual')
plt.suptitle('')
plt.title('Churn Probability by Actual Status', fontsize=14, fontweight='bold')
plt.xlabel('Actual Churn (0=No, 1=Yes)', fontsize=12)
plt.ylabel('Predicted Probability', fontsize=12)

plt.tight_layout()
plt.savefig('churn_probability_analysis.png', dpi=300, bbox_inches='tight')
plt.show()

# 10. FINAL SUMMARY
print("\nMODEL TRAINING COMPLETE!")
print(f"\nBest Model: {best_model_name}")
print(f"Test Accuracy: {results_df.iloc[0]['Accuracy']:.4f}")
print(f"Test F1-Score: {results_df.iloc[0]['F1-Score']:.4f}")
print(f"Test ROC-AUC: {results_df.iloc[0]['ROC-AUC']:.4f}")

print("\nFiles Generated:")
print(" model_results.csv")
print(" best_churn_model.pkl")
print(" feature_importance.csv")
print(" model_comparison.png")
print(" best_model_analysis.png")
print(" feature_importance.png")
print(" churn_probability_analysis.png")

plt.subplot(1, 2, 1)
plt.hist(y_pred_proba_best[y_test == 0], bins=50, alpha=0.7, 
        label='No Churn', color='#2ecc71')
plt.hist(y_pred_proba_best[y_test == 1], bins=50, alpha=0.7, 
        label='Churn', color='#e74c3c')
plt.xlabel('Predicted Churn Probability', fontsize=12)
plt.ylabel('Frequency', fontsize=12)
plt.title('Churn Probability Distribution', fontsize=14, fontweight='bold')
plt.legend()
plt.grid(alpha=0.3)

plt.subplot(1, 2, 2)
churn_proba_df = pd.DataFrame({
    'Actual': y_test,
    'Probability': y_pred_proba_best
})
churn_proba_df.boxplot(column='Probability', by='Actual')
plt.suptitle('')
plt.title('Churn Probability by Actual Status', fontsize=14, fontweight='bold')
plt.xlabel('Actual Churn (0=No, 1=Yes)', fontsize=12)
plt.ylabel('Predicted Probability', fontsize=12)

plt.tight_layout()
plt.savefig('churn_probability_analysis.png', dpi=300, bbox_inches='tight')
plt.show()

