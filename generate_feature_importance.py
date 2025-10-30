import pandas as pd
import pickle
import numpy as np

# Load your trained model
with open('best_churn_model.pkl', 'rb') as f:
    model = pickle.load(f)

# Load the training data to get feature names
X_train = pd.read_csv('X_train.csv')

# Get feature names
feature_names = X_train.columns.tolist()

# Check if model has feature_importances_ attribute
# (Works for Random Forest, XGBoost, Gradient Boosting, Decision Trees)
if hasattr(model, 'feature_importances_'):
    # Get feature importances
    importances = model.feature_importances_
    
    # Create DataFrame
    feature_importance_df = pd.DataFrame({
        'Feature': feature_names,
        'Importance': importances
    })
    
    # Sort by importance
    feature_importance_df = feature_importance_df.sort_values('Importance', ascending=False)
    
    # Save to CSV
    feature_importance_df.to_csv('feature_importance.csv', index=False)
    
    print("✅ Feature importance file created successfully!")
    print("\nTop 10 Most Important Features:")
    print(feature_importance_df.head(10))
    
elif hasattr(model, 'coef_'):
    # For Logistic Regression
    coefficients = np.abs(model.coef_[0])
    
    feature_importance_df = pd.DataFrame({
        'Feature': feature_names,
        'Importance': coefficients
    })
    
    feature_importance_df = feature_importance_df.sort_values('Importance', ascending=False)
    feature_importance_df.to_csv('feature_importance.csv', index=False)
    
    print("✅ Feature importance file created successfully!")
    print("\nTop 10 Most Important Features:")
    print(feature_importance_df.head(10))
    
else:
    print("❌ This model type doesn't support feature importance extraction.")
    print(f"Model type: {type(model)}")