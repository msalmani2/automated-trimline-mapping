# Models Directory

This directory will contain trained Random Forest models.

## What Goes Here

When you run the workflow notebook, trained models will be saved here:
- `rf_model_greenland.joblib` - The trained Random Forest classifier
- `rf_model_greenland.features.txt` - Feature order reference

## Using Pre-trained Models

If you have a pre-trained model, place it in this directory and the notebook will detect it automatically. Otherwise, the notebook will train a new model using the training data.

## Training Your Own Model

The notebook includes a complete training section where you can:
1. Load your training data
2. Train a Random Forest classifier
3. Evaluate performance
4. Save the model for reuse

Training typically takes a few minutes depending on the size of your training dataset.

