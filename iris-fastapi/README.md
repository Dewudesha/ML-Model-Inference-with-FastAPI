# Iris Flower Classification API

## Problem
Classify iris flowers into 3 species: Setosa, Versicolor, Virginica.

## Model
- RandomForestClassifier (sklearn)
- Accuracy ~95%

## Endpoints
- GET `/` → Health check
- POST `/predict` → Predict flower species
- GET `/model-info` → Model metadata

## Example Request
```json
{
  "sepal_length": 5.1,
  "sepal_width": 3.5,
  "petal_length": 1.4,
  "petal_width": 0.2
}
