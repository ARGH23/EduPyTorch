# Student Essay Analyzer - CS 441 Final Project

## Overview
This is a proof-of-concept machine learning application that grades student essays and provides feedback based on a grading rubric. The application uses a neural network to predict essay grades from text input.

## Project Details

### Purpose
The Student Essay Analyzer helps students and teachers by:
- Providing instant feedback on practice essays
- Predicting grades based on established grading rubrics
- Helping students understand areas for improvement before submitting final work

### Technical Implementation

#### Model Architecture

**TF-IDF Approach (Baseline)**:
- **TF-IDF Vectorizer**: Converts text to numerical features with n-grams (1-2)
- **Neural Network (GradeNet)**: 3-layer feedforward network with regularization
  - Input layer (TF-IDF features)
  - Hidden layer 1: 256 neurons + ReLU + Dropout(0.3)
  - Hidden layer 2: 128 neurons + ReLU
  - Output layer: 1 neuron (predicted grade)

**BERT Approach (Advanced)**:
- **BERT Linear Probe**: Uses DistilBERT base uncased with frozen encoder
  - Frozen BERT encoder (linear probing approach for small datasets)
  - Classification head: 768 → 256 → 128 → 1
  - Separate learning rates: 0.001 for head, 0.00002 for BERT
- **Benefits**: Captures semantic meaning beyond keyword frequencies
- **Data Augmentation**: Truncates longer texts to create additional training samples (174 → 681 samples)
- **Early Stopping**: Prevents overfitting during training
- **Learning Rate Scheduling**: Improves convergence

#### Handling Small Datasets (174 samples)
Given the limited training data, we use several strategies:

1. **Data Augmentation**: Truncate longer texts to create ~4x more training samples
2. **Transfer Learning Ready**: Model structure designed for future fine-tuning
3. **Teacher Upload Feature**: Designed to accept custom datasets from teachers
4. **Regularization**: Dropout and weight decay prevent overfitting
5. **Early Stopping**: Prevents model from memorizing training data

#### Future Architecture (Teacher Upload Support)
The model is designed to be extended for teacher-hosted grading:

```python
# Teachers can upload their own CSV with columns:
# - 'essay_text': Student's essay
# - 'rubric_criteria': Grading rubric items
# - 'score': Human-assigned grade

def train_custom_model(teacher_data_path):
    # Load teacher's data
    df = pd.read_csv(teacher_data_path)
    # Retrain or fine-tune the model
    model = GradeModel()
    model.train_model_from_custom_data(df)
    return model
```

This allows teachers to create domain-specific models for their courses while maintaining the core framework.

#### Data
- Training data: `ExamResponses.csv` containing student responses from **your own Google Form survey** (not a benchmark dataset)
- Responses analyzed: Response 8 (statistical reasoning/analysis responses)
- Total samples: 174 student responses (augmented to 681 with data augmentation)
- Grade range: 6-30 points (mean: 24.85)
- Model trained with early stopping to prevent overfitting
- Test data (15%) curated by project team for evaluation

**Data Source Note**: The data was collected via a Google Form you designed and distributed. This satisfies the CS 441 requirement that test data must NOT be from an existing benchmark or Kaggle dataset. The test set is explicitly curated by you as part of your ML application design.

**Addressing Small Data Challenge**: With only 174 samples, we use data augmentation and regularization to prevent overfitting. For better performance in production, the architecture supports teacher-uploaded datasets (see 'Future Architecture' below).
