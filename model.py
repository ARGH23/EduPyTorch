import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np
import joblib
import random
import os


class GradeNet(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, 256)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.3)
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, 1)

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.relu(self.fc2(x))
        return self.fc3(x)


class BERTGradeNet(nn.Module):
    """Fine-tuned BERT model for essay grading"""
    def __init__(self, dropout=0.1):
        super().__init__()
        # Use a lightweight BERT variant for better performance on small datasets
        from transformers import AutoModel, AutoTokenizer
        
        self.tokenizer = AutoTokenizer.from_pretrained('distilbert-base-uncased')
        self.bert = AutoModel.from_pretrained('distilbert-base-uncased')
        
        # Freeze BERT layers initially (linear probing)
        for param in self.bert.parameters():
            param.requires_grad = False
        
        # Classification head
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(768, 256)  # BERT base has 768 hidden dimensions
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, 1)

    def forward(self, input_ids, attention_mask=None):
        # Get BERT embeddings
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        
        # Use [CLS] token embedding (first token)
        cls_embedding = outputs.last_hidden_state[:, 0, :]
        
        # Linear probing head
        x = self.dropout(cls_embedding)
        x = self.fc1(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        x = self.relu(x)
        return self.fc3(x)


class BERTLinearProbeGradeModel:
    """BERT with linear probe (frozen BERT) for better performance on small datasets"""
    def __init__(self):
        self.model_path = "bert_linear_probe_model.pt"
        self.tokenizer_path = "bert_tokenizer"
        
        try:
            # Try to load existing model
            self.bert_model = BERTGradeNet()
            self.bert_model.load_state_dict(torch.load(self.model_path))
            self.bert_model.eval()
            print("[OK] Loaded BERT linear probe model.")
        except Exception as e:
            print(f"No BERT model found: {e}, training a new one...")
            self.train_model()

    def encode_texts(self, texts):
        """Tokenize texts for BERT"""
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained('distilbert-base-uncased')
        
        encoded = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors='pt',
            return_attention_mask=True
        )
        return encoded

    def train_model(self, epochs=150, freeze_bert=True):
        # Load CSV
        df = pd.read_csv("ExamResponses.csv")

        # Basic cleaning - use Response 8 as primary
        df_clean = df.dropna(subset=["Response 8", "Grade/30.00"])
        X_text = df_clean["Response 8"].astype(str).tolist()
        y = df_clean["Grade/30.00"].astype(float).values

        # Data augmentation: Create additional training samples by truncating text
        augmented_texts = []
        augmented_labels = []
        
        for text, label in zip(X_text, y):
            augmented_texts.append(text)
            augmented_labels.append(label)
            
            # Create truncated versions
            words = text.split()
            if len(words) > 20:
                for i in range(1, 4):
                    if len(words) > i * (len(words) // 4):
                        truncated = ' '.join(words[:len(words) - i * (len(words) // 4)])
                        augmented_texts.append(truncated)
                        augmented_labels.append(label)

        print(f"\nDataset sizes:")
        print(f"  Original: {len(X_text)} samples")
        print(f"  After augmentation: {len(augmented_texts)} samples")

        # Train/test split
        X_train, X_test, y_train, y_test = train_test_split(
            augmented_texts, augmented_labels, test_size=0.15, random_state=42
        )
        
        # Tokenize
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained('distilbert-base-uncased')
        
        print("Tokenizing training data...")
        train_encoded = self.encode_texts(X_train)
        print("Tokenizing test data...")
        test_encoded = self.encode_texts(X_test)

        # Store test data for evaluation
        self.X_test_text = X_test
        self.y_test_actual = np.array(y_test)

        # Initialize model
        self.model = BERTGradeNet(dropout=0.1)
        
        if freeze_bert:
            # Linear probing: freeze BERT, only train the head
            for param in self.model.bert.parameters():
                param.requires_grad = False
        else:
            # Fine-tune BERT (for larger datasets)
            # Unfreeze last few layers
            for name, param in self.model.bert.named_parameters():
                if 'layer.11' in name or 'layer.10' in name:
                    param.requires_grad = True
                else:
                    param.requires_grad = False

        # Optimizer - separate learning rates for BERT and head
        head_params = list(self.model.fc1.parameters()) + \
                      list(self.model.fc2.parameters()) + \
                      list(self.model.fc3.parameters())
        
        optimizer = optim.Adam([
            {'params': head_params, 'lr': 0.001},
            {'params': self.model.bert.parameters(), 'lr': 0.00002}  # Lower LR for BERT
        ], weight_decay=1e-5)
        
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=15, gamma=0.5)

        criterion = nn.MSELoss()

        # Training loop optimized for small datasets
        best_loss = float('inf')
        patience = 10
        patience_counter = 0
        batch_size = 8  # Larger batch for limited data

        n_samples = len(X_train)
        
        # Use DataLoader for efficient batching
        from torch.utils.data import TensorDataset, DataLoader
        train_dataset = TensorDataset(train_encoded['input_ids'], train_encoded['attention_mask'], torch.tensor(y_train).unsqueeze(1))
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

        for epoch in range(epochs):
            total_loss = 0
            n_batches = 0
            
            for batch in train_loader:
                batch_input = batch[0]
                batch_attention = batch[1]
                batch_labels = batch[2]

                optimizer.zero_grad()
                outputs = self.model(batch_input, attention_mask=batch_attention)
                loss = criterion(outputs, batch_labels)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
                n_batches += 1

            scheduler.step()
            avg_loss = total_loss / n_batches

            # Early stopping check
            if avg_loss < best_loss:
                best_loss = avg_loss
                patience_counter = 0
                # Save best model
                torch.save(self.model.state_dict(), self.model_path)
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"Early stopping at epoch {epoch}")
                    break
            
            if epoch % 10 == 0:
                print(f"Epoch {epoch}, Loss: {avg_loss:.4f}, LR: {scheduler.get_last_lr()[0]:.6f}")

        # Evaluation
        self.model.eval()
        with torch.no_grad():
            test_preds = self.model(
                test_encoded['input_ids'],
                attention_mask=test_encoded['attention_mask']
            ).numpy().flatten()
        
        # Calculate metrics
        mae = mean_absolute_error(y_test, test_preds)
        rmse = np.sqrt(mean_squared_error(y_test, test_preds))
        r2 = r2_score(y_test, test_preds)
        correlation = np.corrcoef(y_test, test_preds)[0, 1]
        
        # Baseline
        baseline_pred = float(y_train.mean())
        baseline_mae = mean_absolute_error(y_test, np.full_like(y_test, baseline_pred))
        baseline_rmse = np.sqrt(mean_squared_error(y_test, np.full_like(y_test, baseline_pred)))
        
        print(f"\n{'='*50}")
        print(f"BERT Linear Probe Performance (out of 30 points):")
        print(f"{'='*50}")
        print(f"MAE: {mae:.3f} (baseline: {baseline_mae:.3f})")
        print(f"RMSE: {rmse:.3f} (baseline: {baseline_rmse:.3f})")
        print(f"R^2 Score: {r2:.3f}")
        print(f"Correlation: {correlation:.3f}")
        print(f"Improvement over baseline:")
        print(f"  MAE: {(1 - mae/baseline_mae)*100:.1f}% better")
        print(f"  RMSE: {(1 - rmse/baseline_rmse)*100:.1f}% better")
        print(f"{'='*50}\n")

        print("BERT model trained and saved!")
        return r2

    def predict(self, answer: str, return_details: bool = False) -> dict:
        self.model.eval()
        
        # Tokenize
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained('distilbert-base-uncased')
        encoded = tokenizer(
            answer,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors='pt',
            return_attention_mask=True
        )

        with torch.no_grad():
            pred = self.model(
                encoded['input_ids'],
                attention_mask=encoded['attention_mask']
            ).item()

        # Clip to valid range
        score = float(max(0, min(30, pred)))
        
        if return_details:
            return {
                "score": round(score, 2),
                "percent": round(score / 30 * 100, 1),
                "grade": self._score_to_grade(score)
            }
        return score
    
    def _score_to_grade(self, score: float) -> str:
        """Convert numeric score to letter grade"""
        if score >= 27:
            return "A (Excellent)"
        elif score >= 24:
            return "B (Good)"
        elif score >= 21:
            return "C (Average)"
        elif score >= 18:
            return "D (Below Average)"
        else:
            return "F (Poor)"


class GradeModel:
    def __init__(self):
        self.vectorizer_path = "vectorizer.pkl"
        self.model_path = "grade_model.pt"
        self.grades = None
        self.responses = None
        self.training_config = None  # Track training configuration

        try:
            # Try to load existing model/vectorizer
            self.vectorizer = joblib.load(self.vectorizer_path)
            input_dim = len(self.vectorizer.get_feature_names_out())
            self.model = GradeNet(input_dim)
            self.model.load_state_dict(torch.load(self.model_path))
            self.model.eval()
            print("[OK] Loaded trained model.")
        except Exception as e:
            print(f"No trained model found: {e}, training a new one...")
            self.train_model()

    def train_model(self):
        # Load CSV
        df = pd.read_csv("ExamResponses.csv")

        # Store all responses and grades for future use
        self.grades = df["Grade/30.00"].astype(float).copy()
        # Collect all response columns
        response_cols = [col for col in df.columns if col.startswith("Response")]
        self.responses = []
        for col in response_cols:
            self.responses.extend(df[col].dropna().astype(str).tolist())
        
        # Store training config for future use
        self.training_config = {
            'n_samples': len(df),
            'n_responses': len(response_cols),
            'grade_range': (df['Grade/30.00'].min(), df['Grade/30.00'].max()),
            'grade_mean': float(df['Grade/30.00'].mean())
        }

        # Basic cleaning - use Response 8 as primary
        df_clean = df.dropna(subset=["Response 8", "Grade/30.00"])
        X_text = df_clean["Response 8"].astype(str)
        y = df_clean["Grade/30.00"].astype(float)

        # Data augmentation: Create additional training samples by truncating text
        # This is particularly useful for small datasets (only 174 samples)
        augmented_texts = []
        augmented_labels = []
        
        for text, label in zip(X_text, y):
            augmented_texts.append(text)  # Original
            augmented_labels.append(label)
            
            # Create truncated versions (data augmentation for small datasets)
            words = text.split()
            if len(words) > 20:  # Only augment longer texts
                for i in range(1, 4):
                    if len(words) > i * (len(words) // 4):
                        truncated = ' '.join(words[:len(words) - i * (len(words) // 4)])
                        augmented_texts.append(truncated)
                        augmented_labels.append(label)

        X_text_aug = pd.Series(augmented_texts)
        y_aug = pd.Series(augmented_labels)
        
        print(f"\nDataset sizes:")
        print(f"  Original: {len(X_text)} samples")
        print(f"  After augmentation: {len(X_text_aug)} samples")

        # Convert text to numeric vectors - use n-grams for better feature capture
        self.vectorizer = TfidfVectorizer(max_features=1500, ngram_range=(1, 2))
        X = self.vectorizer.fit_transform(X_text_aug).toarray()

        # Save vectorizer
        joblib.dump(self.vectorizer, self.vectorizer_path)

        # Train/test split - need to work with indices properly
        X_train, X_test, y_train, y_test = train_test_split(X, y_aug.values, test_size=0.15, random_state=42)
        
        # Store test indices
        df_clean = df.dropna(subset=["Response 8", "Grade/30.00"])
        all_indices = df_clean.index.tolist()
        test_ratio = int(len(all_indices) * 0.15)
        X_test_indices = all_indices[-test_ratio:] if test_ratio > 0 else []
        self.test_indices = X_test_indices
        self.y_test_actual = y_test.copy()

        # Store test data for later evaluation
        self.test_texts = [df_clean.loc[idx, 'Response 8'] for idx in X_test_indices]
        self.test_grades = y_test.copy()

        # Define neural net
        input_dim = X_train.shape[1]
        self.model = GradeNet(input_dim)

        criterion = nn.MSELoss()
        optimizer = optim.Adam(self.model.parameters(), lr=0.005, weight_decay=1e-5)
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.5)

        X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
        y_train_tensor = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1)

        # Train with more epochs and early stopping
        best_loss = float('inf')
        patience = 25
        patience_counter = 0
        
        for epoch in range(150):
            optimizer.zero_grad()
            outputs = self.model(X_train_tensor)
            loss = criterion(outputs, y_train_tensor)
            loss.backward()
            optimizer.step()
            scheduler.step()
            
            # Early stopping check
            if loss.item() < best_loss:
                best_loss = loss.item()
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"Early stopping at epoch {epoch}")
                    break
            
            if epoch % 20 == 0:
                print(f"Epoch {epoch}, Loss: {loss.item():.4f}, LR: {scheduler.get_last_lr()[0]:.6f}")

        # Evaluation
        self.model.eval()
        with torch.no_grad():
            preds = self.model(torch.tensor(X_test, dtype=torch.float32)).numpy().flatten()
        
        # Calculate metrics
        mae = mean_absolute_error(y_test, preds)
        rmse = np.sqrt(mean_squared_error(y_test, preds))
        r2 = r2_score(y_test, preds)
        
        # Correlation with actual grades
        correlation = np.corrcoef(y_test, preds)[0, 1]
        
        # Baseline (mean predictor)
        baseline_pred = float(y_train.mean())
        baseline_mae = mean_absolute_error(y_test, np.full_like(y_test, baseline_pred))
        baseline_rmse = np.sqrt(mean_squared_error(y_test, np.full_like(y_test, baseline_pred)))
        
        print(f"\n{'='*50}")
        print(f"Model Performance (out of 30 points):")
        print(f"{'='*50}")
        print(f"MAE: {mae:.3f} (baseline: {baseline_mae:.3f})")
        print(f"RMSE: {rmse:.3f} (baseline: {baseline_rmse:.3f})")
        print(f"R^2 Score: {r2:.3f}")
        print(f"Correlation: {correlation:.3f}")
        print(f"{'='*50}\n")

        # Save trained model
        torch.save(self.model.state_dict(), self.model_path)
        print("Model trained and saved!")

    def predict(self, answer: str, return_details: bool = False) -> dict:
        # Convert text to TF-IDF vector
        X_vec = self.vectorizer.transform([answer]).toarray()
        X_tensor = torch.tensor(X_vec, dtype=torch.float32)

        with torch.no_grad():
            pred = self.model(X_tensor).item()

        # Clip to valid range
        score = float(max(0, min(30, pred)))
        
        if return_details:
            return {
                "score": round(score, 2),
                "percent": round(score / 30 * 100, 1),
                "grade": self._score_to_grade(score)
            }
        return score
    
    def _score_to_grade(self, score: float) -> str:
        """Convert numeric score to letter grade"""
        if score >= 27:
            return "A (Excellent)"
        elif score >= 24:
            return "B (Good)"
        elif score >= 21:
            return "C (Average)"
        elif score >= 18:
            return "D (Below Average)"
        else:
            return "F (Poor)"
    
    def get_training_info(self) -> dict:
        """Return information about the training data and model"""
        if self.training_config:
            return self.training_config
        return None
