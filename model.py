import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
import joblib


class GradeNet(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, 128)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(128, 1)

    def forward(self, x):
        return self.fc2(self.relu(self.fc1(x)))


class GradeModel:
    def __init__(self):
        self.vectorizer_path = "vectorizer.pkl"
        self.model_path = "grade_model.pt"

        try:
            # Try to load existing model/vectorizer
            self.vectorizer = joblib.load(self.vectorizer_path)
            input_dim = len(self.vectorizer.get_feature_names_out())
            self.model = GradeNet(input_dim)
            self.model.load_state_dict(torch.load(self.model_path))
            self.model.eval()
            print("✅ Loaded trained model.")
        except:
            print("No trained model found, training a new one...")
            self.train_model()

    def train_model(self):
        # Load CSV
        df = pd.read_csv("ExamResponses.csv")

        # Basic cleaning
        df = df.dropna(subset=["Response 8", "Grade/30.00"])
        X_text = df["Response 8"].astype(str)
        y = (df["Grade/30.00"].astype(float))

        # Convert text to numeric vectors
        self.vectorizer = TfidfVectorizer(max_features=1000)
        X = self.vectorizer.fit_transform(X_text).toarray()

        # Save vectorizer
        joblib.dump(self.vectorizer, self.vectorizer_path)

        # Train/test split
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        # Define simple neural net
        input_dim = X_train.shape[1]
        self.model = GradeNet(input_dim)

        criterion = nn.MSELoss()
        optimizer = optim.Adam(self.model.parameters(), lr=0.01)

        X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
        y_train_tensor = torch.tensor(y_train.values, dtype=torch.float32).unsqueeze(1)

        # Train few epochs
        for epoch in range(50):
            optimizer.zero_grad()
            outputs = self.model(X_train_tensor)
            loss = criterion(outputs, y_train_tensor)
            loss.backward()
            optimizer.step()
            if epoch % 10 == 0:
                print(f"Epoch {epoch}, Loss: {loss.item():.4f}")

        X_test_t = torch.tensor(X_test, dtype=torch.float32)
        y_test_t = torch.tensor(y_test.values, dtype=torch.float32).unsqueeze(1)

        self.model.eval()
        with torch.no_grad():
            preds = self.model(X_test_t)
        mae = (preds - y_test_t).abs().mean().item()
        rmse = ((preds - y_test_t) ** 2).mean().sqrt().item()

        baseline_pred = float(y_train.mean())
        baseline_mae = (y_test_t - baseline_pred).abs().mean().item()
        print(f"MAE {mae:.2f} | RMSE {rmse:.2f} | baseline MAE {baseline_mae:.2f} (out of 30)")

        # Save trained model
        torch.save(self.model.state_dict(), self.model_path)
        print("Model trained and saved!")

    def predict(self, answer: str) -> float:
        # Convert text to TF-IDF vector
        X_vec = self.vectorizer.transform([answer]).toarray()
        X_tensor = torch.tensor(X_vec, dtype=torch.float32)

        with torch.no_grad():
            pred = self.model(X_tensor).item()

        # Clip to range 0–100
        return float(max(0, min(30, pred)))
