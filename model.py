import torch
import torch.nn as nn

class DummyNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(10, 1)

    def forward(self, x):
        return self.fc(x)

class GradeModel:
    def __init__(self):
        self.model = DummyNet()
        self.model.eval()

    def predict(self, answer: str) -> float:
        """
        Dummy prediction: returns a grade between 0-100.
        Later replace with real preprocessing and model forward pass.
        """
        grade = (len(answer) * 7) % 100
        return float(grade)
