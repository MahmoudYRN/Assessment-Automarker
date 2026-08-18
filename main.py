import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge


class EssayMarker:
    def __init__(self, csv_file, model_file="essay_model.pkl"):
        self.csv_file = csv_file
        self.model_file = model_file
        self.model = None

    def load_data(self):
        """Load the dataset."""
        df = pd.read_csv(self.csv_file)
        X = df["essay"]
        y = df["score"]
        return train_test_split(
            X, y,
            test_size=0.2,
            random_state=42
        )

    def create_model(self):
        """Create the machine learning pipeline."""
        self.model = Pipeline([
            ("tfidf", TfidfVectorizer()),
            ("regressor", Ridge())
        ])

    def train(self):
        """Train the model."""
        X_train, X_test, y_train, y_test = self.load_data()
        self.create_model()
        self.model.fit(X_train, y_train)
        print("Model trained!")

    def save_model(self):
        """Save the trained model."""
        joblib.dump(self.model, self.model_file)
        print(f"Model saved as '{self.model_file}'")

    def load_model(self):
        """Load a previously saved model."""
        self.model = joblib.load(self.model_file)
        print("Model loaded!")

    def predict(self, answer):
        """Predict the score of an essay."""
        score = self.model.predict([answer])[0]
        return round(score, 1)


def main():
    marker = EssayMarker("essays.csv")

    # Train and save
    marker.train()
    marker.save_model()

    # # Load model
    # marker.load_model()
    #
    # # Predict
    # essay = """
    # Public transport reduces traffic congestion and pollution.
    # """

    # score = marker.predict(essay)
    # print(f"Predicted score: {score}")


if __name__ == "__main__":
    main()