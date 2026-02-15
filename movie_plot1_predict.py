import zipfile
import os
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, classification_report

zip_path = "C:/Users/walea/Downloads/archive.zip"
extract_path = "movie_dataset"

if not os.path.exists(extract_path):
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(extract_path)

def load_data(file_path):
    data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split(" ::: ")
            if len(parts) == 4:
                _, title, genre, description = parts
                data.append((genre, description))
    return pd.DataFrame(data, columns=["genre", "description"])

train_file = os.path.join(extract_path, "Genre Classification Dataset", "train_data.txt")
test_file = os.path.join(extract_path, "Genre Classification Dataset", "test_data.txt")
test_solution_file = os.path.join(extract_path, "Genre Classification Dataset", "test_data_solution.txt")

print("Loading dataset...")

train_df = load_data(train_file)
test_df = load_data(test_file)
test_solution_df = load_data(test_solution_file)

test_df["genre"] = test_solution_df["genre"]

train_df["description"] = train_df["description"].fillna("")
test_df["description"] = test_df["description"].fillna("")

print("Vectorizing text...")

tfidf = TfidfVectorizer(
    stop_words='english',
    max_features=10000,
    ngram_range=(1, 2)
)

X_train = tfidf.fit_transform(train_df["description"])
y_train = train_df["genre"]

X_test = tfidf.transform(test_df["description"])
y_test = test_df["genre"]

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, class_weight='balanced'),
    "Naive Bayes": MultinomialNB(),
    "Linear SVM": LinearSVC(class_weight='balanced')
}

best_model = None
best_accuracy = 0

for name, model in models.items():
    print("\n==============================")
    print("Training Model:", name)

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    print("Accuracy:", round(accuracy * 100, 2), "%")
    print(classification_report(y_test, predictions, zero_division=0))

    if accuracy > best_accuracy:
        best_accuracy = accuracy
        best_model = model

print("\nBest Model Selected:", type(best_model).__name__)
print("Best Accuracy:", round(best_accuracy * 100, 2), "%")

print("\nMovie Genre Predictor Ready!")

while True:
    user_input = input("\nEnter movie plot summary (or type 'exit' to quit): ")

    if user_input.lower() == "exit":
        print("Exiting program...")
        break

    user_vector = tfidf.transform([user_input])
    prediction = best_model.predict(user_vector)

    print("Predicted Genre:", prediction[0])
