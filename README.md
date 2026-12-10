<h1>SMS Spam Detection using Machine Learning</h1>
A machine learning project that classifies SMS messages as spam or ham (not spam) using Natural Language Processing (NLP) and the Multinomial Naive Bayes algorithm.

Project Overview
This project uses the SMS Spam Collection dataset to train a text-classification model. Message text is converted into numerical features with Scikit-learn's CountVectorizer, then a Multinomial Naive Bayes classifier learns to distinguish spam messages from legitimate messages.

Features
Loads and inspects the SMS dataset using Pandas.
Removes unused dataset columns.
Converts the message categories into binary labels:
0 — Ham (not spam)
1 — Spam
Converts message text into a bag-of-words feature matrix using CountVectorizer.
Splits the data into training and testing sets.
Trains a MultinomialNB classifier.
Accepts a message from the user and predicts whether it is spam.
Calculates the model's test accuracy using clf.score().
Technologies and Libraries
Python — programming language
Pandas — dataset loading and manipulation
NumPy — array operations
Scikit-learn — text vectorization, train/test split, and model training
Multinomial Naive Bayes — classification algorithm
Google Colab / Jupyter Notebook — development environment
Repository Structure
.
├── ML_TASK4_SPAMSMSDETECTION.ipynb   # Project notebook
├── spam.csv                          # Dataset (add this file to the project)
└── README.md                         # Project documentation

Dataset note: The notebook reads the dataset from /content/spam.csv, which is a Google Colab path. If you run it locally, update the path to the location of spam.csv on your computer. The dataset is not embedded in the notebook, so make sure you obtain it and place it in the project directory before running the notebook.

Dataset
The notebook expects a CSV file named spam.csv, encoded using latin-1. It expects the original SMS Spam Collection-style columns:

v1 — message category (ham or spam)
v2 — SMS message text
Unnamed: 2, Unnamed: 3, Unnamed: 4 — extra columns removed during data cleaning
The notebook drops the three unused columns and renames v1 and v2 to Category and Message.

How It Works
Import dependencies: Load Pandas, NumPy, and the required Scikit-learn tools.
Load the data: Read spam.csv with latin-1 encoding.
Inspect and clean: Check the dataset and remove the unused Unnamed columns.
Prepare labels: Create a Spam column, assigning 1 to spam messages and 0 to ham messages.
Vectorize text: Use CountVectorizer to transform the message text into numerical word-count features.
Split the dataset: Use train_test_split with a 70% training / 30% testing split and random_state=42.
Train the model: Fit a MultinomialNB classifier on the training data.
Predict a message: Transform a user-entered message with the same fitted vectorizer and pass it to the trained classifier.
Evaluate: Calculate test accuracy with clf.score(X_test, Y_test).
Installation and Setup
1. Clone the repository
git clone https://github.com/Imad-Aiman/Spam-Message-Detection
cd SPAMSMSDETECTION
2. Install the dependencies
pip install pandas numpy scikit-learn matplotlib jupyter
3. Add the dataset
Place spam.csv in the project directory. If you are using Google Colab, upload the file to the runtime or mount it at /content/spam.csv.

4. Run the notebook
Open ML_TASK4_SPAMSMSDETECTION.ipynb in Jupyter Notebook or Google Colab and run the cells in order.

If running locally, change:

data = pd.read_csv('/content/spam.csv', encoding='latin-1')
to:

data = pd.read_csv('spam.csv', encoding='latin-1')
Example Prediction
When the notebook reaches the prediction cell, enter an SMS message when prompted:

Enter a Message: Congratulations! You have won a free prize. Claim now!
The model returns a numeric prediction:

1 indicates Spam
0 indicates Ham (not spam)
The notebook currently prints the numeric class. You can make the output more readable by replacing its prediction cell with:

sample = input("Enter a message: ")
message_vector = cv.transform([sample])
prediction = clf.predict(message_vector)[0]

print("Spam" if prediction == 1 else "Ham (Not Spam)")
Model Evaluation
The notebook evaluates the trained model on the held-out test set using:

clf.score(X_test, Y_test)
This returns the model's accuracy on the 30% test split. Run the final notebook cell to obtain the actual score. No specific accuracy value is stated here because it is not recorded in the notebook source.

Current Scope and Possible Improvements
The current implementation is a basic SMS spam classifier. Possible future enhancements include:

Display precision, recall, F1-score, and a confusion matrix.
Use a stratified train/test split to preserve class proportions.
Compare CountVectorizer with TfidfVectorizer.
Tune vectorizer and classifier parameters using cross-validation.
Add input validation and clearer prediction output.
Save the trained model and vectorizer with joblib for reuse without retraining.
Build a simple web interface using Streamlit or Flask.
Test the model with a separate set of real-world messages.
Limitations
Predictions depend on the dataset used for training and may not generalize to every type of message.
The current notebook uses word-count features and does not include a dedicated text-cleaning pipeline.
The model returns a class label; the notebook does not currently display prediction confidence.
The notebook requires the dataset file separately.

Author
Imad Aiman

GitHub: Imad-Aiman

If you find this project useful, feel free to explore the notebook, try your own SMS examples, and suggest improvements.




