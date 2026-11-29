# Email Spam Classification

This project was completed as Task 1 of Month 1 of my Machine Learning internship at Arch Technologies. The main purpose was to build a model that can tell whether a message is spam or a normal message.

I used the SMS Spam Collection dataset from Kaggle to train and test the models. The project includes basic text cleaning, TF-IDF feature extraction, model training, and evaluation.

## About the Project

Spam messages often contain unwanted advertisements, suspicious links, prize offers, or other misleading content. In this project, I trained machine-learning models to identify these messages and separate them from normal messages.

The Python script can also work with other CSV datasets, as long as they contain a column for the message text and another column for its label.

## Dataset

- Dataset: SMS Spam Collection (Kaggle)
- File used: `spam.csv`
- Labels: Spam and Not Spam (Ham)

Before training, the data is checked for empty rows and duplicate messages. The labels are converted into numeric values so the models can use them: spam is represented by `1`, and normal messages by `0`.

The dataset used in my report contained 5,168 messages after cleaning:
- 4,516 normal messages
- 652 spam messages

## How the Project Works

The project follows these steps:

1. **Load the dataset:** Read the CSV file and identify the message and label columns.
2. **Clean the messages:** Convert text to lowercase, replace links, email addresses, and numbers with placeholder words, remove punctuation, and filter out common English stop words.
3. **Check the data:** Create a chart showing how many messages belong to each class.
4. **Split the data:** Divide the dataset into training and testing sets using an 80/20 split.
5. **Convert text into features:** Use TF-IDF to represent words and word pairs numerically.
6. **Train the models:** Train three different machine-learning algorithms.
7. **Compare the results:** Evaluate the models using accuracy, precision, recall, and F1-score.
8. **Save the model:** Save the model that performs best according to F1-score, along with the TF-IDF vectorizer.

## Machine-Learning Models

I tested the following models:

- Multinomial Naive Bayes
- Logistic Regression
- Linear Support Vector Machine (Linear SVM)

Class weighting was used for Logistic Regression and Linear SVM to help account for the smaller number of spam messages in the dataset.

## Results

The models were tested on the same test set. Here are the results from my evaluation:

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Linear SVM | 98.07% | 92.37% | 92.37% | 92.37% |
| Naive Bayes | 97.87% | 100.00% | 83.21% | 90.83% |
| Logistic Regression | 96.91% | 83.67% | 93.89% | 88.49% |

Linear SVM achieved the highest F1-score, so I selected it as the final model.

## Tools and Libraries

- Python
- Pandas
- Scikit-learn
- Matplotlib
- Seaborn
- Joblib

## Getting Started

### 1. Download or clone the project

Download the project files and open the project folder in your terminal or in Visual Studio Code.

### 2. Create a virtual environment

On Windows, run:

```bash
python -m venv venv
venv\Scripts\activate
```

On macOS or Linux, run:

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install the required libraries

```bash
pip install pandas scikit-learn matplotlib seaborn joblib
```

### 4. Add the dataset

Place the dataset CSV file in the project folder. In this example, the file is named `spam.csv`.

### 5. Run the script

```bash
python email_spam_classifier.py --data spam.csv
```

If the dataset is named `spam.csv` and is in the current folder, you can also run:

```bash
python email_spam_classifier.py
```

## Files Created When the Script Runs

The script creates the following files:

| File | Purpose |
|---|---|
| `01_class_distribution.png` | Shows the number of spam and normal messages |
| `02_cm_naive_bayes.png` | Confusion matrix for Naive Bayes |
| `02_cm_logistic_regression.png` | Confusion matrix for Logistic Regression |
| `02_cm_linear_svm.png` | Confusion matrix for Linear SVM |
| `model_comparison.csv` | Stores the evaluation results |
| `spam_model.pkl` | Stores the selected trained model |
| `tfidf_vectorizer.pkl` | Stores the TF-IDF vectorizer |

## Testing New Messages

After training, the saved model and vectorizer can be loaded to classify new messages. The project report also includes an interactive test script that allows a user to enter a message and receive a Spam or Not Spam prediction.

For example, a message containing a suspicious prize offer and a link may be classified as spam, while a simple message about arranging a meeting may be classified as not spam.

## Limitations

The model uses word patterns to make predictions, rather than understanding the actual meaning of a message. Because of this, very short messages or messages that mix normal text with spam-like words may sometimes be classified incorrectly. The results may also change when the model is used with a different dataset.

## Future Improvements

There are several ways this project could be improved in the future, such as trying different model settings, using cross-validation, adding extra text features, or training with a larger dataset containing actual emails.

## Project Structure

```text
email-spam-classification/
├── README.md
├── email_spam_classifier.py
├── spam.csv
├── model_comparison.csv
├── spam_model.pkl
├── tfidf_vectorizer.pkl
├── 01_class_distribution.png
├── 02_cm_naive_bayes.png
├── 02_cm_logistic_regression.png
└── 02_cm_linear_svm.png
```

## Acknowledgements

Dataset: SMS Spam Collection from Kaggle.

This project was completed as part of the Arch Technologies Machine Learning Internship (Month 1, Task 1).

