from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from sklearn.model_selection import train_test_split

from sklearn.tree import DecisionTreeClassifier
from sklearn.tree import plot_tree

from sklearn.metrics import accuracy_score 
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix

df = pd.read_csv(Path(__file__).resolve().parent / "breast_cancer_wisconsin_clean.csv")

print(df.head())
print(df.shape)
print(df.info())
print(df.isnull().sum())
print(df["diagnosis"].value_counts())


x = df.drop("diagnosis", axis=1)
y = df["diagnosis"]

print(x.head())
print(x.shape)

print(y.head())
print(y.shape)

x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=.2,
    random_state=42,
    stratify = y,
)


print(x_train.head())
print(x_test.shape)

print(y_train.head())
print(y_test.shape)

# Same Decision Tree configuration as the GA fitness function and Performance_Evaluation.ipynb
# (identical before and after GA, so the comparison is fair).
model_of_decision_tree = DecisionTreeClassifier(
    criterion="gini",
    random_state=42,
)

model_of_decision_tree.fit(x_train , y_train )



y_pred = model_of_decision_tree.predict(x_test)
accuracy = accuracy_score(y_test , y_pred)

print ("Accuracy:  " , accuracy)
print ("classification Report :  " , classification_report (y_test, y_pred))
print ("confusion Matrix  :  " , confusion_matrix (y_test, y_pred))


plt.figure(figsize=(30, 18))


plot_tree(
    model_of_decision_tree,
    feature_names=x.columns,
    class_names=["Benign", "Malignant"],
    filled=True ,
    rounded=True,
    fontsize=7,
    max_depth=4,   # display only: show the first 4 levels of the (unrestricted) tree
)


# ax = plt.gca()

# for text in ax.texts:
#     bbox = text.get_bbox_patch()

#     if bbox is not None:
#         if "Benign" in text.get_text():
#             bbox.set_facecolor("#B7E4C7")

#         elif "Malignant" in text.get_text():
#             bbox.set_facecolor("#F4ACB7")

#         else:
#             bbox.set_facecolor("#FFE8A3")

#         bbox.set_edgecolor("#64748B")

plt.title(
    "Decision Tree Visualization",
    fontsize=20,
    fontweight="bold",
    color="#334155",
    pad=25
)
plt.tight_layout(pad=0.5)
plt.show()