import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

print("Loading data...")
spidey = pd.read_csv('email_phishing_data.csv')

X = spidey.drop('label', axis=1)
y = spidey['label']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

log_reg = LogisticRegression(class_weight='balanced', random_state=42)
log_reg.fit(X_train_scaled, y_train)
y_pred_log = log_reg.predict(X_test_scaled)

rf_model = RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42)
rf_model.fit(X_train_scaled, y_train)
y_pred_rf = rf_model.predict(X_test_scaled)

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
plt.subplots_adjust(hspace=0.4)

cm_log = confusion_matrix(y_test, y_pred_log)
sns.heatmap(cm_log, annot=True, fmt='d', cmap='Blues', ax=axes[0, 0])
axes[0, 0].set_title('Logistic Regression: Confusion Matrix')
axes[0, 0].set_xlabel('Predicted')
axes[0, 0].set_ylabel('Actual')
axes[0, 0].set_xticklabels(['Safe', 'Phishing'])
axes[0, 0].set_yticklabels(['Safe', 'Phishing'])

cm_rf = confusion_matrix(y_test, y_pred_rf)
sns.heatmap(cm_rf, annot=True, fmt='d', cmap='Greens', ax=axes[0, 1])
axes[0, 1].set_title('Random Forest: Confusion Matrix')
axes[0, 1].set_xlabel('Predicted')
axes[0, 1].set_ylabel('Actual')
axes[0, 1].set_xticklabels(['Safe', 'Phishing'])
axes[0, 1].set_yticklabels(['Safe', 'Phishing'])

report_log = classification_report(y_test, y_pred_log, output_dict=True)
report_rf = classification_report(y_test, y_pred_rf, output_dict=True)

metrics = {
    'Algorithm': ['Logistic Regression', 'Logistic Regression', 'Random Forest', 'Random Forest'],
    'Metric': ['Precision (Class 1)', 'Recall (Class 1)', 'Precision (Class 1)', 'Recall (Class 1)'],
    'Score': [
        report_log['1']['precision'], report_log['1']['recall'],
        report_rf['1']['precision'], report_rf['1']['recall']
    ]
}

sns.barplot(x='Algorithm', y='Score', hue='Metric', data=pd.DataFrame(metrics), ax=axes[1, 0])
axes[1, 0].set_title('Precision vs Recall (Phishing Class)')
axes[1, 0].set_ylim(0, 1)

fig.delaxes(axes[1, 1])

print("Displaying plots now...")

plt.show()