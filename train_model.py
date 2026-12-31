import platform
from importlib.metadata import version
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, f1_score

# 1. Memuat dataset Dry Bean
df = pd.read_excel("Dry_Bean_Dataset.xlsx")

X = df.drop(columns=["Class"])
y = df["Class"]

# 2. Encoding label kelas target
le = LabelEncoder()
y_encoded = le.fit_transform(y)

# 3. Pembagian data latih (80%) dan data uji/holdout (20%)
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)

# 4. Pipeline preprocessing & model SVC (sesuaikan parameter C/gamma dengan hasil tuning terbaikmu)
model_final = Pipeline([
    ("scaler", StandardScaler()),
    ("model", SVC(C=10, kernel="rbf", gamma="scale", random_state=42))
])

# 5. Melatih model pada data latih
model_final.fit(X_train, y_train)

# 6. Evaluasi model pada data uji
y_pred = model_final.predict(X_test)
akurasi = accuracy_score(y_test, y_pred)
macro_f1 = f1_score(y_test, y_pred, average="macro")

print(f"Jumlah data latih       : {len(X_train)}")
print(f"Jumlah data uji         : {len(X_test)}")
print(f"Accuracy pada data uji  : {akurasi:.4f}")
print(f"Macro F1 pada data uji  : {macro_f1:.4f}")

# 7. Menyimpan model dan metadata lengkap ke model_final.joblib
paket_model = {
    # Model hasil optimasi
    "model": model_final,

    # Informasi fitur
    "feature_names": X_train.columns.tolist(),
    "n_features": len(X_train.columns),

    # Informasi target dan pemetaan label
    "target_name": "Class",
    "class_names": le.classes_.tolist(),
    "label_mapping": {
        int(i): str(label)
        for i, label in enumerate(le.classes_)
    },

    # Informasi lingkungan training
    "python_version": platform.python_version(),
    "sklearn_version": version("scikit-learn"),
    "pandas_version": version("pandas"),
    "numpy_version": version("numpy"),
    "joblib_version": version("joblib")
}

joblib.dump(paket_model, "model_final.joblib")
print("Selesai! File 'model_final.joblib' berhasil disimpan.")