from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
import streamlit as st


APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "best_model_pipeline.joblib"
METADATA_PATH = APP_DIR / "model_metadata.json"

st.set_page_config(
    page_title="Klasifikasi Risiko Penyakit Jantung — Demo Akademik",
    page_icon="❤️",
    layout="wide",
)


@st.cache_resource(show_spinner="Memuat model klasifikasi...")
def load_model(model_path: str) -> Any:
    """Load pipeline hasil training Kaggle. Path diberikan dari direktori aplikasi."""
    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"File model tidak ditemukan: {path.name}. "
            "Letakkan best_model_pipeline.joblib satu folder dengan app.py."
        )
    return joblib.load(path)


@st.cache_data(show_spinner=False)
def load_metadata(metadata_path: str) -> dict[str, Any]:
    """Load metadata hasil notebook Kaggle."""
    path = Path(metadata_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"File metadata tidak ditemukan: {path.name}. "
            "Letakkan model_metadata.json satu folder dengan app.py."
        )
    with path.open("r", encoding="utf-8") as metadata_file:
        data = json.load(metadata_file)
    if not isinstance(data, dict):
        raise ValueError("Struktur model_metadata.json harus berupa objek JSON.")
    return data


def prepare_input_frame(
    input_values: dict[str, Any],
    feature_columns: list[str],
    feature_dtypes: dict[str, str],
    categorical_features: list[str],
) -> pd.DataFrame:
    """Build one-row DataFrame in training column order and cast to training dtypes."""
    missing_values = [column for column in feature_columns if column not in input_values]
    missing_dtypes = [column for column in feature_columns if column not in feature_dtypes]
    if missing_values:
        raise ValueError(f"Input tidak memiliki fitur wajib: {missing_values}")
    if missing_dtypes:
        raise ValueError(f"Metadata tidak memiliki dtype untuk fitur: {missing_dtypes}")

    ordered_input = {column: input_values[column] for column in feature_columns}
    input_frame = pd.DataFrame([ordered_input], columns=feature_columns)

    for column in feature_columns:
        expected_dtype_name = str(feature_dtypes[column])
        expected_dtype = pd.api.types.pandas_dtype(expected_dtype_name)

        if column in categorical_features:
            is_supported_categorical_dtype = (
                pd.api.types.is_object_dtype(expected_dtype)
                or pd.api.types.is_string_dtype(expected_dtype)
                or isinstance(expected_dtype, pd.CategoricalDtype)
            )
            if not is_supported_categorical_dtype:
                raise TypeError(
                    f"Fitur kategorikal {column} memiliki dtype metadata yang tidak sesuai: "
                    f"{expected_dtype_name}"
                )
            # Pipeline dilatih dengan fitur kategorikal object; normalisasi ke object
            # menghindari perbedaan pandas object/string extension dtype saat deployment.
            input_frame[column] = input_frame[column].astype("object")
        else:
            input_frame[column] = pd.to_numeric(input_frame[column], errors="raise").astype(expected_dtype)

    if list(input_frame.columns) != feature_columns:
        raise ValueError("Urutan fitur input tidak identik dengan feature_columns metadata.")
    return input_frame


def predict_from_frame(model: Any, input_frame: pd.DataFrame) -> tuple[Any, np.ndarray, list[Any]]:
    """Run the exact prediction/probability calls used by the Streamlit UI."""
    prediction = model.predict(input_frame)[0]
    probabilities = np.asarray(model.predict_proba(input_frame)[0], dtype=float)
    model_classes = list(model.classes_)
    if len(probabilities) != len(model_classes):
        raise ValueError("Jumlah probabilitas tidak sesuai dengan jumlah kelas model.")
    return prediction, probabilities, model_classes


def percentage(value: Any) -> str:
    """Format nilai metrik yang memang dibaca dari metadata hasil training."""
    try:
        numeric_value = float(value)
    except (TypeError, ValueError):
        return "Tidak tersedia"
    if not np.isfinite(numeric_value):
        return "Tidak tersedia"
    return f"{numeric_value:.2%}"


def get_metric(model_info: dict[str, Any], section: str, metric: str, field: str = "") -> Any:
    value = model_info.get(section, {}).get(metric)
    if field:
        if isinstance(value, dict):
            return value.get(field)
        return None
    return value


def build_comparison_table(models_metadata: dict[str, Any]) -> pd.DataFrame:
    rows = []
    display_names = {
        "accuracy": "Accuracy",
        "precision": "Precision",
        "recall": "Recall",
        "f1_score": "F1-Score",
        "roc_auc": "ROC-AUC",
    }
    for model_name, model_info in models_metadata.items():
        row: dict[str, Any] = {"Model": model_name}
        for metric_key, metric_label in display_names.items():
            cv_mean = get_metric(model_info, "cv", metric_key, "mean")
            cv_std = get_metric(model_info, "cv", metric_key, "std")
            test_value = get_metric(model_info, "test", metric_key)
            row[f"CV {metric_label} Mean"] = cv_mean
            row[f"CV {metric_label} Std"] = cv_std
            row[f"Test {metric_label}"] = test_value
        rows.append(row)
    return pd.DataFrame(rows)


st.title("❤️ Klasifikasi Penyakit Jantung")
st.caption("Aplikasi demonstrasi machine learning berbasis pipeline scikit-learn — untuk edukasi dan penelitian.")

try:
    metadata = load_metadata(str(METADATA_PATH))
except Exception as exc:
    st.error(f"Gagal membaca metadata. {exc}")
    st.info("Jalankan seluruh notebook Kaggle sampai selesai, lalu salin model_metadata.json ke folder app.py.")
    st.stop()

try:
    model = load_model(str(MODEL_PATH))
except Exception as exc:
    st.error(f"Gagal memuat model. {exc}")
    st.info("Jalankan seluruh notebook Kaggle sampai selesai, lalu salin best_model_pipeline.joblib ke folder app.py.")
    st.stop()

required_metadata_keys = [
    "best_model_name", "feature_columns", "feature_dtypes",
    "categorical_features", "categorical_categories", "numeric_feature_stats", "models",
]
missing_metadata_keys = [key for key in required_metadata_keys if key not in metadata]
if missing_metadata_keys:
    st.error(f"Metadata tidak lengkap. Kunci yang hilang: {missing_metadata_keys}")
    st.stop()

best_model_name = str(metadata["best_model_name"])
models_metadata = metadata["models"]
best_model_info = models_metadata.get(best_model_name, {})
feature_columns = list(metadata["feature_columns"])
feature_dtypes = metadata["feature_dtypes"]
categorical_features = list(metadata["categorical_features"])
categorical_categories = metadata["categorical_categories"]
numeric_feature_stats = metadata["numeric_feature_stats"]

# Memastikan artefak yang diload sesuai dengan skema fitur metadata.
if not hasattr(model, "predict") or not hasattr(model, "predict_proba"):
    st.error("Artefak model tidak menyediakan predict() dan predict_proba(). Gunakan artefak pipeline dari notebook ini.")
    st.stop()
if not hasattr(model, "feature_names_in_"):
    st.warning("Model tidak mengekspos feature_names_in_. Pastikan artefak berasal dari notebook yang sesuai.")
else:
    stored_feature_names = list(model.feature_names_in_)
    if stored_feature_names != feature_columns:
        st.error("Urutan/nama fitur pada model tidak identik dengan feature_columns di metadata.")
        st.write("Fitur pada model:", stored_feature_names)
        st.write("Fitur pada metadata:", feature_columns)
        st.stop()

trained_sklearn_version = str(metadata.get("scikit_learn_version", "Tidak tercatat"))
current_sklearn_version = sklearn.__version__
if trained_sklearn_version != current_sklearn_version:
    st.warning(
        "Versi scikit-learn berbeda dari environment training. "
        f"Training: {trained_sklearn_version}; aplikasi: {current_sklearn_version}. "
        "Untuk menghindari masalah kompatibilitas pickle/joblib, instal versi yang sama dari requirements.txt hasil Kaggle."
    )

trained_python_short = str(metadata.get("python_version_short", "Tidak tercatat"))
current_python_short = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
if trained_python_short != "Tidak tercatat":
    trained_python_parts = trained_python_short.split(".")[:2]
    current_python_parts = current_python_short.split(".")[:2]
    if trained_python_parts != current_python_parts:
        st.warning(
            "Versi mayor/minor Python berbeda dari environment training. "
            f"Training: {trained_python_short}; aplikasi: {current_python_short}. "
            "Samakan Python bila memungkinkan, selain menyamakan scikit-learn."
        )

st.subheader("Ringkasan model hasil eksperimen Kaggle")
summary_col1, summary_col2, summary_col3, summary_col4 = st.columns(4)
summary_col1.metric("Model terpilih", best_model_name)
summary_col2.metric("CV Mean F1-Score", percentage(get_metric(best_model_info, "cv", "f1_score", "mean")))
summary_col3.metric("CV Mean ROC-AUC", percentage(get_metric(best_model_info, "cv", "roc_auc", "mean")))
summary_col4.metric("Test F1-Score", percentage(get_metric(best_model_info, "test", "f1_score")))

st.caption("Metrik di atas dibaca langsung dari model_metadata.json yang dibuat oleh notebook; aplikasi tidak menghitung atau mengarang metrik training.")

prediction_tab, comparison_tab = st.tabs(["Prediksi", "Perbandingan Model & Environment"])

feature_help = {
    "Age": "Usia dalam tahun.",
    "Sex": "Kategori jenis kelamin sebagaimana tercatat pada dataset.",
    "ChestPainType": "Kategori tipe nyeri dada sesuai kode dataset.",
    "RestingBP": "Tekanan darah saat istirahat. Nilai 0 akan diperlakukan sebagai missing oleh pipeline.",
    "Cholesterol": "Nilai kolesterol. Nilai 0 akan diperlakukan sebagai missing oleh pipeline.",
    "FastingBS": "Pilih 0 atau 1 sesuai pengkodean biner pada dataset.",
    "RestingECG": "Kategori hasil resting electrocardiogram sesuai kode dataset.",
    "MaxHR": "Denyut jantung maksimum yang tercatat.",
    "ExerciseAngina": "Kategori exercise-induced angina sesuai kode dataset.",
    "Oldpeak": "Nilai oldpeak sebagaimana tercatat pada dataset; rentang dapat mencakup nilai negatif.",
    "ST_Slope": "Kategori kemiringan segmen ST sesuai kode dataset.",
}

with prediction_tab:
    st.markdown("Masukkan nilai untuk seluruh fitur. Batas input dan pilihan kategori diambil dari statistik serta kategori aktual yang diekspor oleh notebook.")
    with st.form("heart_disease_prediction_form"):
        input_values: dict[str, Any] = {}
        numeric_columns = [column for column in feature_columns if column not in categorical_features]
        categorical_columns = [column for column in feature_columns if column in categorical_features]

        st.markdown("#### Fitur numerik")
        numeric_grid = st.columns(2)
        for index, column in enumerate(numeric_columns):
            if column not in numeric_feature_stats:
                st.error(f"Statistik numerik untuk fitur {column} tidak tersedia di metadata.")
                st.stop()
            stats = numeric_feature_stats[column]
            minimum = float(stats["min"])
            maximum = float(stats["max"])
            default_value = float(stats.get("default", stats["median"]))
            default_value = min(max(default_value, minimum), maximum)
            dtype_name = str(feature_dtypes.get(column, ""))
            with numeric_grid[index % 2]:
                if column == "FastingBS":
                    options = [value for value in (0, 1) if minimum <= value <= maximum]
                    if options != [0, 1]:
                        st.error("Metadata FastingBS tidak menunjukkan rentang biner 0 dan 1 seperti yang diharapkan.")
                        st.stop()
                    default_option = int(round(default_value))
                    if default_option not in options:
                        default_option = options[0]
                    selected_value = st.selectbox(
                        column,
                        options=options,
                        index=options.index(default_option),
                        help=feature_help.get(column),
                    )
                    input_values[column] = int(selected_value)
                elif dtype_name.startswith(("int", "uint")):
                    min_input = int(np.floor(minimum))
                    max_input = int(np.ceil(maximum))
                    value_input = int(round(default_value))
                    input_values[column] = st.number_input(
                        column,
                        min_value=min_input,
                        max_value=max_input,
                        value=value_input,
                        step=1,
                        help=feature_help.get(column, "Nilai fitur numerik sesuai rentang dataset."),
                    )
                else:
                    input_values[column] = st.number_input(
                        column,
                        min_value=minimum,
                        max_value=maximum,
                        value=default_value,
                        step=0.1,
                        format="%.2f",
                        help=feature_help.get(column, "Nilai fitur numerik sesuai rentang dataset."),
                    )

        st.markdown("#### Fitur kategorikal")
        categorical_grid = st.columns(2)
        for index, column in enumerate(categorical_columns):
            options = [str(value) for value in categorical_categories.get(column, [])]
            if not options:
                st.error(f"Daftar kategori untuk fitur {column} kosong pada metadata.")
                st.stop()
            with categorical_grid[index % 2]:
                input_values[column] = st.selectbox(
                    column,
                    options=options,
                    help=feature_help.get(column, "Pilih kategori yang tersedia pada dataset training."),
                )

        submitted = st.form_submit_button("Jalankan prediksi", type="primary", width="stretch")

    if submitted:
        zero_input_columns = [
            column for column in ["RestingBP", "Cholesterol"]
            if column in input_values and float(input_values[column]) == 0.0
        ]
        if zero_input_columns:
            st.warning(
                "Nilai 0 dimasukkan pada " + ", ".join(zero_input_columns) + ". "
                "Sesuai pipeline training, nilai tersebut akan diperlakukan sebagai missing dan diimputasi menggunakan median non-zero yang dipelajari dari data training."
            )

        try:
            input_frame = prepare_input_frame(
                input_values, feature_columns, feature_dtypes, categorical_features
            )
            prediction, probabilities, model_classes = predict_from_frame(model, input_frame)
        except Exception as exc:
            st.error(f"Prediksi gagal dijalankan: {exc}")
            st.stop()

        result_col1, result_col2 = st.columns([1, 2])
        with result_col1:
            st.metric("Kelas prediksi (kode CSV)", str(int(prediction)))
        with result_col2:
            st.markdown("**Probabilitas untuk masing-masing kelas**")
            probability_rows = []
            for class_value, probability in zip(model_classes, probabilities):
                probability_rows.append({
                    "Kelas target": str(int(class_value)),
                    "Probabilitas": float(probability),
                })
                st.write(f"Kelas {int(class_value)} — {float(probability):.2%}")
                st.progress(float(np.clip(probability, 0.0, 1.0)))
            st.dataframe(pd.DataFrame(probability_rows), hide_index=True, width="stretch")

        st.info(
            "Verifikasi pemetaan label: aplikasi menampilkan kode 0 dan 1 persis seperti kolom HeartDisease pada CSV. "
            "Makna klinis masing-masing kode belum diverifikasi dari file CSV saja; periksa dokumentasi sumber dataset Kaggle sebelum menyebut kelas sebagai 'memiliki' atau 'tidak memiliki' penyakit."
        )
        with st.expander("Lihat DataFrame input yang dikirim ke pipeline"):
            st.dataframe(input_frame, width="stretch")

st.divider()
st.warning(
    "DISCLAIMER MEDIS: Aplikasi ini hanya untuk edukasi dan penelitian akademik. "
    "Aplikasi bukan alat diagnosis, skrining klinis, atau pengganti konsultasi tenaga medis. "
    "Jangan gunakan hasil prediksi untuk mengambil keputusan medis."
)

with comparison_tab:
    st.subheader("Perbandingan performa seluruh model")
    comparison_table = build_comparison_table(models_metadata)
    if comparison_table.empty:
        st.info("Data perbandingan model belum tersedia pada metadata.")
    else:
        comparison_table = comparison_table.sort_values(
            by=["CV F1-Score Mean", "CV ROC-AUC Mean"],
            ascending=False,
            na_position="last",
        ).reset_index(drop=True)
        # Round numerik tanpa pandas Styler agar tidak bergantung pada Jinja2.
        numeric_comparison_columns = comparison_table.select_dtypes(include="number").columns
        comparison_table.loc[:, numeric_comparison_columns] = comparison_table.loc[:, numeric_comparison_columns].round(4)
        st.dataframe(comparison_table, hide_index=True, width="stretch")
        st.caption("Seluruh metrik di tabel berasal dari model_metadata.json hasil eksekusi notebook Kaggle. Angka ditampilkan dengan presisi empat desimal.")

    st.subheader("Informasi environment training dan aplikasi")
    environment = metadata.get("library_versions", {})
    environment_rows = [
        {"Komponen": "Python training (sys.version)", "Versi": metadata.get("python_version", "Tidak tercatat")},
        {"Komponen": "Python aplikasi", "Versi": sys.version},
        {"Komponen": "scikit-learn training", "Versi": trained_sklearn_version},
        {"Komponen": "scikit-learn aplikasi", "Versi": current_sklearn_version},
    ]
    for package_name, package_version in environment.items():
        environment_rows.append({"Komponen": f"{package_name} training", "Versi": str(package_version)})
    st.dataframe(pd.DataFrame(environment_rows), hide_index=True, width="stretch")

    st.markdown("**Catatan kompatibilitas:** gunakan `requirements.txt` yang dibuat di Kaggle dan samakan versi Python mayor/minor serta scikit-learn dengan environment training untuk mengurangi risiko ketidakcocokan artefak joblib. Setelah smoke test lokal, pin Streamlit ke versi yang benar-benar sudah lolos uji.")
