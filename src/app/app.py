"""Antarmuka web Streamlit berbahasa Indonesia untuk Detektor Penyakit Daun Padi."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

import pandas as pd
from PIL import Image, UnidentifiedImageError
import streamlit as st

# Ensure project root is importable when launched via `streamlit run src/app/app.py`.
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import PathConfig
from src.models.predict import RiceLeafPredictor

LOW_CONFIDENCE_THRESHOLD = 0.65

FOOTER_DISCLAIMER = (
    "Catatan: Hasil skrining awal berbasis AI bersifat pendukung keputusan dan bukan diagnosis "
    "tunggal. Konfirmasikan kondisi tanaman bersama penyuluh pertanian (PPL) atau ahli agronomi."
)

CLASS_DISPLAY_NAMES: dict[str, str] = {
    "bacterial_blight": "Hawar Daun Bakteri (Bacterial Blight)",
    "bacterial_leaf_blight": "Hawar Daun Bakteri (Bacterial Leaf Blight)",
    "brown_spot": "Bercak Cokelat (Brown Spot)",
    "healthy": "Daun Sehat (Healthy)",
    "leaf_blast": "Blas Daun (Leaf Blast)",
    "blast": "Blas Daun (Blast)",
    "leaf_scald": "Hawar Pelepah (Leaf Scald)",
    "narrow_brown_spot": "Bercak Cokelat Sempit (Narrow Brown Spot)",
}

_BACTERIAL_BLIGHT_TIPS: list[str] = [
    "Hindari pemupukan nitrogen (urea) berlebihan yang memicu daun terlalu rimbun dan rentan bakteri.",
    "Atur drainase lahan dan hindari genangan air terlalu dalam saat gejala aktif.",
    "Bersihkan sisa tanaman terinfeksi serta gulma inang dan pilih varietas tahan pada musim berikutnya.",
]

_BLAST_TIPS: list[str] = [
    "Kurangi pemupukan nitrogen berlebih dan hindari kelembapan daun berkepanjangan.",
    "Jaga ketersediaan air irigasi yang stabil sesuai fase pertumbuhan tanaman.",
    "Konsultasikan dengan PPL atau ahli agronomi terkait varietas tahan maupun pengendalian lanjutan.",
]

AGRONOMIC_CARE_TIPS: dict[str, list[str]] = {
    "bacterial_blight": _BACTERIAL_BLIGHT_TIPS,
    "bacterial_leaf_blight": _BACTERIAL_BLIGHT_TIPS,
    "brown_spot": [
        "Periksa keseimbangan hara tanah (terutama kalium dan silikon) serta hindari cekaman hara.",
        "Gunakan benih sehat bersertifikat dan jaga pengairan tetap konsisten.",
        "Pantau perkembangan bercak pada beberapa rumpun sebelum menentukan tindakan lanjutan.",
    ],
    "healthy": [
        "Daun tampak sehat; lanjutkan pemantauan rutin pada beberapa titik di petak sawah.",
        "Pertahankan pemupukan berimbang dan jarak tanam agar sirkulasi udara tetap baik.",
        "Pantau kondisi air dan cuaca setempat untuk deteksi dini risiko penyakit.",
    ],
    "leaf_blast": _BLAST_TIPS,
    "blast": _BLAST_TIPS,
    "leaf_scald": [
        "Hindari populasi tanaman terlalu rapat dan kelebihan nitrogen yang memicu kelembapan tajuk.",
        "Bersihkan sisa jerami dan gulma di sekitar lahan setelah panen.",
        "Verifikasi kondisi lapangan bersama ahli agronomi sebelum melakukan penyemprotan.",
    ],
    "narrow_brown_spot": [
        "Pastikan kecukupan kalium dan pemupukan berimbang untuk menjaga ketahanan daun.",
        "Bersihkan gulma rumputan dan anakan liar di sekitar pematang.",
        "Pertimbangkan varietas toleran jika gejala muncul cukup luas menjelang pembungaan.",
    ],
}

DEFAULT_CARE_TIPS: list[str] = [
    "Amati beberapa rumpun di petak lahan untuk memastikan konsistensi gejala.",
    "Konsultasikan foto jarak dekat dan kondisi rumpun dengan PPL atau ahli agronomi.",
    "Periksa kondisi pengairan, jarak tanam, dan riwayat pemupukan terakhir.",
]


def _inject_botanical_theme() -> None:
    """Apply clean green botanical/agricultural theme and mobile-first styling."""
    st.markdown(
        """
        <style>
            @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

            html, body, .stApp, [class*="css"] {
                font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
                color: #0f172a;
            }

            .stApp {
                background: linear-gradient(180deg, #f4fbf6 0%, #f8fafc 45%, #f2f7f4 100%);
            }

            [data-testid="stSidebar"] {
                background-color: #ffffff;
                border-right: 1px solid #d1fae5;
            }

            [data-testid="stSidebar"] * {
                color: #0f172a;
            }

            .block-container {
                padding-top: 1.35rem;
                padding-bottom: 2.5rem;
                max-width: 1180px;
            }

            /* Hero Header Card */
            .rice-hero {
                background: linear-gradient(135deg, #14532d 0%, #166534 55%, #15803d 100%);
                color: #ffffff !important;
                padding: 1.35rem 1.6rem;
                border-radius: 16px;
                box-shadow: 0 10px 25px -12px rgba(20, 83, 45, 0.35);
                margin-bottom: 1.1rem;
            }
            .rice-hero-badge {
                display: inline-block;
                background: rgba(255, 255, 255, 0.18);
                color: #ffffff !important;
                font-size: 0.74rem;
                font-weight: 700;
                padding: 0.24rem 0.68rem;
                border-radius: 999px;
                margin-bottom: 0.55rem;
                letter-spacing: 0.02em;
            }
            .rice-hero h1 {
                color: #ffffff !important;
                font-size: 1.75rem !important;
                font-weight: 800 !important;
                margin: 0 0 0.3rem 0 !important;
                padding: 0 !important;
                line-height: 1.2 !important;
            }
            .rice-hero p {
                color: #ecfdf5 !important;
                font-size: 0.94rem;
                margin: 0;
                line-height: 1.45;
            }

            /* Clean Cards */
            [data-testid="stVerticalBlockBorderWrapper"] {
                background-color: #ffffff !important;
                border: 1px solid #bbf7d0 !important;
                border-radius: 14px !important;
                padding: 0.35rem 0.5rem;
                box-shadow: 0 4px 16px -10px rgba(15, 23, 42, 0.08);
            }

            [data-testid="stVerticalBlockBorderWrapper"] label,
            [data-testid="stVerticalBlockBorderWrapper"] p,
            [data-testid="stVerticalBlockBorderWrapper"] span {
                color: #1e293b;
            }

            /* Radio pill polish */
            [data-testid="stRadio"] > div[role="radiogroup"] {
                gap: 0.45rem;
                flex-wrap: wrap;
            }
            [data-testid="stRadio"] > div[role="radiogroup"] > label {
                background-color: #f0fdf4;
                border: 1px solid #bbf7d0;
                border-radius: 10px;
                padding: 0.38rem 0.78rem;
                margin-right: 0 !important;
                transition: all 0.18s ease;
            }

            /* File Uploader Dropzone */
            [data-testid="stFileUploaderDropzone"] {
                background-color: #f8fafc !important;
                border: 1.5px dashed #86efac !important;
                border-radius: 12px !important;
            }
            [data-testid="stFileUploaderDropzone"] * {
                color: #0f172a !important;
            }
            [data-testid="stFileUploaderDropzone"] button {
                background-color: #ffffff !important;
                color: #14532d !important;
                border: 1px solid #86efac !important;
                border-radius: 8px !important;
                font-weight: 600 !important;
            }

            /* Expander */
            [data-testid="stExpander"] {
                background-color: #ffffff !important;
                border: 1px solid #bbf7d0 !important;
                border-radius: 12px !important;
            }
            [data-testid="stExpander"] summary {
                color: #14532d !important;
                font-weight: 600 !important;
            }

            /* Tabs & Transition Effect */
            @keyframes tabFadeSlide {
                0% {
                    opacity: 0;
                    transform: translateY(10px) scale(0.992);
                }
                100% {
                    opacity: 1;
                    transform: translateY(0) scale(1);
                }
            }

            .stTabs [data-baseweb="tab-list"] {
                gap: 0.45rem;
                background-color: #ecfdf5;
                padding: 0.3rem;
                border-radius: 12px;
                border: 1px solid #bbf7d0;
            }
            .stTabs [data-baseweb="tab"] {
                border-radius: 9px;
                padding: 0.48rem 1rem;
                font-weight: 600;
                color: #166534 !important;
                transition: background-color 0.22s ease, color 0.22s ease, transform 0.18s ease !important;
            }
            .stTabs [data-baseweb="tab"]:hover {
                background-color: #dcfce7 !important;
                transform: translateY(-1px);
            }
            .stTabs [aria-selected="true"] {
                background-color: #15803d !important;
                color: #ffffff !important;
            }
            .stTabs [data-baseweb="tab-panel"] {
                animation: tabFadeSlide 0.32s cubic-bezier(0.22, 1, 0.36, 1) both;
            }

            /* Progress bar accent */
            .stProgress > div > div > div > div {
                background-color: #15803d;
            }

            /* Metric styling */
            [data-testid="stMetricValue"] {
                color: #14532d !important;
                font-weight: 700;
            }

            .rice-footer {
                margin-top: 1.5rem;
                padding-top: 0.9rem;
                border-top: 1px solid #bbf7d0;
                color: #475569 !important;
                font-size: 0.82rem;
                line-height: 1.45;
            }

            @media (prefers-reduced-motion: reduce) {
                .stTabs [data-baseweb="tab"],
                .stTabs [data-baseweb="tab-panel"],
                [data-testid="stRadio"] > div[role="radiogroup"] > label {
                    animation: none !important;
                    transition: none !important;
                }
            }

            @media (max-width: 768px) {
                .block-container {
                    padding-top: 0.75rem;
                    padding-left: 0.8rem;
                    padding-right: 0.8rem;
                    padding-bottom: 2rem;
                }
                .rice-hero {
                    padding: 1rem 1.1rem;
                    border-radius: 14px;
                    margin-bottom: 0.85rem;
                }
                .rice-hero-badge {
                    font-size: 0.68rem;
                    padding: 0.2rem 0.58rem;
                    margin-bottom: 0.45rem;
                }
                .rice-hero h1 {
                    font-size: 1.35rem !important;
                }
                .rice-hero p {
                    font-size: 0.84rem;
                }
                [data-testid="stVerticalBlockBorderWrapper"] {
                    border-radius: 12px !important;
                    padding: 0.25rem 0.35rem;
                }
                .stTabs [data-baseweb="tab-list"] {
                    width: 100%;
                }
                .stTabs [data-baseweb="tab"] {
                    flex: 1 1 0;
                    text-align: center;
                    padding: 0.55rem 0.5rem !important;
                    font-size: 0.86rem !important;
                }
                [data-testid="stRadio"] > div[role="radiogroup"] {
                    width: 100%;
                }
                [data-testid="stRadio"] > div[role="radiogroup"] > label {
                    flex: 1 1 calc(50% - 0.25rem);
                    justify-content: center;
                    font-size: 0.84rem !important;
                    padding: 0.45rem 0.5rem !important;
                }
                [data-testid="stMetricValue"] {
                    font-size: 1.2rem !important;
                }
                [data-testid="stMetricLabel"] {
                    font-size: 0.78rem !important;
                }
                .stButton > button, .stDownloadButton > button {
                    width: 100%;
                    min-height: 2.7rem;
                }
                .rice-footer {
                    font-size: 0.78rem;
                }
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _normalize_class_key(class_name: str) -> str:
    """Normalize raw class identifier for dictionary lookup."""
    return class_name.strip().lower().replace(" ", "_")


def format_class_label(class_name: str) -> str:
    """Return a clean Bahasa Indonesia display label for a predicted class key."""
    normalized = _normalize_class_key(class_name)
    return CLASS_DISPLAY_NAMES.get(normalized, class_name.replace("_", " ").title())


def get_care_tips(predicted_class: str) -> list[str]:
    """Return Bahasa Indonesia agronomic care tips for ``predicted_class``."""
    return AGRONOMIC_CARE_TIPS.get(_normalize_class_key(predicted_class), DEFAULT_CARE_TIPS)


@st.cache_resource(show_spinner="Memuat model...")
def load_predictor(checkpoint_path_str: str, mtime: float) -> RiceLeafPredictor:
    """Load and cache the trained RiceLeafPredictor keyed by checkpoint mtime."""
    _ = mtime
    return RiceLeafPredictor(checkpoint_path=Path(checkpoint_path_str), device="auto")


def _load_json_if_exists(path: Path) -> Any | None:
    """Safely read a JSON file if it exists, returning None on missing/invalid files."""
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _render_sidebar(predictor: RiceLeafPredictor) -> None:
    """Render a compact sidebar with concise photo tips and active model summary."""
    with st.sidebar:
        st.subheader("Tips Foto Daun Padi")
        st.markdown(
            "- Gunakan cahaya cukup dan tidak terlalu silau.\n"
            "- Arahkan fokus ke area daun bergejala.\n"
            "- Penuhi sebagian besar bingkai dengan daun."
        )
        st.markdown("---")
        st.caption(
            f"Model: **{predictor.backbone}** • "
            f"Input: **{predictor.image_size[0]}×{predictor.image_size[1]}** • "
            f"Kelas: **{len(predictor.class_names)}**"
        )


def _render_quick_guide(predictor: RiceLeafPredictor) -> None:
    """Render a compact mobile-friendly expander for photo tips and model info."""
    with st.expander("Tips Foto & Info Model"):
        st.markdown(
            "- **Cahaya jelas:** Hindari bayangan gelap atau silau langsung.\n"
            "- **Fokus gejala:** Arahkan kamera ke bagian daun yang tampak berbercak/berubah warna.\n"
            "- **Bingkai penuh:** Dekatkan kamera agar daun memenuhi area foto."
        )
        st.caption(
            f"Arsitektur: {predictor.backbone} • "
            f"Resolusi: {predictor.image_size[0]}×{predictor.image_size[1]} • "
            f"Jumlah kelas: {len(predictor.class_names)}"
        )


def _render_detection_tab(predictor: RiceLeafPredictor) -> None:
    """Render the image input, prediction results, and care tips tab."""
    col_left, col_right = st.columns([1.0, 1.15], gap="large")

    image_source: Any = None
    rgb_image: Image.Image | None = None
    image_error: str | None = None
    source_caption = "Gambar Daun Padi"

    with col_left:
        with st.container(border=True):
            st.subheader("1. Input Gambar")
            input_mode = st.radio(
                "Metode input",
                options=["Unggah Gambar", "Scan Kamera Langsung"],
                horizontal=True,
                label_visibility="collapsed",
            )

            if input_mode == "Unggah Gambar":
                image_source = st.file_uploader(
                    "Pilih file foto daun padi",
                    type=["jpg", "jpeg", "png", "webp"],
                )
                source_caption = "Pratinjau Gambar"
            else:
                image_source = st.camera_input("Ambil foto daun padi")
                source_caption = "Hasil Kamera"

        if image_source is not None:
            try:
                image = Image.open(image_source)
                image.load()
                rgb_image = image.convert("RGB")
                with st.container(border=True):
                    st.image(rgb_image, caption=source_caption, use_container_width=True)
            except (UnidentifiedImageError, OSError, ValueError) as exc:
                image_error = str(exc)
                st.error(f"File gambar tidak valid: {image_error}")

        _render_quick_guide(predictor)

    with col_right:
        if rgb_image is None:
            with st.container(border=True):
                st.subheader("2. Hasil Prediksi")
                if image_error:
                    st.warning("Silakan pilih atau ambil ulang foto berformat JPG, PNG, atau WEBP.")
                else:
                    st.caption(
                        "Unggah foto atau gunakan scan kamera di sebelah kiri untuk melihat "
                        "hasil deteksi, probabilitas kelas, dan saran penanganan awal."
                    )
            return

        result = predictor.predict_pil(rgb_image, top_k=len(predictor.class_names))
        predicted_label = format_class_label(result.predicted_class)
        confidence_pct = result.confidence * 100.0

        with st.container(border=True):
            st.subheader("2. Hasil Prediksi")
            m1, m2 = st.columns([1.45, 1.0])
            with m1:
                st.metric("Kondisi Terdeteksi", predicted_label)
                st.caption(f"Kode kelas: `{result.predicted_class}`")
            with m2:
                st.metric("Keyakinan", f"{confidence_pct:.1f}%")

            st.progress(min(max(float(result.confidence), 0.0), 1.0))

            if result.confidence < LOW_CONFIDENCE_THRESHOLD:
                second_cls, second_prob = (
                    result.top_k[1] if len(result.top_k) > 1 else (result.predicted_class, result.confidence)
                )
                st.warning(
                    f"Keyakinan masih rendah ({confidence_pct:.1f}%). Coba ambil foto lebih dekat "
                    "dengan cahaya jelas dan fokus ke permukaan daun. "
                    f"Alternatif terdekat: **{format_class_label(second_cls)}** ({second_prob * 100:.1f}%)."
                )
            else:
                st.success(f"Terdeteksi **{predicted_label}** ({confidence_pct:.1f}%).")

        with st.container(border=True):
            st.subheader("3. Probabilitas Tiap Kelas")
            prob_rows = [
                {
                    "Kondisi": format_class_label(cls_name),
                    "Kelas": cls_name,
                    "Probabilitas": float(prob),
                }
                for cls_name, prob in result.probabilities.items()
            ]
            prob_df = pd.DataFrame(prob_rows).sort_values("Probabilitas", ascending=False)
            chart_df = prob_df.assign(
                Persentase=lambda df: (df["Probabilitas"] * 100.0).round(2)
            ).set_index("Kelas")[["Persentase"]]
            st.bar_chart(chart_df, color="#15803d")

            display_df = prob_df.assign(
                Keyakinan=lambda df: (df["Probabilitas"] * 100.0).map("{:.2f}%".format)
            )[["Kondisi", "Kelas", "Keyakinan"]]
            st.dataframe(display_df, hide_index=True, use_container_width=True)

        with st.container(border=True):
            st.subheader("4. Saran Penanganan Awal")
            for tip in get_care_tips(result.predicted_class):
                st.markdown(f"- {tip}")


def _render_evaluation_tab(paths: PathConfig) -> None:
    """Render model comparison and evaluation metrics if available."""
    comparison_csv = paths.evaluation_dir / "comparison_table.csv"
    comparison_json = paths.evaluation_dir / "comparison_summary.json"
    cv_history_json = paths.cv_dir / "cv_history.json"

    if not comparison_csv.is_file():
        st.info("Data evaluasi model belum tersedia.")
        return

    with st.container(border=True):
        st.subheader("Perbandingan Baseline vs. ResNet-18")
        comp_df = pd.read_csv(comparison_csv)
        model_name_map = {
            "baseline": "Baseline (Random Forest)",
            "cv": "ResNet-18",
            "cv_model": "ResNet-18",
        }

        baseline_row = comp_df[comp_df["model"] == "baseline"]
        cv_row = comp_df[comp_df["model"].isin(["cv", "cv_model"])]

        if not baseline_row.empty and not cv_row.empty:
            b = baseline_row.iloc[0]
            c = cv_row.iloc[0]
            acc_delta = (float(c["accuracy"]) - float(b["accuracy"])) * 100.0
            f1_delta = (float(c["f1_macro"]) - float(b["f1_macro"])) * 100.0

            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Akurasi Baseline", f"{float(b['accuracy']) * 100:.2f}%")
            k2.metric("Akurasi ResNet-18", f"{float(c['accuracy']) * 100:.2f}%", delta=f"{acc_delta:+.2f}%")
            k3.metric("F1 Baseline", f"{float(b['f1_macro']) * 100:.2f}%")
            k4.metric("F1 ResNet-18", f"{float(c['f1_macro']) * 100:.2f}%", delta=f"{f1_delta:+.2f}%")

        formatted_comp = pd.DataFrame(
            {
                "Model": comp_df["model"].map(lambda m: model_name_map.get(str(m), str(m))),
                "Akurasi": comp_df["accuracy"].map(lambda v: f"{float(v) * 100:.2f}%"),
                "Presisi (Makro)": comp_df["precision_macro"].map(lambda v: f"{float(v) * 100:.2f}%"),
                "Recall (Makro)": comp_df["recall_macro"].map(lambda v: f"{float(v) * 100:.2f}%"),
                "F1 (Makro)": comp_df["f1_macro"].map(lambda v: f"{float(v) * 100:.2f}%"),
                "Sampel Uji": comp_df["num_samples"].astype(int),
            }
        )
        st.dataframe(formatted_comp, hide_index=True, use_container_width=True)

    cm_col1, cm_col2 = st.columns(2, gap="large")
    baseline_cm_path = paths.evaluation_dir / "baseline_confusion_matrix.png"
    cv_cm_path = paths.evaluation_dir / "cv_confusion_matrix.png"

    with cm_col1:
        if baseline_cm_path.is_file():
            with st.container(border=True):
                st.image(
                    str(baseline_cm_path),
                    caption="Confusion Matrix — Random Forest",
                    use_container_width=True,
                )
    with cm_col2:
        if cv_cm_path.is_file():
            with st.container(border=True):
                st.image(
                    str(cv_cm_path),
                    caption="Confusion Matrix — ResNet-18",
                    use_container_width=True,
                )

    summary_data = _load_json_if_exists(comparison_json)
    cv_summary = (
        summary_data.get("cv") or summary_data.get("cv_model")
        if isinstance(summary_data, dict)
        else None
    )
    if isinstance(cv_summary, dict) and isinstance(cv_summary.get("per_class_report"), dict):
        with st.container(border=True):
            st.subheader("Metrik per Kelas (ResNet-18)")
            per_class_rows = []
            for key, vals in cv_summary["per_class_report"].items():
                if key in {"accuracy", "macro avg", "weighted avg"} or not isinstance(vals, dict):
                    continue
                per_class_rows.append(
                    {
                        "Kondisi": format_class_label(key),
                        "Kelas": key,
                        "Presisi": f"{float(vals.get('precision', 0.0)) * 100:.2f}%",
                        "Recall": f"{float(vals.get('recall', 0.0)) * 100:.2f}%",
                        "F1-Score": f"{float(vals.get('f1-score', 0.0)) * 100:.2f}%",
                        "Jumlah": int(vals.get("support", 0)),
                    }
                )
            if per_class_rows:
                st.dataframe(pd.DataFrame(per_class_rows), hide_index=True, use_container_width=True)

    history_data = _load_json_if_exists(cv_history_json)
    if isinstance(history_data, list) and history_data:
        with st.container(border=True):
            st.subheader("Riwayat Pelatihan ResNet-18")
            hist_df = pd.DataFrame(history_data).set_index("epoch")
            chart_col1, chart_col2 = st.columns(2, gap="large")
            with chart_col1:
                loss_cols = [c for c in ("train_loss", "val_loss") if c in hist_df.columns]
                if loss_cols:
                    st.line_chart(
                        hist_df[loss_cols].rename(columns={"train_loss": "Train Loss", "val_loss": "Val Loss"})
                    )
            with chart_col2:
                metric_cols = [c for c in ("train_accuracy", "val_accuracy", "val_f1_macro") if c in hist_df.columns]
                if metric_cols:
                    st.line_chart(
                        hist_df[metric_cols].rename(
                            columns={
                                "train_accuracy": "Train Acc",
                                "val_accuracy": "Val Acc",
                                "val_f1_macro": "Val F1",
                            }
                        )
                    )


def main() -> None:
    """Render the Streamlit web application."""
    st.set_page_config(
        page_title="Detektor Penyakit Daun Padi",
        page_icon="🌾",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    _inject_botanical_theme()

    st.markdown(
        """
        <div class="rice-hero">
            <div class="rice-hero-badge">SKRINING AWAL • RESNET-18 • 6 KELAS</div>
            <h1>🌾 Detektor Penyakit Daun Padi</h1>
            <p>Deteksi awal penyakit daun padi secara cepat melalui unggah foto atau scan kamera.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    paths = PathConfig()
    checkpoint_path = paths.cv_dir / "best_model.pt"

    if not checkpoint_path.is_file():
        st.error("File model `best_model.pt` tidak ditemukan.")
        return

    predictor = load_predictor(str(checkpoint_path), checkpoint_path.stat().st_mtime)
    _render_sidebar(predictor)

    tab_deteksi, tab_evaluasi = st.tabs(["Deteksi & Scan", "Evaluasi Model"])

    with tab_deteksi:
        _render_detection_tab(predictor)

    with tab_evaluasi:
        _render_evaluation_tab(paths)

    st.markdown(f'<div class="rice-footer">{FOOTER_DISCLAIMER}</div>', unsafe_allow_html=True)


if __name__ == "__main__":
    main()