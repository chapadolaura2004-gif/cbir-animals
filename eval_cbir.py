import os
import pathlib
from typing import List, Dict
import numpy as np
import pandas as pd
import faiss
from PIL import Image
from feature_extractor import get_feature_extractor

# Evitar conflicto OpenMP (FAISS + PyTorch)
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# === RUTAS BASE ===
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
IMAGES_PATH = os.path.join(BASE_DIR, "images")
QUERIES_PATH = os.path.join(BASE_DIR, "queries")
DB_PATH = os.path.join(BASE_DIR, "database")


# ==============================================================
# FUNCIONES AUXILIARES
# ==============================================================

def average_precision_at_k(relevant: np.ndarray, k: int) -> float:
    """
    Calcula la Average Precision (AP) para una consulta individual.
    'relevant' es un vector booleano que indica si cada resultado es relevante.
    """
    precisions = []
    num_relevant = 0
    for i in range(min(k, len(relevant))):
        if relevant[i]:
            num_relevant += 1
            precisions.append(num_relevant / (i + 1))
    if not precisions:
        return 0.0
    return np.mean(precisions)


def load_extractor_data(extractor_name: str):
    """Carga índice FAISS y mapping.csv del extractor especificado."""
    num = extractor_name.split()[-1]
    extractor_dir = os.path.join(DB_PATH, f"extractor_{num}")

    index_path = os.path.join(extractor_dir, "index.faiss")
    mapping_path = os.path.join(extractor_dir, "mapping.csv")

    if not os.path.isfile(index_path):
        raise FileNotFoundError(f"No se encuentra el índice FAISS: {index_path}")
    if not os.path.isfile(mapping_path):
        raise FileNotFoundError(f"No se encuentra el mapping: {mapping_path}")

    index = faiss.read_index(index_path)
    df = pd.read_csv(mapping_path)

    return index, df


# ==============================================================
# EVALUACIÓN DE MÉTRICAS
# ==============================================================

def evaluate(extractor_name: str, ks: List[int] = [1, 3, 5, 10]) -> Dict[str, Dict[int, float]]:
    """
    Evalúa un extractor calculando precisión@K, recall@K, F1@K y mAP.
    """
    index, df_db = load_extractor_data(extractor_name)
    labels_db = df_db["label"].values
    extractor = get_feature_extractor(extractor_name)

    results_precision = {k: [] for k in ks}
    results_recall = {k: [] for k in ks}
    ap_scores = []  # para mAP

    for class_name in sorted(os.listdir(QUERIES_PATH)):
        class_dir = os.path.join(QUERIES_PATH, class_name)
        if not os.path.isdir(class_dir):
            continue

        for fname in sorted(os.listdir(class_dir)):
            ext = os.path.splitext(fname)[1].lower()
            if ext not in {".jpg", ".jpeg", ".png", ".bmp"}:
                continue

            img_path = os.path.join(class_dir, fname)
            img = Image.open(img_path).convert("RGB")

            # Extraer características de la consulta
            feat = extractor(img)
            feat = feat.astype("float32")
            faiss.normalize_L2(feat)

            # Búsqueda en FAISS
            _, indices = index.search(feat, k=max(ks))
            retrieved_indices = indices[0]
            retrieved_labels = labels_db[retrieved_indices]

            # Calcular total de relevantes en BD
            total_relevant = np.sum(labels_db == class_name)

            # --- Métricas @K ---
            for k in ks:
                topk_labels = retrieved_labels[:k]
                num_relevant = np.sum(topk_labels == class_name)

                precision_k = num_relevant / float(k)
                recall_k = num_relevant / float(total_relevant) if total_relevant > 0 else 0

                results_precision[k].append(precision_k)
                results_recall[k].append(recall_k)

            # --- Calcular AP@maxK para mAP ---
            relevant_flags = (retrieved_labels == class_name)
            ap = average_precision_at_k(relevant_flags, k=max(ks))
            ap_scores.append(ap)

    # --- Promedios globales ---
    avg_precisions = {k: float(np.mean(v)) for k, v in results_precision.items()}
    avg_recalls = {k: float(np.mean(v)) for k, v in results_recall.items()}

    # --- F1-score ---
    results_f1 = {}
    for k in ks:
        p = avg_precisions[k]
        r = avg_recalls[k]
        results_f1[k] = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0

    # --- Mean Average Precision (mAP) ---
    avg_map = float(np.mean(ap_scores))

    return {
        "precision": avg_precisions,
        "recall": avg_recalls,
        "f1": results_f1,
        "mAP": avg_map
    }


# ==============================================================
# PROGRAMA PRINCIPAL
# ==============================================================

def main():
    extractors = [
        "Extractor 1",
        "Extractor 2",
        "Extractor 3",
        "Extractor 4",
        "Extractor 5",
    ]

    summary = []

    for extractor_name in extractors:
        print(f"\n{'='*60}")
        print(f"Evaluando {extractor_name}...")
        print(f"{'='*60}")

        results = evaluate(extractor_name)

        print("\nPrecisión:")
        for k, value in results["precision"].items():
            print(f"  Precisión@{k}: {value:.4f}")

        print("\nRecall:")
        for k, value in results["recall"].items():
            print(f"  Recall@{k}: {value:.4f}")

        print("\nF1-score:")
        for k, value in results["f1"].items():
            print(f"  F1@{k}: {value:.4f}")

        print(f"\nMean Average Precision (mAP): {results['mAP']:.4f}")

        summary.append({
            "Extractor": extractor_name,
            "mAP": results["mAP"],
            "Prec@1": results["precision"][1],
            "F1@5": results["f1"][5],
        })

    # Resumen comparativo
    df_summary = pd.DataFrame(summary)
    print("\nResumen general de métricas:")
    print(df_summary.to_string(index=False))

    # Guardar resumen CSV
    csv_path = os.path.join(DB_PATH, "summary_results.csv")
    df_summary.to_csv(csv_path, index=False)
    print(f"\nResultados guardados en: {csv_path}")


if __name__ == "__main__":
    main()