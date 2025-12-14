import os
import pathlib
import numpy as np
import pandas as pd
import faiss
from PIL import Image
from feature_extractor import get_feature_extractor

FILES_PATH = str(pathlib.Path().resolve())
IMAGES_PATH = os.path.join(FILES_PATH, 'images')
DB_PATH = os.path.join(FILES_PATH, 'database')

os.makedirs(DB_PATH, exist_ok=True)


def scan_images():
    """
    Escanea la carpeta images/ y crea un DataFrame con:
    - image: ruta relativa (ej: butterfly/001.jpg)
    - label: clase (ej: butterfly)
    """
    data = []
    
    for class_name in sorted(os.listdir(IMAGES_PATH)):
        class_path = os.path.join(IMAGES_PATH, class_name)
        
        if not os.path.isdir(class_path):
            continue
        
        for img_name in sorted(os.listdir(class_path)):
            ext = os.path.splitext(img_name)[1].lower()
            if ext not in {'.jpg', '.jpeg', '.png', '.bmp'}:
                continue
            
            rel_path = os.path.join(class_name, img_name)
            data.append({
                'image': rel_path,
                'label': class_name
            })
    
    df = pd.DataFrame(data)
    return df


def compute_features(df: pd.DataFrame, extractor_name: str) -> np.ndarray:
    """
    Extrae características de todas las imágenes usando el extractor especificado.
    """
    extractor = get_feature_extractor(extractor_name)
    feats_list = []
    
    print(f"  Procesando imágenes...")
    
    for idx, row in df.iterrows():
        img_rel_path = row['image']
        img_path = os.path.join(IMAGES_PATH, img_rel_path)
        
        if not os.path.isfile(img_path):
            raise FileNotFoundError(f"No se encuentra la imagen: {img_path}")
        
        img = Image.open(img_path)
        feat = extractor(img)
        feats_list.append(feat)
        
        # Progreso cada 50 imágenes
        if (idx + 1) % 50 == 0:
            print(f"    Procesadas {idx + 1}")
    
    features = np.vstack(feats_list).astype('float32')
    return features


def build_faiss_index(features: np.ndarray, index_path: str):
    """
    Crea un índice FAISS IndexFlatL2 con las características normalizadas.
    """
    d = features.shape[1]
    index = faiss.IndexFlatL2(d)
    
    # Normalizar L2 antes de añadir al índice
    faiss.normalize_L2(features)
    index.add(features)
    
    # Guardar índice
    index_path = os.path.abspath(index_path)
    os.makedirs(os.path.dirname(index_path), exist_ok=True)
    
    faiss.write_index(index, index_path)
    print(f"  Índice guardado: {index_path}")


def main():
    print("=== Construcción de Índices CBIR ===\n")
    
    # Escanear imágenes una sola vez
    print("Escaneando carpeta images/...")
    df = scan_images()
    
    extractor_names = [
        "Extractor 1",
        "Extractor 2",
        "Extractor 3",
        "Extractor 4",
        "Extractor 5",
    ]
    
    for name in extractor_names:
        print(f"{'='*60}")
        print(f"Procesando {name}...")
        print(f"{'='*60}")
        
        num = name.split()[-1]
        
        # Crear carpeta independiente para este extractor
        extractor_dir = os.path.join(DB_PATH, f'extractor_{num}')
        os.makedirs(extractor_dir, exist_ok=True)
        
        # 1. Guardar mapping.csv propio
        mapping_path = os.path.join(extractor_dir, 'mapping.csv')
        df.to_csv(mapping_path, index=False)
        print(f"  Mapping guardado: {mapping_path}")
        
        # 2. Extraer características
        feats = compute_features(df, name)
        
        # 3. Guardar features.npy (backup)
        npy_path = os.path.join(extractor_dir, 'features.npy')
        np.save(npy_path, feats)
        print(f"  Features guardadas: {npy_path}")
        
        # 4. Construir y guardar índice FAISS
        idx_path = os.path.join(extractor_dir, 'index.faiss')
        build_faiss_index(feats, idx_path)
        
        print(f"\n {name} completado\n")
    
    print("="*60)
    print(" Todos los índices construidos exitosamente")
    print("="*60)
    print(f"\n Estructura generada:")
    print(f"database/")
    for i in range(1, 6):
        print(f"  extractor_{i}/")
        print(f"    ├── mapping.csv")
        print(f"    ├── features.npy")
        print(f"    └── index.faiss")


if __name__ == "__main__":
    main()
