import time
import pathlib
import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["STREAMLIT_SERVER_ENABLE_XSRF_PROTECTION"] = "false"
os.environ["STREAMLIT_SERVER_ENABLE_CORS"] = "false"

import faiss
import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st

from feature_extractor import get_feature_extractor

st.set_page_config(layout="wide")

FILES_PATH = str(pathlib.Path().resolve())

IMAGES_PATH = os.path.join(FILES_PATH, "images")
DB_PATH = os.path.join(FILES_PATH, "database")

# Mapeo: nombre bonito → nombre interno
EXTRACTOR_MAPPING = {
    "RGB Histogram": "Extractor 1",
    "HSV Histogram": "Extractor 2",
    "LBP Texture": "Extractor 3",
    "ResNet18 CNN": "Extractor 4",
    "MobileNet CNN": "Extractor 5",
}


@st.cache_data
def load_extractor_data(display_name: str):
    """Carga índice y mapping de un extractor"""
    # Convertir nombre bonito → nombre interno
    internal_name = EXTRACTOR_MAPPING[display_name]
    num = internal_name.split()[-1]
    
    extractor_dir = os.path.join(DB_PATH, f'extractor_{num}')
    
    index_path = os.path.join(extractor_dir, 'index.faiss')
    mapping_path = os.path.join(extractor_dir, 'mapping.csv')
    
    index = faiss.read_index(index_path)
    df = pd.read_csv(mapping_path)
    image_list = list(df.image.values)
    
    return index, image_list, df


def retrieve_image(img_query: Image.Image, display_name: str, n_imgs: int = 11):
    # Convertir nombre bonito → nombre interno para el extractor
    internal_name = EXTRACTOR_MAPPING[display_name]
    
    extractor = get_feature_extractor(internal_name)
    index, image_list, df_db = load_extractor_data(display_name)
    
    embeddings = extractor(img_query)
    vector = np.float32(embeddings)
    faiss.normalize_L2(vector)
    
    _, indices = index.search(vector, k=n_imgs)
    return indices[0], image_list, df_db


def main():
    st.title("🔍 CBIR IMAGE SEARCH")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.header("QUERY")
        st.subheader("Choose feature extractor")
        
        option = st.selectbox(
            "Select Extractor",
            (
                "RGB Histogram",
                "HSV Histogram",
                "LBP Texture",
                "ResNet18 CNN",
                "MobileNet CNN",
            ),
        )
        
        st.subheader("Upload image")
        img_file = st.file_uploader(label=".", type=["png", "jpg", "jpeg"])
        
        img = None
        if img_file:
            img = Image.open(img_file).convert("RGB")
            st.write("Preview")
            preview = img.copy()
            preview.thumbnail((150, 150))
            st.image(preview)
    
    with col2:
        st.header("RESULT")
        if img_file and img is not None:
            st.markdown("**Retrieving .......**")
            start = time.time()
            retriev, image_list, df_db = retrieve_image(img, option, n_imgs=11)
            end = time.time()
            
            st.markdown("**Finish in " + str(round(end - start, 4)) + " seconds**")
            st.write("Extractor:", option)
            
            col3, col4 = st.columns(2)
            
            with col3:
                image = Image.open(os.path.join(IMAGES_PATH, image_list[retriev[0]]))
                st.image(image, use_column_width=True)
                st.caption(f"Rank 1 — {df_db['label'].iloc[retriev[0]]}")
            
            with col4:
                image = Image.open(os.path.join(IMAGES_PATH, image_list[retriev[1]]))
                st.image(image, use_column_width=True)
                st.caption(f"Rank 2 — {df_db['label'].iloc[retriev[1]]}")
            
            col5, col6, col7 = st.columns(3)
            
            with col5:
                for u in range(2, 11, 3):
                    image = Image.open(os.path.join(IMAGES_PATH, image_list[retriev[u]]))
                    st.image(image, use_column_width=True)
                    st.caption(f"Rank {u+1} — {df_db['label'].iloc[retriev[u]]}")
            
            with col6:
                for u in range(3, 11, 3):
                    image = Image.open(os.path.join(IMAGES_PATH, image_list[retriev[u]]))
                    st.image(image, use_column_width=True)
                    st.caption(f"Rank {u+1} — {df_db['label'].iloc[retriev[u]]}")
            
            with col7:
                for u in range(4, 11, 3):
                    if u < len(retriev):
                        image = Image.open(
                            os.path.join(IMAGES_PATH, image_list[retriev[u]])
                        )
                        st.image(image, use_column_width=True)
                        st.caption(f"Rank {u+1} — {df_db['label'].iloc[retriev[u]]}")


if __name__ == "__main__":
    main()
