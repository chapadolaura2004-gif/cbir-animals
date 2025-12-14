INSTRUCCIONES DE EJECUCIÓN - CBIR SYSTEM

1. INSTALACIÓN DE DEPENDENCIAS
   pip install -r requirements.txt

2. CONSTRUIR ÍNDICES FAISS
   python build_index.py
   (Tiempo: 1-2 minutos. Genera índices de los 5 extractores)

3. EVALUAR SISTEMA (Opcional)
   python eval_cbir.py
   (Calcula métricas: Precision@K, Recall@K, F1@K, mAP)

4. LANZAR APLICACIÓN WEB
   streamlit run app.py
   
   Si no funciona, usar:
   python -m streamlit run app.py
   
   (Se abre automáticamente en http://localhost:8501)

USO DE LA APP:
- Seleccionar extractor en el dropdown
- Subir imagen query (JPG/PNG)
- Ver top-10 resultados similares con rankings y labels

ESTRUCTURA REQUERIDA:
- images/ → 1000 imágenes (100 por clase)
- queries/ → 100 queries (10 por clase)
- Scripts: build_index.py, eval_cbir.py, app.py, feature_extractor.py
- requirements.txt
