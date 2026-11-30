# FairPlay AI · Herramientas complementarias

Aplicación Streamlit independiente del sistema principal. La similitud no es plagio.

## Ejecución local (Python 3.10/3.11 recomendado)

```bash
pip install -r requirements.txt
git clone https://github.com/xinyu1205/recognize-anything.git
pip install -e recognize-anything
streamlit run app.py
```

RAM++ descarga sus pesos de Hugging Face. CodeBERT necesita el modelo contrastivo exportado por el notebook (no incluido): descomprime su ZIP en `models/codebert_gdscript_contrastivo` o configura `CODEBERT_MODEL` con el identificador del repositorio Hugging Face. No se sustituye por el modelo base.

El entorno compartido usa Transformers 4.37.2 para RAM++; se debe comprobar que el modelo contrastivo exportado con 4.57.6 carga correctamente. Para alojamiento remoto se necesita instalar también el repositorio RAM y disponer de memoria suficiente; Streamlit Community Cloud puede no soportar RAM++. No se ha probado la inferencia real en este paquete. Los límites de código y pares se añadieron para la demo. Los resultados son heurísticos y no constituyen veredictos.
