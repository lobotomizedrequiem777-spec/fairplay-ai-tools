from html import escape
import io
import zipfile
import requests

from pathlib import Path
from collections import Counter

import streamlit as st
import pandas as pd
import plotly.express as px

from code_utils import *

st.set_page_config(page_title='FairPlay AI · Herramientas',layout='wide')
st.image(str(Path(__file__).parent/'assets/logo.svg'),width=320)
st.title('Herramientas complementarias')
st.markdown(
    """
    <div style="
        background: #211C19;
        border: 1px solid #784421;
        border-left: 4px solid #F97316;
        border-radius: 8px;
        padding: 14px;
        color: #FED7AA;
        margin-bottom: 16px;
    ">
        La similitud no es plagio. FairPlay AI aporta
        evidencia técnica para revisión humana.
    </div>
    """,
    unsafe_allow_html=True
)
mode = st.radio(
    "Herramienta",
    [
        "RAM++ · Análisis visual",
        "CodeBERT V4 · Código GDScript"
    ],
    horizontal=True
)
if st.session_state.get('mode')!=mode:
    st.cache_resource.clear()
    st.session_state.pop('result',None)
    st.session_state.mode=mode


@st.cache_resource(max_entries=1)
def load_code(path):
    import torch
    from transformers import AutoModel, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer = AutoTokenizer.from_pretrained(
        path,
        subfolder="Modelo Fairplay"
    )

    model = AutoModel.from_pretrained(
        path,
        subfolder="Modelo Fairplay"
    )

    model = model.eval().to(device)

    return model, tokenizer, device

def tags(files):

    # Recuperar las credenciales desde Streamlit Secrets.
    api_url = st.secrets["RAM_API_URL"].rstrip("/")
    api_token = st.secrets["RAM_API_TOKEN"]

    out = {}

    for i, f in enumerate(files):

        # Validar el tamaño del archivo.
        if f.size > 20 * 1024**2:
            raise ValueError("Máximo 20 MB por imagen")

        try:

            # Enviar la imagen al backend de RAM++.
            response = requests.post(
                f"{api_url}/analyze",
                files={
                    "file": (
                        f.name,
                        f.getvalue(),
                        f.type
                    )
                },
                headers={
                    "X-API-Key": api_token,
                    "ngrok-skip-browser-warning": "true"
                },
                timeout=120
            )

        except requests.exceptions.Timeout:

            raise RuntimeError(
                "RAM++ tardó demasiado en responder."
            )

        except requests.exceptions.RequestException:

            raise RuntimeError(
                "No se pudo conectar con el servidor RAM++."
            )

        if response.status_code != 200:

            raise RuntimeError(
                f"Error del servidor RAM++: "
                f"HTTP {response.status_code}"
            )

        # Recuperar las etiquetas generadas por RAM++.
        resultado = response.json()

        # Mantener el formato original de la aplicación.
        out[f"{i+1}: {f.name}"] = {
            t.strip().lower()
            for t in resultado["tags"]
            if t.strip()
        }

    return out

def read_code(files):
    out={}; total=0
    for i,f in enumerate(files):
        if f.name.lower().endswith('.gd'):
            entries=[(f.name,f.getvalue())]
        else:
            with zipfile.ZipFile(io.BytesIO(f.getvalue())) as z:
                members=[m for m in z.infolist() if m.filename.lower().endswith('.gd') and not m.is_dir()]
                if sum(m.file_size for m in members)>10_000_000: raise ValueError('ZIP demasiado grande')
                entries=[(m.filename,z.read(m)) for m in members]
        for name,data in entries:
            total+=len(data)
            if total>10_000_000: raise ValueError('Máximo 10 MB de código por juego')
            out[name if name not in out else f'{i}/{name}']=data.decode('utf-8-sig')
    return out

def compare(a,b,minimum,path):
    import torch
    import torch.nn.functional as F
    a,b=[filtrar_funciones(extraer_funciones_proyecto(read_code(x)),minimum) for x in (a,b)]
    if not a or not b: raise ValueError('No hay suficientes funciones')
    if len(a)*len(b)>10000: raise ValueError('Máximo 10.000 pares por análisis')
    model,tok,device=load_code(path)
    def emb(fs):
        rows=[]
        with torch.inference_mode():
            for code in fs.values():
                x=tok(code,return_tensors='pt',truncation=True,max_length=512).to(device)
                h=model(**x).last_hidden_state; mask=x['attention_mask'].unsqueeze(-1)
                rows.append(((h*mask).sum(1)/mask.sum(1)).cpu().flatten())
        return F.normalize(torch.stack(rows),dim=1)
    mat=emb(a)@emb(b).T; rows=[]
    for i,(n,x) in enumerate(a.items()):
        for j,(m,y) in enumerate(b.items()):
            c=float(mat[i,j]); t=similitud_textual(x,y); e=similitud_estructural(x,y)
            rows.append([n,m,c,t,e,.5*c+.25*t+.25*e])
    return pd.DataFrame(rows,columns=['Función juego 1','Función juego 2','CodeBERT','Textual','Estructural','Combinada']).sort_values('Combinada',ascending=False).reset_index(drop=True),a,b

visual=mode.startswith('RAM')
cols=st.columns(2)
files=[col.file_uploader(f'Videojuego {i+1}',type=['png','jpg','jpeg','webp'] if visual else ['gd','zip'],accept_multiple_files=True,key=f'{mode}{i}') for i,col in enumerate(cols)]
if not visual:
    minimum=st.slider('Mínimo de líneas por función',1,20,4)
    path = "Lobotomizedrequiem/codebert-gdscript-contrastivo"
if st.button('Comparar videojuegos',type='primary'):
    st.session_state.pop('result',None)
    try:
        if not all(files): raise ValueError('Sube archivos de ambos juegos')
        with st.spinner('Procesando modelos y archivos…'):
            if visual:
                if any(len(x)>10 for x in files): raise ValueError('Máximo 10 imágenes por juego')
                st.session_state.result=tuple(tags(x) for x in files)
            else: st.session_state.result=compare(*files,minimum,path)
    except Exception as e: st.error(str(e))
if 'result' in st.session_state:

    if visual:

        # Recuperar los resultados de ambos videojuegos.
        a, b = st.session_state.result

        # Contabilizar la presencia de cada etiqueta.
        x, y = [
            Counter(t for ts in d.values() for t in ts)
            for d in (a, b)
        ]

        # Identificar etiquetas exclusivas y compartidas.
        solo_1 = x.keys() - y.keys()
        solo_2 = y.keys() - x.keys()
        compartidas = x.keys() & y.keys()

        st.divider()
        st.header("Resultados del análisis visual")

        # Contadores generales.
        c1, c2, c3 = st.columns(3)

        c1.metric("Etiquetas juego 1", len(x))
        c2.metric("Etiquetas juego 2", len(y))
        c3.metric("Etiquetas compartidas", len(compartidas))

        # Función para presentar etiquetas visualmente.
        def mostrar_etiquetas(etiquetas, color):

            if not etiquetas:
                st.caption("No se encontraron etiquetas.")
                return

            contenido = "".join(
                f"""
                <span style="
                    display: inline-block;
                    background: {color};
                    color: #E2E8F0;
                    padding: 6px 12px;
                    margin: 4px 3px;
                    border-radius: 6px;
                    font-size: 14px;
                ">
                    {escape(etiqueta)}
                </span>
                """
                for etiqueta in sorted(etiquetas)
            )

            st.markdown(
                contenido,
                unsafe_allow_html=True
            )

        # Paneles principales de comparación.
        c1, c2, c3 = st.columns(3)

        with c1:
            with st.container(border=True):
                st.subheader("Solo juego 1")
                mostrar_etiquetas(solo_1, "#1E40AF")

        with c2:
            with st.container(border=True):
                st.subheader("Solo juego 2")
                mostrar_etiquetas(solo_2, "#1E40AF")

        with c3:
            with st.container(border=True):
                st.subheader("Compartidas")
                mostrar_etiquetas(compartidas, "#784421")

        st.divider()
        st.subheader("Elementos detectados por imagen")

        # Presentación individual de cada imagen.
        for numero, resultados in enumerate((a, b)):

            with st.expander(
                f"Videojuego {numero + 1}",
                expanded=True
            ):

                imagenes = {
                    f"{i+1}: {f.name}": f
                    for i, f in enumerate(files[numero])
                }

                for nombre, etiquetas in resultados.items():

                    with st.container(border=True):

                        col_img, col_tags = st.columns([1, 4])

                        with col_img:

                            if nombre in imagenes:
                                st.image(
                                    imagenes[nombre].getvalue(),
                                    use_container_width=True
                                )

                        with col_tags:

                            st.markdown(
                                f"**{escape(nombre)}**"
                            )

                            st.caption(
                                f"{len(etiquetas)} etiquetas detectadas"
                            )

                            mostrar_etiquetas(
                                etiquetas - compartidas,
                                "#1E40AF"
                            )

                            mostrar_etiquetas(
                                etiquetas & compartidas,
                                "#784421"
                            )

        # Estadística descriptiva de las etiquetas.
        df = pd.DataFrame(
            [
                {
                    "Etiqueta": t,
                    "Juego 1": x[t],
                    "Juego 2": y[t],
                    "Frecuencia J1": x[t] / len(a),
                    "Frecuencia J2": y[t] / len(b)
                }
                for t in sorted(x.keys() | y.keys())
            ],
            columns=[
                "Etiqueta",
                "Juego 1",
                "Juego 2",
                "Frecuencia J1",
                "Frecuencia J2"
            ]
        )

        # Análisis estadístico opcional.
        with st.expander(
            "Análisis de frecuencia de elementos visuales",
            expanded=False
        ):

            st.caption(
                "Proporción de imágenes en las que "
                "RAM++ detectó cada etiqueta."
            )

            st.dataframe(
                df,
                hide_index=True,
                use_container_width=True,
                column_config={
                    "Frecuencia J1": st.column_config.ProgressColumn(
                        "Frecuencia juego 1",
                        min_value=0,
                        max_value=1,
                        format="percent"
                    ),
                    "Frecuencia J2": st.column_config.ProgressColumn(
                        "Frecuencia juego 2",
                        min_value=0,
                        max_value=1,
                        format="percent"
                    )
                }
            )

            st.download_button(
                "Descargar frecuencias CSV",
                df.to_csv(index=False),
                "frecuencias.csv",
                mime="text/csv"
            )
    else:
        df,a,b=st.session_state.result
        for col,label,value in zip(st.columns(3),['Funciones juego 1','Funciones juego 2','Comparaciones'],[len(a),len(b),len(df)]): col.metric(label,value)
        st.dataframe(df.round(4)); st.download_button('Ranking CSV',df.to_csv(index=False),'ranking.csv')
        metric=st.selectbox('Métrica',['Combinada','CodeBERT','Textual','Estructural']); mat=df.pivot(index='Función juego 1',columns='Función juego 2',values=metric)
        st.plotly_chart(px.imshow(mat,zmin=-1 if metric in ['CodeBERT','Combinada'] else 0,zmax=1,color_continuous_scale='Blues',aspect='auto'))
        st.dataframe(df[['CodeBERT','Textual','Estructural','Combinada']].describe().T.round(4))
        i=st.number_input('Posición en el ranking (desde 0)',0,len(df)-1,0); row=df.iloc[i]
        c,d=st.columns(2); c.code(a[row.iloc[0]],language='gdscript'); d.code(b[row.iloc[1]],language='gdscript')
