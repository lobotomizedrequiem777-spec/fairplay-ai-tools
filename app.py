import io, os, zipfile
from pathlib import Path
from collections import Counter
import streamlit as st
import pandas as pd
import plotly.express as px
from PIL import Image, ImageOps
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
def load_ram():
    import torch
    import transformers.modeling_utils as modeling_utils

    # Compatibilidad con Transformers 4.57.6
    from transformers.pytorch_utils import (
        apply_chunking_to_forward,
        find_pruneable_heads_and_indices,
        prune_linear_layer
    )

    modeling_utils.apply_chunking_to_forward = apply_chunking_to_forward
    modeling_utils.find_pruneable_heads_and_indices = find_pruneable_heads_and_indices
    modeling_utils.prune_linear_layer = prune_linear_layer

    from huggingface_hub import hf_hub_download
    from ram.models import ram_plus
    from ram import get_transform, inference_ram

    device = "cuda" if torch.cuda.is_available() else "cpu"

    weights = hf_hub_download(
        repo_id="xinyu1205/recognize-anything-plus-model",
        filename="ram_plus_swin_large_14m.pth"
    )

    model = ram_plus(
        pretrained=weights,
        image_size=384,
        vit="swin_l"
    ).eval().to(device)

    transform = get_transform(image_size=384)

    return model, transform, inference_ram, device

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
    import torch
    model,transform,infer,device=load_ram()
    out={}
    for i,f in enumerate(files):
        if f.size>20*1024**2: raise ValueError('Máximo 20 MB por imagen')
        with Image.open(io.BytesIO(f.getvalue())) as im:
            if im.width*im.height>40_000_000: raise ValueError('Imagen demasiado grande')
            x=transform(ImageOps.exif_transpose(im).convert('RGB')).unsqueeze(0).to(device)
        with torch.inference_mode(): raw=infer(x,model)[0]
        out[f'{i+1}: {f.name}']={t.strip().lower() for t in raw.split('|') if t.strip()}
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
        a,b=st.session_state.result; x,y=[Counter(t for ts in d.values() for t in ts) for d in (a,b)]
        for col,title,ts in zip(st.columns(3),['Solo juego 1','Solo juego 2','Compartidas'],[x.keys()-y.keys(),y.keys()-x.keys(),x.keys()&y.keys()]):
            with col:
                st.subheader(title); st.write(', '.join(sorted(ts)) or 'Ninguna')
        for title,d in [('Juego 1',a),('Juego 2',b)]:
            with st.expander('Etiquetas por imagen · '+title): st.write({k:sorted(v) for k,v in d.items()})
        df=pd.DataFrame([{'Etiqueta':t,'Juego 1':x[t],'Juego 2':y[t],'Frecuencia J1':x[t]/len(a),'Frecuencia J2':y[t]/len(b)} for t in sorted(x.keys()|y.keys())])
        mat=pd.DataFrame([[len(u&v)/len(u|v) if u|v else float('nan') for v in b.values()] for u in a.values()],index=list(a),columns=list(b))
        st.dataframe(df); st.plotly_chart(px.imshow(mat,zmin=0,zmax=1,color_continuous_scale='Blues',text_auto='.2f',title='Jaccard de etiquetas'))
        st.download_button('Frecuencias CSV',df.to_csv(index=False),'frecuencias.csv'); st.download_button('Comparaciones CSV',mat.to_csv(),'comparaciones.csv')
    else:
        df,a,b=st.session_state.result
        for col,label,value in zip(st.columns(3),['Funciones juego 1','Funciones juego 2','Comparaciones'],[len(a),len(b),len(df)]): col.metric(label,value)
        st.dataframe(df.round(4)); st.download_button('Ranking CSV',df.to_csv(index=False),'ranking.csv')
        metric=st.selectbox('Métrica',['Combinada','CodeBERT','Textual','Estructural']); mat=df.pivot(index='Función juego 1',columns='Función juego 2',values=metric)
        st.plotly_chart(px.imshow(mat,zmin=-1 if metric in ['CodeBERT','Combinada'] else 0,zmax=1,color_continuous_scale='Blues',aspect='auto'))
        st.dataframe(df[['CodeBERT','Textual','Estructural','Combinada']].describe().T.round(4))
        i=st.number_input('Posición en el ranking (desde 0)',0,len(df)-1,0); row=df.iloc[i]
        c,d=st.columns(2); c.code(a[row.iloc[0]],language='gdscript'); d.code(b[row.iloc[1]],language='gdscript')
