import os
import pandas as pd
import altair as alt
import streamlit as st
from google import genai

st.set_page_config(
    page_title="Análisis de Malla Curricular y Plan de Estudio",
    page_icon="🎓",
    layout="wide",
)

st.title("🎓 Análisis de Malla Curricular y Plan de Estudio")
st.markdown(
    """
    **Problema:** Muchos estudiantes avanzan en su carrera sin visualizar en qué áreas tienen mejor rendimiento ni cómo priorizar los ramos que les faltan.  
    **Usuario objetivo:** Estudiantes de educación superior que desean monitorear su avance real y recibir un plan de estudio personalizado con IA.
    """
)

# --- Barra lateral: Carga de datos y controles ---
st.sidebar.header("⚙️ Configuración y Filtros")

archivo_subido = st.sidebar.file_uploader(
    "Sube tu CSV de malla (opcional)", type=["csv"]
)

if archivo_subido is not None:
    df = pd.read_csv(archivo_subido)
else:
    ruta_default = os.path.join(os.path.dirname(__file__), "malla_analista_programador.csv")
    df = pd.read_csv(ruta_default)

# 4 Controles interactivos
semestres_disp = df["semestre"].unique().tolist()
semestres_sel = st.sidebar.multiselect(
    "1. Filtrar por semestre",
    options=semestres_disp,
    default=semestres_disp,
)

areas_disp = sorted(df["area"].unique().tolist())
areas_sel = st.sidebar.multiselect(
    "2. Filtrar por área",
    options=areas_disp,
    default=areas_disp,
)

estado_sel = st.sidebar.selectbox(
    "3. Estado de la asignatura",
    options=["Todas", "Aprobada", "Por cursar"],
)

nota_min = st.sidebar.slider(
    "4. Nota mínima (para aprobadas)",
    min_value=4.0,
    max_value=7.0,
    value=4.0,
    step=0.1,
)

# Filtrado con Pandas
df_filtrado = df[
    (df["semestre"].isin(semestres_sel))
    & (df["area"].isin(areas_sel))
].copy()

if estado_sel != "Todas":
    df_filtrado = df_filtrado[df_filtrado["estado"] == estado_sel]

df_aprobadas = df_filtrado[
    (df_filtrado["estado"] == "Aprobada") & (df_filtrado["nota"] >= nota_min)
].copy()

if df_filtrado.empty:
    st.warning("No hay asignaturas para los filtros seleccionados.")
    st.stop()

# --- KPIs principales (Indicador clave de rendimiento)---
total_asig = len(df_filtrado)
aprobadas_count = (df_filtrado["estado"] == "Aprobada").sum()
por_cursar_count = (df_filtrado["estado"] == "Por cursar").sum()
promedio_general = df_aprobadas["nota"].mean() if not df_aprobadas.empty else 0.0

col1, col2, col3, col4 = st.columns(4)
col1.metric("Asignaturas filtradas", total_asig)
col2.metric("Aprobadas", f"{aprobadas_count} / {total_asig}")
col3.metric("Por cursar", por_cursar_count)
col4.metric("Promedio general", f"{promedio_general:.2f}")

st.divider()

# --- 3 Preguntas de Negocio con Pandas + Gráficos ---
st.subheader("Análisis de Rendimiento (3 Preguntas Clave)")

if df_aprobadas.empty:
    st.info("No hay asignaturas aprobadas en el filtro actual para graficar notas.")
else:
    p1, p2 = st.columns(2)

    with p1:
        st.markdown("**1. ¿Cómo ha evolucionado tu promedio por semestre?**")
        resumen_sem = (
            df_aprobadas.groupby("semestre", as_index=False)
            .agg(nota_promedio=("nota", "mean"), ramos=("nota", "count"))
        )
        chart_sem = (
            alt.Chart(resumen_sem)
            .mark_line(point=True)
            .encode(
                x=alt.X("semestre:N", title="Semestre"),
                y=alt.Y("nota_promedio:Q", title="Promedio", scale=alt.Scale(domain=[4.0, 7.0])),
                tooltip=["semestre", alt.Tooltip("nota_promedio:Q", format=".2f"), "ramos"],
            )
            .properties(height=300)
        )
        st.altair_chart(chart_sem, width="stretch")

    with p2:
        st.markdown("**2. ¿En qué áreas tienes mejor rendimiento promedio?**")
        resumen_area = (
            df_aprobadas.groupby("area", as_index=False)
            .agg(nota_promedio=("nota", "mean"), ramos=("nota", "count"))
            .sort_values("nota_promedio", ascending=False)
        )
        chart_area = (
            alt.Chart(resumen_area)
            .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
            .encode(
                x=alt.X("area:N", sort="-y", title="Área"),
                y=alt.Y("nota_promedio:Q", title="Nota promedio", scale=alt.Scale(domain=[4.0, 7.0])),
                color="area:N",
                tooltip=["area", alt.Tooltip("nota_promedio:Q", format=".2f"), "ramos"],
            )
            .properties(height=300)
        )
        st.altair_chart(chart_area, width="stretch")

    st.markdown("**3. ¿Cuál es la nota de cada asignatura aprobada?**")
    chart_ramos = (
        alt.Chart(df_aprobadas.sort_values("nota", ascending=False))
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
        .encode(
            x=alt.X("asignatura:N", sort="-y", title="Asignatura"),
            y=alt.Y("nota:Q", title="Nota", scale=alt.Scale(domain=[4.0, 7.0])),
            color="semestre:N",
            tooltip=["codigo", "asignatura", "semestre", "nota"],
        )
        .properties(height=320)
    )
    st.altair_chart(chart_ramos, width="stretch")

with st.expander("Ver detalle de la malla filtrada"):
    st.dataframe(df_filtrado, width="stretch")

st.divider()

# --- Integración con IA Generativa (Gemini API) ---
st.subheader(" Plan de Estudio para Ramos Pendientes (Gemini)")

api_key = os.environ.get("GEMINI_API_KEY", "")
try:
    if "GEMINI_API_KEY" in st.secrets:
        api_key = st.secrets["GEMINI_API_KEY"]
except Exception:
    pass

api_key_input = st.sidebar.text_input(
    "GEMINI_API_KEY (opcional si ya está en secrets/env)",
    type="password",
    value=api_key,
)

objetivo_usuario = st.text_input(
    "¿Cuál es tu meta académica?",
    value="Aprobar mis ramos pendientes manteniendo un buen promedio.",
)

if st.button("✨ Generar plan con Gemini"):
    if not api_key_input:
        st.error("Ingresa tu GEMINI_API_KEY en la barra lateral o configúrala en Secrets.")
    else:
        pendientes = df[df["estado"] == "Por cursar"][["codigo", "asignatura", "area"]].to_string(index=False)
        areas_txt = (
            df_aprobadas.groupby("area", as_index=False)["nota"].mean().to_string(index=False)
            if not df_aprobadas.empty
            else "Sin datos"
        )
        prompt = f"""
Actúa como un tutor académico experto para estudiantes de educación superior.
Contexto del estudiante:
- Meta: {objetivo_usuario}
- Promedio general actual: {promedio_general:.2f}
- Promedio por área:
{areas_txt}
- Asignaturas pendientes por cursar:
{pendientes}

Tarea:
Genera un plan estratégico para aprobar con éxito los ramos pendientes:
1. Diagnóstico breve de fortalezas y áreas a reforzar según sus notas reales.
2. 3 recomendaciones concretas para los ramos pendientes.
3. Distribución semanal sugerida de estudio.
Restricción: Sé conciso, práctico y evita consejos genéricos.
"""
        try:
            with st.spinner("Analizando tu malla con Gemini..."):
                client = genai.Client(api_key=api_key_input)
                response = client.models.generate_content(
                    model="gemini-3.5-flash-lite",
                    contents=prompt,
                )
                st.markdown(response.text)
        except Exception as e:
            st.error(f"Error al consultar Gemini API: {e}")
