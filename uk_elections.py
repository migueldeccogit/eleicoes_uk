import requests
from bs4 import BeautifulSoup
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import numpy as np
import re

# ============================================================
# CONFIGURAÇÃO DA PÁGINA
# ============================================================
st.set_page_config(
    page_title="UK General Election Polling",
    page_icon="🇬🇧",
    layout="wide",
    initial_sidebar_state="expanded",
)

URL = "https://en.wikipedia.org/wiki/Opinion_polling_for_the_next_United_Kingdom_general_election"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/128.0.0.0 Safari/537.36"
    )
}

PARTY_COLORS = {
    "Labour": "#E4003B",
    "Conservative": "#0087DC",
    "Reform": "#12B6CF",
    "Lib Dem": "#FAA61A",
    "Green": "#02A95B",
    "SNP": "#FDF38E",
    "Plaid Cymru": "#008672",
    "Others": "#808080",
}

PARTIES = [
    "Labour",
    "Conservative",
    "Reform",
    "Lib Dem",
    "Green",
    "SNP",
    "Plaid Cymru",
    "Others",
]

PARTY_RENAME = {
    "Lab": "Labour",
    "Con": "Conservative",
    "Ref": "Reform",
    "LD": "Lib Dem",
    "Grn": "Green",
    "PC": "Plaid Cymru",
    "Others": "Others",
}


# ============================================================
# FUNÇÕES AUXILIARES
# ============================================================
def clean_text(x):
    if x is None or pd.isna(x):
        return np.nan
    s = str(x)
    s = re.sub(r"\[.*?\]", "", s)
    s = s.replace("\xa0", " ")
    s = re.sub(r"\s+", " ", s).strip()
    return s


def to_numeric_pct(x):
    if pd.isna(x):
        return np.nan
    s = clean_text(x)
    s = s.replace("%", "").replace("–", "").replace("—", "").strip()
    if s == "":
        return np.nan
    return pd.to_numeric(s, errors="coerce")


def get_section_table(soup, year):
    year = str(year)

    anchor = soup.find(id=year)

    if anchor is None:
        anchor = soup.find(
            lambda tag: tag.name in ["h2", "h3", "h4"]
            and clean_text(tag.get_text(" ", strip=True)) == year
        )

    if anchor is None:
        return None

    if anchor.name not in ["h2", "h3", "h4"]:
        anchor = anchor.find_parent(["h2", "h3", "h4"])

    if anchor is None:
        return None

    table = anchor.find_next("table", {"class": "wikitable"})
    return table


def extract_headers_from_table(table):
    rows = table.find_all("tr")
    first_header = rows[0]
    headers = []

    for th in first_header.find_all("th"):
        txt = clean_text(th.get_text(" ", strip=True))
        headers.append(txt)

    return headers


def extract_cell_text(cell, header_name=None):
    if header_name == "Others":
        hidden_title = cell.find("div", class_="hidden-title")
        if hidden_title:
            return clean_text(hidden_title.get_text(" ", strip=True))

    return clean_text(cell.get_text(" ", strip=True))


def parse_poll_table(table):
    headers = extract_headers_from_table(table)
    data_rows = []
    rows = table.find_all("tr")[2:]

    for row in rows:
        cells = row.find_all(["td", "th"], recursive=False)

        if not cells:
            continue

        # pula linhas especiais como by-election
        if len(cells) < 10:
            continue

        row_dict = {}

        first_td = cells[0]
        date_sort = first_td.get("data-sort-value")
        date_text = clean_text(first_td.get_text(" ", strip=True))

        row_dict["Date(s) conducted"] = date_text
        row_dict["Data"] = pd.to_datetime(date_sort, errors="coerce") if date_sort else pd.NaT

        remaining_headers = headers[1:]
        remaining_cells = cells[1:]
        n = min(len(remaining_headers), len(remaining_cells))

        for i in range(n):
            h = remaining_headers[i]
            c = remaining_cells[i]
            txt = extract_cell_text(c, h)
            row_dict[h] = txt

        data_rows.append(row_dict)

    return pd.DataFrame(data_rows)


def standardize_poll_df(df):
    if df.empty:
        return df

    df = df.rename(columns=PARTY_RENAME).copy()

    df = df.rename(
        columns={
            "Pollster": "Instituto",
            "Area": "Area",
            "Sample size": "Amostra",
        }
    )

    if "Amostra" in df.columns:
        df["Amostra"] = pd.to_numeric(
            df["Amostra"].astype(str).str.replace(",", "", regex=False),
            errors="coerce",
        )

    for p in PARTIES:
        if p in df.columns:
            df[p] = df[p].apply(to_numeric_pct)

    if "Lead" in df.columns:
        df["Lead"] = pd.to_numeric(df["Lead"], errors="coerce")

    keep_cols = ["Instituto", "Data", "Area", "Amostra"] + [
        p for p in PARTIES if p in df.columns
    ]
    if "Lead" in df.columns:
        keep_cols.append("Lead")

    df = df[keep_cols].copy()
    df = df.dropna(subset=["Instituto", "Data"])
    df = df.sort_values("Data", ascending=False)

    return df


def processar_dados(df, partidos):
    df = df.copy()

    for col in partidos:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df_media = (
        df.groupby("Data")[partidos]
        .mean()
        .reset_index()
        .sort_values("Data")
    )

    for col in partidos:
        if col in df_media.columns:
            df_media[col] = df_media[col].rolling(window=3, min_periods=1).mean()

    return df, df_media


def recalcular_media_movel(df, partidos, window=3):
    df = df.copy()

    if df.empty:
        return pd.DataFrame(columns=["Data"] + partidos)

    df_media = (
        df.groupby("Data")[partidos]
        .mean()
        .reset_index()
        .sort_values("Data")
    )

    for col in partidos:
        if col in df_media.columns:
            df_media[col] = df_media[col].rolling(window=window, min_periods=1).mean()

    return df_media


def calcular_gap(df):
    df = df.copy()

    for col in ["Reform", "Conservative", "Labour", "Green"]:
        if col not in df.columns:
            df[col] = np.nan

    df["Gap"] = (
        df["Reform"].fillna(0)
        + df["Conservative"].fillna(0)
        - df["Labour"].fillna(0)
        - df["Green"].fillna(0)
    )

    return df


def recalcular_gap_media(df, window=3):
    df_gap = calcular_gap(df)

    if df_gap.empty:
        return df_gap, pd.DataFrame(columns=["Data", "Gap"])

    df_gap_media = (
        df_gap.groupby("Data")["Gap"]
        .mean()
        .reset_index()
        .sort_values("Data")
    )

    df_gap_media["Gap"] = df_gap_media["Gap"].rolling(window=window, min_periods=1).mean()

    return df_gap, df_gap_media


# ============================================================
# CARGA DOS DADOS
# ============================================================
def carregar_dados_uk():
    resp = requests.get(URL, headers=HEADERS, timeout=30)
    resp.raise_for_status()

    soup = BeautifulSoup(resp.text, "html.parser")

    table_2026 = get_section_table(soup, 2026)
    table_2025 = get_section_table(soup, 2025)

    if table_2026 is None or table_2025 is None:
        raise ValueError("Não encontrei as tabelas de 2026 e/ou 2025 no HTML.")

    df_2026_raw = parse_poll_table(table_2026)
    df_2025_raw = parse_poll_table(table_2025)

    df_2026 = standardize_poll_df(df_2026_raw)
    df_2025 = standardize_poll_df(df_2025_raw)

    dfs = [d for d in [df_2026, df_2025] if not d.empty]
    if not dfs:
        raise ValueError("As tabelas foram encontradas, mas ficaram vazias após o parsing.")

    df_all = pd.concat(dfs, ignore_index=True).sort_values("Data", ascending=False)
    df_all, df_media = processar_dados(df_all, PARTIES)

    return df_all, df_media


@st.cache_data(ttl=1800)
def carregar_dados():
    return carregar_dados_uk()


# ============================================================
# FILTROS
# ============================================================
def filtrar_dados_por_data(df, data_inicio, data_fim):
    return df[
        (df["Data"] >= pd.to_datetime(data_inicio))
        & (df["Data"] <= pd.to_datetime(data_fim))
    ].copy()


def filtrar_dados_por_instituto(df, instituto):
    if instituto != "Todos":
        return df[df["Instituto"] == instituto].copy()
    return df


def filtrar_dados_por_area(df, area):
    if area != "Todos":
        return df[df["Area"] == area].copy()
    return df


# ============================================================
# COMPONENTES VISUAIS
# ============================================================
def criar_metricas(df_media, partidos, titulo):
    st.subheader(titulo)

    if df_media.empty or df_media["Data"].isna().all():
        st.info("Sem dados no período selecionado.")
        return

    ultima = df_media.loc[df_media["Data"] == df_media["Data"].max()]
    cols = st.columns(len(partidos))

    for i, p in enumerate(partidos):
        with cols[i]:
            if p in ultima.columns:
                valor = ultima[p].iloc[0]
                if not pd.isna(valor):
                    st.metric(label=p, value=f"{valor:.1f}%")


def criar_grafico_media_movel(df_filtrado, df_media_filtrado, partidos):
    fig = go.Figure()

    for p in partidos:
        if p in df_filtrado.columns:
            pts = df_filtrado[df_filtrado[p].notna()]
            fig.add_trace(
                go.Scatter(
                    x=pts["Data"],
                    y=pts[p],
                    mode="markers",
                    name=f"{p} (dados)",
                    marker=dict(
                        color=PARTY_COLORS.get(p, "#000000"),
                        opacity=0.28,
                        size=5,
                    ),
                    showlegend=False,
                )
            )

    for p in partidos:
        if p in df_media_filtrado.columns:
            ln = df_media_filtrado[df_media_filtrado[p].notna()]
            fig.add_trace(
                go.Scatter(
                    x=ln["Data"],
                    y=ln[p],
                    mode="lines",
                    name=p,
                    line=dict(
                        color=PARTY_COLORS.get(p, "#000000"),
                        width=3,
                    ),
                    line_shape="spline",
                )
            )

    fig.update_layout(
        xaxis_title="Data",
        yaxis_title="Intenção de voto (%)",
        template="plotly_white",
        hovermode="x unified",
    )

    return fig


def criar_grafico_gap(df_gap_filtrado, df_gap_media_filtrado):
    fig = go.Figure()

    pts = df_gap_filtrado[df_gap_filtrado["Gap"].notna()].copy()
    fig.add_trace(
        go.Scatter(
            x=pts["Data"],
            y=pts["Gap"],
            mode="markers",
            name="Gap por pesquisa",
            marker=dict(
                color="#1F3A5F",
                opacity=0.28,
                size=6,
            ),
            showlegend=False,
        )
    )

    ln = df_gap_media_filtrado[df_gap_media_filtrado["Gap"].notna()].copy()
    fig.add_trace(
        go.Scatter(
            x=ln["Data"],
            y=ln["Gap"],
            mode="lines",
            name="Gap média móvel",
            line=dict(
                color="#1F3A5F",
                width=3,
            ),
            line_shape="spline",
        )
    )

    fig.add_hline(
        y=0,
        line_dash="dash",
        line_color="gray",
    )

    fig.update_layout(
        xaxis_title="Data",
        yaxis_title="Gap: (Reform + Conservative) - (Labour + Green)",
        template="plotly_white",
        hovermode="x unified",
    )

    return fig


def criar_grafico_ranking_institutos(df):
    counts = df["Instituto"].value_counts()

    fig = go.Figure(
        go.Bar(
            x=counts.values,
            y=counts.index,
            orientation="h",
            marker=dict(color="#0087DC"),
        )
    )

    fig.update_layout(
        title="Número de pesquisas por instituto",
        xaxis_title="Quantidade",
        yaxis_title="Instituto",
        template="plotly_white",
    )

    return fig


def criar_tabela_dados(df_filtrado, partidos):
    colunas = ["Instituto", "Data", "Area", "Amostra"] + [
        p for p in partidos if p in df_filtrado.columns
    ]
    if "Lead" in df_filtrado.columns:
        colunas.append("Lead")

    df_display = df_filtrado[colunas].copy()
    df_display = df_display.sort_values("Data", ascending=False)
    df_display["Data"] = df_display["Data"].dt.strftime("%d/%m/%Y")

    return df_display


# ============================================================
# APP
# ============================================================
df_original, _ = carregar_dados()

if df_original.empty:
    st.error("Não foi possível carregar os dados.")
    st.stop()

st.markdown(
    "<h1 style='text-align: center;'>🇬🇧 UK GENERAL ELECTION POLLING MONITOR</h1>",
    unsafe_allow_html=True,
)
st.markdown(
    "<div style='text-align: center;'>Acompanhamento das pesquisas nacionais (Wikipedia | 2026 e 2025)</div>",
    unsafe_allow_html=True,
)

# Sidebar
st.sidebar.header("🔎 Filtros")

min_date = df_original["Data"].min().date()
max_date = df_original["Data"].max().date()

selected_date_range = st.sidebar.slider(
    "📅 Período de análise",
    min_value=min_date,
    max_value=max_date,
    value=(min_date, max_date),
)

institutos = ["Todos"] + sorted(df_original["Instituto"].dropna().unique().tolist())
selected_instituto = st.sidebar.selectbox("🏢 Instituto", institutos)

areas = ["Todos"] + sorted(df_original["Area"].dropna().unique().tolist())
selected_area = st.sidebar.selectbox("🗺️ Área", areas)

selected_parties = st.sidebar.multiselect(
    "🏛️ Partidos",
    options=PARTIES,
    default=["Labour", "Conservative", "Reform", "Lib Dem"],
)

# Filtragem principal
df_filtered = filtrar_dados_por_data(
    df_original, selected_date_range[0], selected_date_range[1]
)
df_filtered = filtrar_dados_por_instituto(df_filtered, selected_instituto)
df_filtered = filtrar_dados_por_area(df_filtered, selected_area)

# Recalcula a média móvel COM BASE NO FILTRO
df_media_filtered = recalcular_media_movel(df_filtered, PARTIES, window=3)

# Recalcula o gap COM BASE NO FILTRO
df_gap_filtered, df_gap_media_filtered = recalcular_gap_media(df_filtered, window=3)

# Métricas
criar_metricas(
    df_media_filtered,
    selected_parties,
    "📊 Última leitura – média móvel de 3 observações",
)

# Gráfico principal
st.subheader(f"📊 Média móvel – {selected_instituto} | {selected_area}")
fig_media = criar_grafico_media_movel(
    df_filtered,
    df_media_filtered,
    selected_parties,
)
st.plotly_chart(fig_media, use_container_width=True)

# Gráfico de gap
st.subheader(f"📈 Gap – {selected_instituto} | {selected_area}")
fig_gap = criar_grafico_gap(df_gap_filtered, df_gap_media_filtered)
st.plotly_chart(fig_gap, use_container_width=True)

# Ranking institutos
st.subheader("🏆 Atividade dos institutos")
fig3 = criar_grafico_ranking_institutos(df_original)
st.plotly_chart(fig3, use_container_width=True)

# Tabela
st.subheader("📋 Dados das pesquisas")
df_display = criar_tabela_dados(df_filtered, selected_parties)
st.dataframe(df_display, use_container_width=True)

# Footer
st.markdown("---")
st.markdown(
    """
<div style="text-align:center; color:#666;">
    Dashboard para monitoramento das pesquisas do Reino Unido<br>
    Fonte: Wikipedia | Tabelas nacionais de 2026 e 2025
</div>
""",
    unsafe_allow_html=True,
)