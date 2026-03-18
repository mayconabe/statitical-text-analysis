import streamlit as st
import re
import pdfplumber
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import plotly.express as px
import plotly.graph_objects as go
from collections import Counter
from wordcloud import WordCloud
import io
import base64

# ── Configuração da Página ─────────────────────────────────────────────────────
st.set_page_config(
    page_title="Análise Estatística de Textos",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS Personalizado ──────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');

    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    .main-header {
        background: linear-gradient(135deg, #1e3a5f 0%, #2563eb 50%, #0ea5e9 100%);
        padding: 2.5rem 2rem;
        border-radius: 16px;
        margin-bottom: 2rem;
        text-align: center;
        box-shadow: 0 8px 32px rgba(37,99,235,0.25);
    }
    .main-header h1 { color: #fff; font-size: 2.2rem; font-weight: 700; margin: 0; letter-spacing: -0.5px; }
    .main-header p  { color: rgba(255,255,255,0.85); font-size: 1rem; margin: 0.5rem 0 0; }

    .metric-card {
        background: linear-gradient(135deg, #f8fafc 0%, #e2e8f0 100%);
        border: 1px solid #cbd5e1;
        border-radius: 12px;
        padding: 1.2rem;
        text-align: center;
        box-shadow: 0 2px 8px rgba(0,0,0,0.06);
        transition: transform .2s;
    }
    .metric-card:hover { transform: translateY(-2px); }
    .metric-card .val  { font-size: 2rem; font-weight: 700; color: #1e40af; }
    .metric-card .lbl  { font-size: 0.8rem; color: #64748b; font-weight: 500; text-transform: uppercase; letter-spacing: .05em; }

    .section-header {
        font-size: 1.15rem;
        font-weight: 700;
        color: #1e3a5f;
        border-left: 4px solid #2563eb;
        padding-left: .75rem;
        margin: 1.5rem 0 1rem;
    }

    .insight-box {
        background: linear-gradient(135deg, #eff6ff, #dbeafe);
        border: 1px solid #bfdbfe;
        border-radius: 10px;
        padding: 1rem 1.2rem;
        margin: .5rem 0;
        font-size: .9rem;
        color: #1e40af;
    }

    .stTabs [data-baseweb="tab-list"] { gap: 8px; }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px 8px 0 0;
        font-weight: 600;
        font-size: .9rem;
    }
</style>
""", unsafe_allow_html=True)

# ── Stopwords PT-BR (sem necessidade de download) ─────────────────────────────
STOPWORDS_PT = set("""
a à ao aos as até
com como contra da das de delas dele deles dessa desse desta deste
do dos e é ela elas ele eles em entre era eram essa esse
esta este eu fazer foi fosse há i isso isto j já lá lhe lhes
lhe lo los me mais mas me meu minha muito na não nas nem no nos
nós nossas nossa o os ou outra outro outras outros para pela pelas
pelo pelos por porque quando que quem se sem ser sido sobre sua suas
também te ter teu tua tuas um uma umas uns você vocês vos à às
vi vii viii ix xi xii xiii xiv xv além assim ainda ao aí bem
cf art artigo são º ª
""".split())

STOPWORDS_EN = set("""
a an the and or but if in on at to for of is are was were be been
being have has had do does did will would could should may might
must shall can about above after before between by down from into
like more most not now only other our out own same so than then
there these they this those through under until up very what
when where which while who with your its it he she we you
""".split())

ALL_STOPWORDS = STOPWORDS_PT | STOPWORDS_EN


# ── Funções de Processamento ──────────────────────────────────────────────────
def extrair_texto_pdf(arquivo) -> str:
    texto = ""
    with pdfplumber.open(arquivo) as pdf:
        for page in pdf.pages:
            t = page.extract_text()
            if t:
                texto += t + "\n"
    return texto


def preprocessar(texto: str, remover_stop: bool = True,
                 min_len: int = 2) -> list:
    texto = texto.lower()
    texto = re.sub(r'\d+', '', texto)
    texto = re.sub(r'[^\w\sàáâãäéêëíîïóôõöúûüçñ]', ' ', texto)
    tokens = texto.split()
    if remover_stop:
        tokens = [t for t in tokens if t not in ALL_STOPWORDS and len(t) >= min_len]
    else:
        tokens = [t for t in tokens if len(t) >= min_len]
    return tokens


def get_ngrams(tokens: list, n: int) -> list:
    return [" ".join(tokens[i:i+n]) for i in range(len(tokens)-n+1)]


def estatisticas_basicas(texto_original: str, tokens: list) -> dict:
    palavras_orig = texto_original.split()
    chars_sem_espaco = len(texto_original.replace(" ", "").replace("\n", ""))
    sentencas = len(re.split(r'[.!?]+', texto_original))
    paragrafos = len([p for p in texto_original.split('\n\n') if p.strip()])
    vocabulario = set(tokens)
    freq = Counter(tokens)
    ttm = len(vocabulario) / len(tokens) if tokens else 0  # type-token ratio
    return {
        "total_palavras": len(palavras_orig),
        "total_tokens_limpos": len(tokens),
        "vocabulario_unico": len(vocabulario),
        "total_caracteres": len(texto_original),
        "chars_sem_espaco": chars_sem_espaco,
        "num_sentencas": sentencas,
        "num_paragrafos": paragrafos,
        "type_token_ratio": round(ttm, 4),
        "freq": freq,
    }


def gerar_wordcloud(tokens: list, colormap: str = "Blues"):
    texto = " ".join(tokens)
    if not texto.strip():
        return None
    wc = WordCloud(
        width=900, height=450,
        background_color="white",
        colormap=colormap,
        max_words=150,
        collocations=False,
    ).generate(texto)
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    plt.tight_layout(pad=0)
    return fig


# ── UI Principal ──────────────────────────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <h1>📊 Análise Estatística de Textos</h1>
    <p>Extraia insights linguísticos a partir de texto livre ou documentos PDF</p>
</div>
""", unsafe_allow_html=True)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/color/96/bar-chart.png", width=80)
    st.markdown("### ⚙️ Configurações")

    fonte = st.radio("📥 Fonte de dados", ["✏️ Digitar texto", "📄 Upload de PDF"],
                     index=0, label_visibility="collapsed")

    st.markdown("---")
    st.markdown("### 🔧 Opções de Análise")
    remover_stop = st.toggle("Remover stopwords", value=True)
    min_len = st.slider("Tamanho mínimo da palavra (letras)", 2, 6, 2)
    top_n = st.slider("Top-N palavras/n-gramas", 5, 30, 15)
    colormap_wc = st.selectbox(
        "Paleta da nuvem de palavras",
        ["Blues", "viridis", "plasma", "magma", "YlOrRd", "RdPu", "BuGn"],
        index=0,
    )

    st.markdown("---")
    st.markdown("### 📖 Como usar")
    st.markdown("""
1. Escolha a fonte de dados  
2. Insira seu texto ou PDF  
3. Clique em **Analisar**  
4. Explore as abas com os resultados
""")

# ── Entrada de Dados ──────────────────────────────────────────────────────────
texto_raw = ""

if "✏️" in fonte:
    st.markdown('<div class="section-header">✏️ Inserir Texto</div>', unsafe_allow_html=True)
    texto_raw = st.text_area(
        "Cole ou digite seu texto aqui:",
        height=220,
        placeholder="Ex.: A análise estatística de textos é uma área fascinante do Processamento de Linguagem Natural...",
        label_visibility="collapsed",
    )
else:
    st.markdown('<div class="section-header">📄 Upload de PDF</div>', unsafe_allow_html=True)
    arquivo_pdf = st.file_uploader("Selecione um arquivo PDF", type=["pdf"])
    if arquivo_pdf:
        with st.spinner("Extraindo texto do PDF..."):
            try:
                texto_raw = extrair_texto_pdf(arquivo_pdf)
                st.success(f"✅ PDF processado com sucesso! {len(texto_raw):,} caracteres extraídos.")
                with st.expander("👁️ Pré-visualizar texto extraído"):
                    st.text(texto_raw[:2000] + ("..." if len(texto_raw) > 2000 else ""))
            except Exception as e:
                st.error(f"Erro ao processar o PDF: {e}")

col_btn, _ = st.columns([1, 4])
analisar = col_btn.button("🔍 Analisar Texto", type="primary", use_container_width=True)

# ── Análise e Resultados ──────────────────────────────────────────────────────
if analisar:
    if not texto_raw or not texto_raw.strip():
        st.warning("⚠️ Por favor, insira um texto antes de analisar.")
        st.stop()

    with st.spinner("Processando..."):
        tokens = preprocessar(texto_raw, remover_stop=remover_stop, min_len=min_len)
        tokens_com_stop = preprocessar(texto_raw, remover_stop=False, min_len=1)
        stats = estatisticas_basicas(texto_raw, tokens)
        bigramas = get_ngrams(tokens, 2)
        trigramas = get_ngrams(tokens, 3)
        quadrigramas = get_ngrams(tokens, 4)

    if not tokens:
        st.error("Nenhum token encontrado após o pré-processamento. Verifique o texto.")
        st.stop()

    # ── Métricas Rápidas ──────────────────────────────────────────────────────
    st.markdown('<div class="section-header">📈 Visão Geral</div>', unsafe_allow_html=True)
    cols = st.columns(7)
    metricas = [
        (stats["total_palavras"],        "Palavras"),
        (stats["total_tokens_limpos"],   "Tokens Limpos"),
        (stats["vocabulario_unico"],     "Vocabulário"),
        (stats["total_caracteres"],      "Caracteres"),
        (stats["num_sentencas"],         "Sentenças"),
        (stats["num_paragrafos"],        "Parágrafos"),
        (f"{stats['type_token_ratio']:.2%}", "Riqueza Léxica"),
    ]
    for col, (val, lbl) in zip(cols, metricas):
        col.markdown(f"""
        <div class="metric-card">
            <div class="val">{val}</div>
            <div class="lbl">{lbl}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Tabs de Análise ───────────────────────────────────────────────────────
    tabs = st.tabs([
        "🔤 Palavras",
        "🔗 Bigramas",
        "🔗🔗 Trigramas",
        "☁️ Nuvem",
        "📊 Distribuição",
        "📋 Texto Processado",
    ])

    freq_df = pd.DataFrame(stats["freq"].most_common(top_n),
                           columns=["Palavra", "Frequência"])

    # ── Tab 1: Palavras ───────────────────────────────────────────────────────
    with tabs[0]:
        c1, c2 = st.columns([3, 2])
        with c1:
            st.markdown('<div class="section-header">Palavras Mais Frequentes</div>',
                        unsafe_allow_html=True)
            fig = px.bar(
                freq_df, x="Frequência", y="Palavra",
                orientation="h", color="Frequência",
                color_continuous_scale="Blues",
                text="Frequência",
            )
            fig.update_traces(textposition="outside")
            fig.update_layout(
                yaxis=dict(autorange="reversed"),
                coloraxis_showscale=False,
                margin=dict(l=0, r=20, t=20, b=20),
                height=420,
            )
            st.plotly_chart(fig, use_container_width=True)

        with c2:
            st.markdown('<div class="section-header">Tabela de Frequências</div>',
                        unsafe_allow_html=True)
            freq_df_show = freq_df.copy()
            freq_df_show["% do Total"] = (
                freq_df_show["Frequência"] / len(tokens) * 100
            ).round(2).astype(str) + "%"
            st.dataframe(freq_df_show, use_container_width=True, height=400)

        # Insights
        palavra_top = freq_df.iloc[0]
        st.markdown(f"""
        <div class="insight-box">
        💡 <b>Insight:</b> A palavra mais frequente é <b>"{palavra_top['Palavra']}"</b>
        com <b>{palavra_top['Frequência']}</b> ocorrências
        ({palavra_top['Frequência']/len(tokens)*100:.1f}% de todos os tokens).
        O vocabulário apresenta <b>{stats['vocabulario_unico']}</b> palavras únicas
        (riqueza léxica: <b>{stats['type_token_ratio']:.2%}</b>).
        </div>
        """, unsafe_allow_html=True)

    # ── Tab 2: Bigramas ───────────────────────────────────────────────────────
    with tabs[1]:
        if len(bigramas) == 0:
            st.info("Texto muito curto para calcular bigramas.")
        else:
            big_df = pd.DataFrame(
                Counter(bigramas).most_common(top_n),
                columns=["Bigrama", "Frequência"]
            )
            c1, c2 = st.columns([3, 2])
            with c1:
                st.markdown('<div class="section-header">Bigramas Mais Frequentes</div>',
                            unsafe_allow_html=True)
                fig = px.bar(
                    big_df, x="Frequência", y="Bigrama",
                    orientation="h", color="Frequência",
                    color_continuous_scale="Purples",
                    text="Frequência",
                )
                fig.update_traces(textposition="outside")
                fig.update_layout(
                    yaxis=dict(autorange="reversed"),
                    coloraxis_showscale=False,
                    margin=dict(l=0, r=20, t=20, b=20),
                    height=420,
                )
                st.plotly_chart(fig, use_container_width=True)
            with c2:
                st.markdown('<div class="section-header">Tabela de Bigramas</div>',
                            unsafe_allow_html=True)
                st.dataframe(big_df, use_container_width=True, height=400)

            top_big = big_df.iloc[0]
            st.markdown(f"""
            <div class="insight-box">
            💡 <b>Insight:</b> O bigrama mais frequente é <b>"{top_big['Bigrama']}"</b>
            ({top_big['Frequência']} ocorrências). Bigramas revelam associações
            entre palavras que unitermos não capturam.
            </div>
            """, unsafe_allow_html=True)

    # ── Tab 3: Trigramas ──────────────────────────────────────────────────────
    with tabs[2]:
        if len(trigramas) == 0:
            st.info("Texto muito curto para calcular trigramas.")
        else:
            tri_df = pd.DataFrame(
                Counter(trigramas).most_common(top_n),
                columns=["Trigrama", "Frequência"]
            )
            c1, c2 = st.columns([3, 2])
            with c1:
                st.markdown('<div class="section-header">Trigramas Mais Frequentes</div>',
                            unsafe_allow_html=True)
                fig = px.bar(
                    tri_df, x="Frequência", y="Trigrama",
                    orientation="h", color="Frequência",
                    color_continuous_scale="Greens",
                    text="Frequência",
                )
                fig.update_traces(textposition="outside")
                fig.update_layout(
                    yaxis=dict(autorange="reversed"),
                    coloraxis_showscale=False,
                    margin=dict(l=0, r=20, t=20, b=20),
                    height=420,
                )
                st.plotly_chart(fig, use_container_width=True)
            with c2:
                st.markdown('<div class="section-header">Tabela de Trigramas</div>',
                            unsafe_allow_html=True)
                st.dataframe(tri_df, use_container_width=True, height=400)

    # ── Tab 4: Nuvem de Palavras ──────────────────────────────────────────────
    with tabs[3]:
        st.markdown('<div class="section-header">☁️ Nuvem de Palavras</div>',
                    unsafe_allow_html=True)
        col_wc, col_info = st.columns([3, 1])
        with col_wc:
            fig_wc = gerar_wordcloud(tokens, colormap=colormap_wc)
            if fig_wc:
                st.pyplot(fig_wc, use_container_width=True)
                plt.close(fig_wc)
        with col_info:
            st.markdown("#### 📌 Top 10 Palavras")
            for i, (palavra, freq) in enumerate(
                stats["freq"].most_common(10), 1
            ):
                pct = freq / len(tokens) * 100
                st.markdown(f"**{i}.** {palavra} — {freq}× ({pct:.1f}%)")

        st.markdown(
            '<div class="section-header">☁️ Nuvem de Bigramas</div>',
            unsafe_allow_html=True
        )
        if bigramas:
            fig_wc2 = gerar_wordcloud(bigramas, colormap="plasma")
            if fig_wc2:
                st.pyplot(fig_wc2, use_container_width=True)
                plt.close(fig_wc2)

    # ── Tab 5: Distribuição ───────────────────────────────────────────────────
    with tabs[4]:
        st.markdown('<div class="section-header">📊 Distribuição de Frequências</div>',
                    unsafe_allow_html=True)

        c1, c2 = st.columns(2)

        with c1:
            # Histograma do comprimento das palavras
            comprimentos = [len(t) for t in tokens]
            comp_df = pd.DataFrame({"Comprimento": comprimentos})
            fig_hist = px.histogram(
                comp_df, x="Comprimento",
                title="Distribuição do Comprimento das Palavras",
                color_discrete_sequence=["#2563eb"],
                nbins=20,
            )
            fig_hist.update_layout(margin=dict(l=0, r=0, t=40, b=0))
            st.plotly_chart(fig_hist, use_container_width=True)

        with c2:
            # Pie chart das top-10 palavras
            top10 = stats["freq"].most_common(10)
            outros = len(tokens) - sum(f for _, f in top10)
            labels = [p for p, _ in top10] + ["Demais"]
            values = [f for _, f in top10] + [outros]
            fig_pie = px.pie(
                names=labels, values=values,
                title="Proporção das 10 Palavras Mais Frequentes",
                color_discrete_sequence=px.colors.sequential.Blues_r,
            )
            fig_pie.update_layout(margin=dict(l=0, r=0, t=40, b=0))
            st.plotly_chart(fig_pie, use_container_width=True)

        # Curva de Zipf
        st.markdown('<div class="section-header">📉 Lei de Zipf</div>',
                    unsafe_allow_html=True)
        all_freq = sorted(stats["freq"].values(), reverse=True)
        zipf_df = pd.DataFrame({
            "Rank": list(range(1, len(all_freq)+1)),
            "Frequência": all_freq,
        })
        fig_zipf = px.line(
            zipf_df, x="Rank", y="Frequência",
            log_x=True, log_y=True,
            title="Distribuição de Frequências (escala log-log) — Lei de Zipf",
            color_discrete_sequence=["#0ea5e9"],
        )
        fig_zipf.update_layout(margin=dict(l=0, r=0, t=40, b=0))
        st.plotly_chart(fig_zipf, use_container_width=True)
        st.markdown("""
        <div class="insight-box">
        💡 <b>Lei de Zipf:</b> Em linguagem natural, a frequência de uma palavra
        é inversamente proporcional ao seu rank. A curva log-log aproximadamente
        linear confirma este padrão neste texto.
        </div>
        """, unsafe_allow_html=True)

    # ── Tab 6: Texto Processado ───────────────────────────────────────────────
    with tabs[5]:
        c1, c2 = st.columns(2)
        with c1:
            st.markdown('<div class="section-header">📝 Texto Original</div>',
                        unsafe_allow_html=True)
            st.text_area("Texto Original", value=texto_raw, height=300,
                         label_visibility="collapsed", key="orig")
        with c2:
            st.markdown('<div class="section-header">🔧 Tokens Processados</div>',
                        unsafe_allow_html=True)
            st.text_area("Tokens Processados", value=" | ".join(tokens[:500]),
                         height=300, label_visibility="collapsed", key="tok")

        # Download dos dados
        st.markdown('<div class="section-header">⬇️ Exportar Dados</div>',
                    unsafe_allow_html=True)
        export_df = pd.DataFrame(
            stats["freq"].most_common(),
            columns=["Palavra", "Frequência"]
        )
        export_df["% do Total"] = (
            export_df["Frequência"] / len(tokens) * 100
        ).round(4)
        csv = export_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "📥 Baixar frequências (CSV)",
            data=csv,
            file_name="frequencias_palavras.csv",
            mime="text/csv",
        )

elif not analisar:
    # Estado inicial
    st.markdown("""
    <div style="text-align:center; padding: 3rem 1rem; color: #64748b;">
        <div style="font-size: 4rem; margin-bottom: 1rem;">📝</div>
        <h3 style="color: #475569;">Pronto para analisar seu texto</h3>
        <p>Escolha a fonte de dados na barra lateral, insira seu conteúdo e clique em <b>Analisar Texto</b>.</p>
        <br>
        <div style="display:flex; justify-content:center; gap:2rem; flex-wrap:wrap; margin-top:1rem;">
            <div style="background:#f1f5f9; border-radius:10px; padding:1rem 1.5rem; min-width:160px;">
                <div style="font-size:2rem">🔤</div><b>Frequência de Palavras</b>
            </div>
            <div style="background:#f1f5f9; border-radius:10px; padding:1rem 1.5rem; min-width:160px;">
                <div style="font-size:2rem">🔗</div><b>N-gramas</b>
            </div>
            <div style="background:#f1f5f9; border-radius:10px; padding:1rem 1.5rem; min-width:160px;">
                <div style="font-size:2rem">☁️</div><b>Nuvem de Palavras</b>
            </div>
            <div style="background:#f1f5f9; border-radius:10px; padding:1rem 1.5rem; min-width:160px;">
                <div style="font-size:2rem">📉</div><b>Lei de Zipf</b>
            </div>
            <div style="background:#f1f5f9; border-radius:10px; padding:1rem 1.5rem; min-width:160px;">
                <div style="font-size:2rem">📊</div><b>Distribuição</b>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

# ── Rodapé ────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("""
<div style="text-align:center; color:#94a3b8; font-size:.8rem; padding:.5rem 0 1rem;">
    📊 Análise Estatística de Textos · Tópicos em NLP · 2025/2026
</div>
""", unsafe_allow_html=True)