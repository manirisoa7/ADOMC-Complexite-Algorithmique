"""
ADOMC — Complexité Algorithmique
Application Streamlit interactive
"""
import os, sys
sys.path.insert(0, os.path.dirname(__file__))

import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from methodes.topsis import topsis, complexite_theorique as topsis_ops
from methodes.electre import electre, complexite_theorique as electre_ops
from methodes.nsga2   import nsga2,   ops_theoriques as nsga2_ops
from generateur import generer_matrice, vers_dataframe, generer_courbe_complexite, benchmark, ops_big_o
# ──────────────────────────────────────────────────────────────────────────────
# CONFIG
# ──────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ADOMC · Complexité Algorithmique",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded",
)

VIOLET  = "#6C5CE7"
ROSE    = "#E84393"
VERT    = "#00B894"
ORANGE  = "#FDCB6E"
CYAN    = "#00CEC9"
GRIS    = "#636e72"
BG      = "#0D0D1A"
CARD    = "#13132B"
BORDER  = "#2D2D4E"

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Sora:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] {{
    font-family: 'Sora', sans-serif;
    background: {BG};
    color: #E0E0F0;
}}

/* Sidebar */
section[data-testid="stSidebar"] {{
    background: #0A0A18 !important;
    border-right: 1px solid {BORDER};
}}
section[data-testid="stSidebar"] * {{ color: #C0C0E0 !important; }}

/* Masquer le header Streamlit */
header[data-testid="stHeader"] {{ background: transparent; }}
.stDeployButton {{ display:none; }}

/* Cards */
.card {{
    background: {CARD};
    border: 1px solid {BORDER};
    border-radius: 14px;
    padding: 1.25rem 1.5rem;
    margin-bottom: 1rem;
}}

.card-accent {{
    border-left: 3px solid {VIOLET};
}}

/* Hero */
.hero {{
    text-align: center;
    padding: 2.5rem 1rem 1.5rem;
}}
.hero-tag {{
    font-family: 'Space Mono', monospace;
    font-size: 0.7rem;
    letter-spacing: 0.25em;
    color: {VIOLET};
    text-transform: uppercase;
    margin-bottom: 0.75rem;
}}
.hero-title {{
    font-size: 2.6rem;
    font-weight: 700;
    line-height: 1.1;
    background: linear-gradient(135deg, #fff 30%, {VIOLET});
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin-bottom: 0.5rem;
}}
.hero-sub {{
    font-size: 1rem;
    font-weight: 300;
    color: #8888AA;
    max-width: 540px;
    margin: 0 auto;
}}

/* Section titles */
.sec {{
    font-family: 'Space Mono', monospace;
    font-size: 0.65rem;
    letter-spacing: 0.2em;
    color: {VIOLET};
    text-transform: uppercase;
    margin: 2rem 0 0.75rem;
    display: flex;
    align-items: center;
    gap: 10px;
}}
.sec::after {{
    content: '';
    flex: 1;
    height: 1px;
    background: {BORDER};
}}

/* Metric cards */
.mcard {{
    background: {CARD};
    border: 1px solid {BORDER};
    border-radius: 12px;
    padding: 1rem;
    text-align: center;
}}
.mcard-val {{
    font-family: 'Space Mono', monospace;
    font-size: 1.9rem;
    font-weight: 700;
    color: #fff;
    line-height: 1;
}}
.mcard-lbl {{
    font-size: 0.7rem;
    color: #8888AA;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin-top: 0.4rem;
}}
.mcard-sub {{
    font-size: 0.65rem;
    color: {VIOLET};
    margin-top: 0.2rem;
    font-family: 'Space Mono', monospace;
}}

/* Winner */
.winner {{
    background: linear-gradient(135deg, #0D2818, #0A1F12);
    border: 1px solid #00B894;
    border-radius: 12px;
    padding: 1rem 1.25rem;
    margin-bottom: 0.75rem;
}}
.winner-lbl {{
    font-size: 0.65rem;
    letter-spacing: 0.15em;
    color: {VERT};
    text-transform: uppercase;
    font-family: 'Space Mono', monospace;
}}
.winner-name {{
    font-family: 'Space Mono', monospace;
    font-size: 1.8rem;
    font-weight: 700;
    color: {VERT};
}}

/* Complexity box */
.cbox {{
    background: #0F0F24;
    border: 1px solid {BORDER};
    border-radius: 10px;
    padding: 1rem 1.25rem;
    margin-bottom: 1.5rem;
}}
.cbox-name {{
    font-size: 0.8rem;
    color: #8888AA;
    margin-bottom: 0.25rem;
}}
.cbox-formula {{
    font-family: 'Space Mono', monospace;
    font-size: 1.2rem;
    font-weight: 700;
}}
.cbox-detail {{
    font-size: 0.72rem;
    color: #8888AA;
    margin-top: 0.3rem;
    font-family: 'Space Mono', monospace;
}}

/* Badge temps */
.tbadge {{
    display: inline-block;
    font-family: 'Space Mono', monospace;
    font-size: 0.7rem;
    padding: 3px 10px;
    border-radius: 20px;
    margin-top: 0.5rem;
}}
.tbadge-fast   {{ background:#002E1E; color:{VERT};   border:1px solid {VERT}; }}
.tbadge-medium {{ background:#2E1E00; color:{ORANGE}; border:1px solid {ORANGE}; }}
.tbadge-slow   {{ background:#2E0015; color:{ROSE};   border:1px solid {ROSE}; }}

/* Info box */
.info {{
    background: #0F0F24;
    border-left: 3px solid {VIOLET};
    border-radius: 0 8px 8px 0;
    padding: 0.75rem 1rem;
    font-size: 0.82rem;
    color: #AAA8CC;
    margin: 0.75rem 0;
}}

/* Tabs custom */
div[data-baseweb="tab-list"] {{
    background: {CARD} !important;
    border-radius: 10px;
    padding: 4px;
    border: 1px solid {BORDER};
    gap: 4px;
}}
div[data-baseweb="tab"] {{
    background: transparent !important;
    border-radius: 7px !important;
    color: #8888AA !important;
    font-family: 'Sora', sans-serif !important;
    font-size: 0.82rem !important;
}}
div[data-baseweb="tab"][aria-selected="true"] {{
    background: {VIOLET} !important;
    color: #fff !important;
}}
div[data-baseweb="tab-panel"] {{ padding-top: 1.5rem !important; }}

/* Dataframe */
.stDataFrame {{ background: {CARD} !important; border-radius: 10px; }}

/* Bouton */
.stButton > button {{
    background: {VIOLET};
    color: white;
    border: none;
    border-radius: 8px;
    font-family: 'Sora', sans-serif;
    font-weight: 600;
    font-size: 0.85rem;
    padding: 0.55rem 1.2rem;
    width: 100%;
    transition: opacity .2s, transform .1s;
}}
.stButton > button:hover {{ opacity:.85; transform: translateY(-1px); }}
.stButton > button:active {{ transform: translateY(0); }}

div[data-testid="stVerticalBlock"] {{ gap: 0 !important; }}
</style>
""", unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ──────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## Configuration")
    st.markdown("---")

    st.markdown("**Taille du problème**")
    n_alt  = st.slider("Alternatives (n)", 3, 300, 10)
    n_crit = st.slider("Critères (m)", 2, 15, 5)

    st.markdown("---")
    st.markdown("**Méthodes**")
    use_topsis  = st.checkbox("TOPSIS  — O(n×m)", value=True)
    use_electre = st.checkbox("ELECTRE — O(n²×m)", value=True)
    use_nsga2   = st.checkbox("NSGA-II — O(G×n²×m)", value=False)
    if use_nsga2:
        n_gen = st.slider("Générations (G)", 5, 100, 20, step=5)
        st.caption("⚠️ NSGA-II est lent sur n > 50")
    else:
        n_gen = 20

    st.markdown("---")
    seed = st.number_input("Graine aléatoire", 0, 9999, 42)
    st.markdown("<br>", unsafe_allow_html=True)
    lancer = st.button("▶  Lancer la simulation")

    st.markdown("---")
    st.markdown("**Page**")
    page = st.radio("", ["Simulation", "Théorie Big-O"],
                    label_visibility="collapsed")


# ──────────────────────────────────────────────────────────────────────────────
# HERO
# ──────────────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
  <div class="hero-tag">Aide à la Décision et Optimisation Multi-Critère</div>
  <div class="hero-title">Complexité Algorithmique</div>
  <div class="hero-sub">M2 IG G1 - Groupe 31</div>
</div>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE : SIMULATION
# ══════════════════════════════════════════════════════════════════════════════
if page == "Simulation":

    matrix, weights, impacts, noms_alt, noms_crit = generer_matrice(n_alt, n_crit, seed=int(seed))
    df_mat, row_poids, row_impact = vers_dataframe(
    matrix,
    noms_alt,
    noms_crit,
    weights,
    impacts
)

    # ── Info taille ──────────────────────────────────────────────────────────
    st.markdown('<div class="sec">Problème généré</div>', unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    cards = [
        (str(n_alt),        "Alternatives",    "n lignes"),
        (str(n_crit),       "Critères",        "m colonnes"),
        (str(n_alt*n_crit), "Cellules",        "n × m"),
        (str(seed),         "Graine",          "reproductible"),
    ]
    for col, (val, lbl, sub) in zip([c1,c2,c3,c4], cards):
        col.markdown(f"""
        <div class="mcard">
          <div class="mcard-val">{val}</div>
          <div class="mcard-lbl">{lbl}</div>
          <div class="mcard-sub">{sub}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br> <br>", unsafe_allow_html=True)
    with st.expander("Voir la matrice de décision", expanded=(n_alt <= 15)):
        st.dataframe(
            df_mat.style.format("{:.2f}").background_gradient(cmap="Blues", axis=0),
            use_container_width=True
        )
        st.dataframe(row_poids, use_container_width=True)
        st.dataframe(row_impact, use_container_width=True)
        st.caption(f"Poids : {[round(w,3) for w in weights]}   |   Impacts : {impacts}")

    # ── Exécution ────────────────────────────────────────────────────────────
    resultats = {}
    if use_topsis:
        s, cl, t, et = topsis(matrix, weights, impacts)
        resultats["TOPSIS"] = dict(scores=s, classement=cl, temps=t,
                                   ops=topsis_ops(n_alt, n_crit),
                                   formule="O(n × m)", couleur=VIOLET, etapes=et)
    if use_electre:
        s, cl, t, et = electre(matrix, weights, impacts)
        resultats["ELECTRE I"] = dict(scores=s, classement=cl, temps=t,
                                      ops=electre_ops(n_alt, n_crit),
                                      formule="O(n² × m)", couleur=ROSE, etapes=et)
    if use_nsga2:
        with st.spinner(f"NSGA-II en cours ({n_gen} générations)…"):
            s, cl, t, et = nsga2(matrix, weights, impacts, n_gen=n_gen, seed=int(seed))
        resultats["NSGA-II"] = dict(scores=s, classement=cl, temps=t,
                                    ops=nsga2_ops(n_alt, n_crit, n_gen),
                                    formule=f"O(G×n²×m) G={n_gen}", couleur=CYAN, etapes=et)

    if not resultats:
        st.warning("Sélectionnez au moins une méthode dans le panneau gauche.")
        st.stop()

    # ── Classements ──────────────────────────────────────────────────────────
    st.markdown('<div class="sec">Classements</div>', unsafe_allow_html=True)
    cols = st.columns(len(resultats))
    for col, (nom, res) in zip(cols, resultats.items()):
        with col:
            gagnant = noms_alt[res["classement"][0]]
            t_ms    = res["temps"]
            badge_cls = ("tbadge-fast" if t_ms < 10
                         else "tbadge-medium" if t_ms < 200 else "tbadge-slow")

            st.markdown(f"#### {nom}")
            st.markdown(f"""
            <div class="winner">
              <div class="winner-lbl">Meilleure alternative</div>
              <div class="winner-name">{gagnant}</div>
            </div>
            <span class="tbadge {badge_cls}">⏱ {t_ms:.3f} ms</span>
            """, unsafe_allow_html=True)

            st.markdown("<br> <br>", unsafe_allow_html=True)
            df_res = pd.DataFrame({
                "Rang": range(1, n_alt+1),
                "Alt.": [noms_alt[i] for i in res["classement"]],
                "Score": [round(float(res["scores"][i]), 4) for i in res["classement"]],
            })
            st.dataframe(df_res, use_container_width=True, hide_index=True, height=280)

    # ── Graphique scores ─────────────────────────────────────────────────────
    st.markdown('<div class="sec">Scores par alternative</div>', unsafe_allow_html=True)
    fig_s = go.Figure()
    for nom, res in resultats.items():
        fig_s.add_trace(go.Bar(
            name=nom, x=noms_alt,
            y=[round(float(res["scores"][i]), 4) for i in range(n_alt)],
            marker_color=res["couleur"], opacity=0.85,
        ))
    fig_s.update_layout(
        barmode="group", height=360,
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Sora", color="#C0C0E0"),
        xaxis=dict(showgrid=False, color="#8888AA"),
        yaxis=dict(gridcolor=BORDER, color="#8888AA"),
        legend=dict(orientation="h", y=1.08, x=1, xanchor="right",
                    bgcolor="rgba(0,0,0,0)"),
        margin=dict(l=30, r=10, t=10, b=30),
    )
    st.plotly_chart(fig_s, use_container_width=True)

    # ── Analyse complexité ───────────────────────────────────────────────────
    st.markdown('<div class="sec">Analyse de la complexité</div>', unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)
    ca, cb = st.columns(2)

    with ca:
        for nom, res in resultats.items():
            color = res["couleur"]
            st.markdown(f"""
            <div class="cbox">
              <div class="cbox-name">{nom}</div>
              <div class="cbox-formula" style="color:{color}">{res['formule']}</div>
              <div class="cbox-detail">
                n={n_alt}, m={n_crit} → {res['ops']:,} opérations théoriques<br>
                Temps mesuré : {res['temps']:.4f} ms
              </div>
            </div>""", unsafe_allow_html=True)

        if len(resultats) == 2:
            vals = list(resultats.values())
            ratio = vals[1]["ops"] / max(vals[0]["ops"], 1)
            st.markdown(f"""
            <div class="info">
              ELECTRE nécessite <strong>{ratio:.1f}×</strong> plus d'opérations
              que TOPSIS pour ce problème (n={n_alt}, m={n_crit}).
            </div>""", unsafe_allow_html=True)

    with cb:
        noms_b = list(resultats.keys())
        temps_b = [res["temps"] for res in resultats.values()]
        couleurs_b = [res["couleur"] for res in resultats.values()]
        fig_t = go.Figure(go.Bar(
            x=noms_b, y=[round(t, 4) for t in temps_b],
            marker_color=couleurs_b, opacity=0.85,
            text=[f"{t:.3f} ms" for t in temps_b],
            textposition="outside",
            textfont=dict(family="Space Mono", color="#E0E0F0"),
        ))
        fig_t.update_layout(
            title=dict(text="Temps d'exécution (ms)", font=dict(color="#8888AA", size=12)),
            height=300,
            plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
            font=dict(family="Sora", color="#C0C0E0"),
            xaxis=dict(showgrid=False),
            yaxis=dict(gridcolor=BORDER, color="#8888AA"),
            margin=dict(l=10, r=10, t=40, b=20),
        )
        st.plotly_chart(fig_t, use_container_width=True)

    # ── Scalabilité benchmark ────────────────────────────────────────────────
    st.markdown('<div class="sec">Scalabilité — benchmark réel</div>', unsafe_allow_html=True)
    st.caption("Temps mesuré pour m=5 critères fixes, n croissant (moyenne sur 3 répétitions)")

    TAILLES = [3, 5, 10, 20, 35, 50, 75, 100, 150, 200]

    with st.spinner("Benchmark en cours…"):
        bench = {}
        if "TOPSIS" in resultats:
            bench["TOPSIS"] = benchmark(topsis, TAILLES, m_fixe=5, seed=int(seed))
        if "ELECTRE I" in resultats:
            bench["ELECTRE I"] = benchmark(electre, TAILLES, m_fixe=5, seed=int(seed))
        if "NSGA-II" in resultats:
            _ng = n_gen
            bench["NSGA-II"] = benchmark(
                lambda mat, w, imp: nsga2(mat, w, imp, n_gen=_ng, seed=int(seed)),
                [t for t in TAILLES if t <= 50],   # limité car lent
                m_fixe=5, seed=int(seed), repetitions=1
            )

    fig_b = go.Figure()
    for nom, data in bench.items():
        col = VIOLET if nom == "TOPSIS" else (ROSE if nom == "ELECTRE I" else CYAN)
        fig_b.add_trace(go.Scatter(
            x=list(data.keys()), y=list(data.values()),
            mode="lines+markers", name=nom,
            line=dict(color=col, width=2.5),
            marker=dict(size=7, color=col,
                        line=dict(color=BG, width=2)),
        ))
    fig_b.update_layout(
        height=380,
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Sora", color="#C0C0E0"),
        xaxis=dict(title="n (alternatives)", showgrid=False, color="#8888AA"),
        yaxis=dict(title="Temps (ms)", gridcolor=BORDER, color="#8888AA"),
        legend=dict(orientation="h", y=1.08, x=1, xanchor="right",
                    bgcolor="rgba(0,0,0,0)"),
        margin=dict(l=40, r=10, t=10, b=40),
    )
    st.plotly_chart(fig_b, use_container_width=True)
    st.markdown("""
    <div class="info">
      <strong>Observation clé</strong> : ELECTRE croît bien plus vite que TOPSIS
      quand n augmente, à cause de sa boucle de comparaisons par paires en O(n²).
      C'est exactement ce que prédit la théorie de la complexité algorithmique.
    </div>""", unsafe_allow_html=True)

    # ── Étapes internes (pédagogie) ──────────────────────────────────────────
    st.markdown('<div class="sec">Matrices intermédiaires (pédagogie)</div>',
                unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)

    for nom, res in resultats.items():
        with st.expander(f"Étapes internes — {nom}", expanded=False):
            for etape_nom, mat in res["etapes"].items():
                st.markdown(f"**{etape_nom}**")
                if isinstance(mat, np.ndarray) and mat.ndim == 2:
                    df_e = pd.DataFrame(
                        mat.round(4),
                        index=noms_alt[:mat.shape[0]],
                        columns=noms_alt[:mat.shape[1]] if mat.shape[1]==n_alt else noms_crit[:mat.shape[1]]
                    )
                    st.dataframe(df_e, use_container_width=True)
                elif isinstance(mat, np.ndarray) and mat.ndim == 1:
                    st.write(dict(zip(
                        noms_crit[:len(mat)] if len(mat)==n_crit else noms_alt[:len(mat)],
                        mat.round(4).tolist()
                    )))
                else:
                    st.write(mat)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE : THÉORIE BIG-O
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Théorie Big-O":

    st.markdown('<div class="sec">Classes de complexité</div>', unsafe_allow_html=True)

    N = list(range(1, 61))
    bigo = ops_big_o(N, m=n_crit, G=n_gen)

    CLASSES = {
        "O(1)":       ("#10B981", "dash"),
        "O(log n)":   ("#3B82F6", "dot"),
        "O(n)":       (VIOLET,    "solid"),
        "O(n log n)": (ORANGE,    "solid"),
        "O(n²)":      (ROSE,      "solid"),
        "O(G×n²×m)":  (CYAN,      "solid"),
    }

    fig_c = go.Figure()

    for cls, (col, dash) in CLASSES.items():

        if cls == "O(G×n²×m)":
            vals = bigo.get("NSGA-II O(G×n²×m)", [])
        else:
            vals = bigo.get(cls, [])

        fig_c.add_trace(go.Scatter(
            x=N,
            y=vals,
            mode="lines",
            name=cls,
            line=dict(color=col, width=2.2, dash=dash),
        ))

    fig_c.update_layout(
        height=420,
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Sora", color="#C0C0E0"),
        xaxis=dict(
            title="n",
            showgrid=False,
            color="#8888AA"
        ),
        yaxis=dict(
            title="Opérations",
            gridcolor=BORDER,
            color="#8888AA",
            range=[0, 500]
        ),
        legend=dict(
            orientation="h",
            y=1.08,
            x=0.5,
            xanchor="center",
            bgcolor="rgba(0,0,0,0)"
        ),
        margin=dict(l=40, r=10, t=10, b=40),
    )

    st.plotly_chart(fig_c, use_container_width=True)

    # ─────────────────────────────────────────────────────────────────────────
    # Tableau synthèse
    # ─────────────────────────────────────────────────────────────────────────
    st.markdown(
        '<div class="sec">Synthèse — méthodes ADOMC</div>',
        unsafe_allow_html=True
    )
    st.markdown("<br>", unsafe_allow_html=True)

    df_syn = pd.DataFrame({
        "Méthode": [
            "TOPSIS",
            "AHP",
            "ELECTRE I",
            "PROMETHEE II",
            "NSGA-II"
        ],

        "Complexité": [
            "O(n × m)",
            "O(m²)",
            "O(n² × m)",
            "O(n² × m)",
            "O(G × n² × m)"
        ],

        "Classe": [
            "Linéaire",
            "Quadratique (m)",
            "Quadratique (n)",
            "Quadratique (n)",
            "Quadratique (n) × G"
        ],

        "Grand n ?": [
            "Excellent",
            "Bon",
            "Moyen",
            "Moyen",
            "Très lourd"
        ],

        "Implémenté ici": [
            "✅",
            "—",
            "✅",
            "—",
            "✅"
        ],
    })

    st.dataframe(
        df_syn,
        use_container_width=True,
        hide_index=True
    )

    # ─────────────────────────────────────────────────────────────────────────
    # Courbes TOPSIS vs ELECTRE vs NSGA-II
    # ─────────────────────────────────────────────────────────────────────────
    st.markdown(
        '<div class="sec">TOPSIS vs ELECTRE vs NSGA-II</div>',
        unsafe_allow_html=True
    )

    N2 = [1, 5, 10, 25, 50, 100, 200, 500, 1000]

    bigo2 = ops_big_o(
        N2,
        m=n_crit,
        G=n_gen
    )

    fig_ae = go.Figure()

    # TOPSIS
    fig_ae.add_trace(go.Scatter(
        x=N2,
        y=bigo2["TOPSIS O(n×m)"],
        mode="lines+markers",
        name="TOPSIS — O(n×m)",
        line=dict(color=VIOLET, width=2.5),
        marker=dict(size=6),
    ))

    # ELECTRE
    fig_ae.add_trace(go.Scatter(
        x=N2,
        y=bigo2["ELECTRE O(n²×m)"],
        mode="lines+markers",
        name="ELECTRE — O(n²×m)",
        line=dict(color=ROSE, width=2.5),
        marker=dict(size=6),
    ))

    # NSGA-II
    fig_ae.add_trace(go.Scatter(
        x=N2,
        y=bigo2["NSGA-II O(G×n²×m)"],
        mode="lines+markers",
        name="NSGA-II — O(G×n²×m)",
        line=dict(color=CYAN, width=2.5),
        marker=dict(size=6),
    ))

    fig_ae.update_layout(
        height=400,
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Sora", color="#C0C0E0"),

        xaxis=dict(
            title="n (alternatives)",
            showgrid=False,
            color="#8888AA"
        ),

        yaxis=dict(
            title="Opérations théoriques (échelle log)",
            gridcolor=BORDER,
            color="#8888AA",
            type="log"
        ),

        legend=dict(
            orientation="h",
            y=1.08,
            x=0.5,
            xanchor="center",
            bgcolor="rgba(0,0,0,0)"
        ),

        margin=dict(l=40, r=10, t=10, b=40),
    )

    st.plotly_chart(fig_ae, use_container_width=True)

    st.markdown(f"""
    <div class="info">
       <strong>Observation :</strong><br><br>

      • TOPSIS croît presque linéairement.<br>
      • ELECTRE explose en O(n²).<br>
      • NSGA-II est encore plus coûteux car il répète
      les comparaisons sur <strong>{n_gen} générations</strong>.<br><br>

      Pour les grands problèmes multicritères,
      NSGA-II devient rapidement très lourd.
    </div>
    """, unsafe_allow_html=True)

    # ─────────────────────────────────────────────────────────────────────────
    # Explications pédagogiques
    # ─────────────────────────────────────────────────────────────────────────
    st.markdown(
        '<div class="sec">Pourquoi cette différence ?</div>',
        unsafe_allow_html=True
    )
    st.markdown("<br>", unsafe_allow_html=True)

    ca, cb, cc = st.columns(3)

    # TOPSIS
    with ca:
        st.markdown("""
        <div class="card card-accent">
          <div style="
            color:#6C5CE7;
            font-family:'Space Mono';
            font-size:.7rem;
            letter-spacing:.15em;
            text-transform:uppercase;
          ">
            TOPSIS
          </div>

          <p style="margin:.5rem 0; font-size:.9rem;">
            Chaque alternative est comparée
            uniquement à deux références :
            A⁺ et A⁻.<br><br>

            Le coût augmente proportionnellement à n.
          </p>
        </div>
        """, unsafe_allow_html=True)

    # ELECTRE
    with cb:
        st.markdown(f"""
        <div class="card" style="border-left:3px solid {ROSE}">
          <div style="
            color:{ROSE};
            font-family:'Space Mono';
            font-size:.7rem;
            letter-spacing:.15em;
            text-transform:uppercase;
          ">
            ELECTRE I
          </div>

          <p style="margin:.5rem 0; font-size:.9rem;">
            Chaque alternative est comparée
            à toutes les autres.<br><br>

            Cela crée n² comparaisons.
          </p>
        </div>
        """, unsafe_allow_html=True)

    # NSGA-II
    with cc:
        st.markdown(f"""
        <div class="card" style="border-left:3px solid {CYAN}">
          <div style="
            color:{CYAN};
            font-family:'Space Mono';
            font-size:.7rem;
            letter-spacing:.15em;
            text-transform:uppercase;
          ">
            NSGA-II
          </div>

          <p style="margin:.5rem 0; font-size:.9rem;">
            NSGA-II répète les comparaisons
            quadratiques pendant plusieurs générations.<br><br>

            Le facteur G multiplie fortement
            le temps d'exécution.
          </p>
        </div>
        """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE : À PROPOS
# ══════════════════════════════════════════════════════════════════════════════
elif page == "ℹ️ À propos":

    st.markdown('<div class="sec">Objectif du projet</div>', unsafe_allow_html=True)
    st.markdown("""
    <div class="card">
      Cette application illustre de manière <strong>interactive et visuelle</strong>
      la complexité algorithmique des méthodes d'Aide à la Décision et d'Optimisation
      Multicritère (ADOMC). Elle a été développée dans le cadre d'un projet académique
      sur le thème <em>"Complexité Algorithmique"</em>.
    </div>""", unsafe_allow_html=True)

    ca, cb = st.columns(2)
    with ca:
        st.markdown('<div class="sec">Méthodes implémentées</div>', unsafe_allow_html=True)
        st.markdown(f"""
        <div class="cbox">
          <div class="cbox-name">TOPSIS</div>
          <div class="cbox-formula" style="color:{VIOLET}">O(n × m)</div>
          <div class="cbox-detail">
            Hwang & Yoon, 1981<br>
            Comparaison à la solution idéale
          </div>
        </div>
        <div class="cbox">
          <div class="cbox-name">ELECTRE I</div>
          <div class="cbox-formula" style="color:{ROSE}">O(n² × m)</div>
          <div class="cbox-detail">
            Bernard Roy, 1968<br>
            Surclassement par paires
          </div>
        </div>
        <div class="cbox">
          <div class="cbox-name">NSGA-II</div>
          <div class="cbox-formula" style="color:{CYAN}">O(G × n² × m)</div>
          <div class="cbox-detail">
            Deb et al., 2002<br>
            Algorithme évolutionnaire multi-objectif
          </div>
        </div>""", unsafe_allow_html=True)

    with cb:
        st.markdown('<div class="sec">Technologies</div>', unsafe_allow_html=True)
        techs = [
            ("🐍 Python 3.10+",     "Langage principal"),
            ("⚡ Streamlit",         "Interface web interactive"),
            ("🔢 NumPy",             "Calculs matriciels"),
            ("📊 Plotly",            "Graphiques interactifs"),
            ("🗃️ Pandas",            "Manipulation des données"),
        ]
        for tech, desc in techs:
            st.markdown(f"""
            <div style="display:flex; justify-content:space-between; align-items:center;
                        padding:.5rem 0; border-bottom:1px solid {BORDER};">
              <span style="font-weight:500">{tech}</span>
              <span style="font-size:.75rem; color:#8888AA">{desc}</span>
            </div>""", unsafe_allow_html=True)

    st.markdown('<div class="sec">Structure du projet</div>', unsafe_allow_html=True)
    st.markdown(f"""
    <div class="cbox" style="font-family:'Space Mono'; font-size:.8rem; line-height:2; color:#C0C0E0;">
      projet_adomc/<br>
      ├── <span style="color:{VIOLET}">app.py</span> &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;← point d'entrée Streamlit<br>
      ├── methodes/<br>
      │ &nbsp;&nbsp;├── <span style="color:{VIOLET}">topsis.py</span> &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;← O(n×m)<br>
      │ &nbsp;&nbsp;├── <span style="color:{ROSE}">electre.py</span> &nbsp;&nbsp;&nbsp;&nbsp;← O(n²×m)<br>
      │ &nbsp;&nbsp;└── <span style="color:{CYAN}">nsga2.py</span> &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;← O(G×n²×m)<br>
      └── utils/<br>
      &nbsp;&nbsp;&nbsp;&nbsp;└── <span style="color:{VERT}">generateur.py</span> &nbsp;← données + benchmark
    </div>""", unsafe_allow_html=True)

    st.markdown('<div class="sec">Références</div>', unsafe_allow_html=True)
    refs = [
        ("Roy, B. (1968)", "ELECTRE : une méthode pour guider le choix en présence de points de vue multiples"),
        ("Hwang & Yoon (1981)", "Multiple Attribute Decision Making — TOPSIS"),
        ("Cormen et al. (2009)", "Introduction to Algorithms — complexité algorithmique"),
        ("Ehrgott, M. (2005)", "Multicriteria Optimization"),
    ]
    for auteur, titre in refs:
        st.markdown(f"""
        <div style="padding:.6rem 0; border-bottom:1px solid {BORDER};">
          <span style="font-family:'Space Mono'; font-size:.72rem; color:{VIOLET}">{auteur}</span><br>
          <span style="font-size:.82rem; color:#C0C0E0">{titre}</span>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.caption("Projet ADOMC — Complexité Algorithmique · Réalisé avec Streamlit & Python")
