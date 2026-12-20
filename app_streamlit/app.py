# Application de présentation du projet. Lancement : python -m streamlit run app.py
import os
import pandas as pd
import altair as alt
import streamlit as st

DOSSIER = os.path.dirname(os.path.abspath(__file__))
DONNEES = os.path.join(DOSSIER, 'donnees')
MODELE = os.path.join(DOSSIER, 'modele_final')

st.set_page_config(page_title='Sentiment financier et rendements', layout='wide')

NOMS = {
    'marche_seul': 'Marché seul',
    'marche_finbert_moy': 'Marché + FinBERT',
    'marche_finbert_rec': 'Marché + FinBERT (récence)',
    'marche_minilm_moy': 'Marché + MiniLM',
    'marche_minilm_rec': 'Marché + MiniLM (récence)',
    'marche_both_moy': 'Marché + les deux',
    'marche_both_rec': 'Marché + les deux (récence)',
}
MODELES = {'lightgbm': 'LightGBM', 'random_forest': 'Random Forest', 'logreg': 'Régression logistique'}
APPROCHES = {'fine_tuning_distilbert': 'Fine-tuning DistilBERT',
             'embeddings_finbert_lightgbm': 'Embeddings FinBERT + LightGBM',
             'marche_seul': 'Marché seul'}


@st.cache_data
def charger():
    lire = lambda f: pd.read_csv(os.path.join(DONNEES, f))
    metrics, bt, btq, ft = lire('metrics.csv'), lire('backtest.csv'), lire('backtest_quotidien.csv'), lire('finetuning_metrics.csv')
    for d in (metrics, bt, btq):
        d['combinaison'] = d['features'].map(NOMS)
    btq['date'] = pd.to_datetime(btq['date'])
    ft['approche'] = ft['approche'].map(APPROCHES)
    ft['trimestre'] = pd.PeriodIndex(ft['pli'], freq='Q').strftime('%Y T%q')
    return metrics, bt, btq, ft


@st.cache_resource
def charger_modele():
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    tok = AutoTokenizer.from_pretrained(MODELE)
    mod = AutoModelForSequenceClassification.from_pretrained(MODELE).eval()
    return tok, mod


metrics, bt, btq, ft = charger()

# Menu
st.sidebar.title('Sentiment financier et rendements')
page = st.sidebar.radio('Page', ['Résultats', 'Fine-tuning', 'Démo'])
st.sidebar.caption('24 actions, 79 678 titres, 2021-2023')

# Page 1 : résultats
if page == 'Résultats':
    st.title('Le texte améliore-t-il la prédiction ?')
    st.write("Marché seul comparé à marché + titres de presse encodés (FinBERT, MiniLM).")

    mod = st.selectbox('Modèle', list(MODELES), format_func=MODELES.get)
    m = metrics[metrics['modele'] == mod].copy()
    ref = float(m.loc[m['features'] == 'marche_seul', 'auc_mean'].iloc[0])
    meilleur = m[m['features'] != 'marche_seul'].sort_values('auc_mean', ascending=False).iloc[0]

    c1, c2, c3 = st.columns(3)
    c1.metric('AUC marché seul', f"{ref:.3f}")
    c2.metric('Meilleure AUC avec texte', f"{meilleur['auc_mean']:.3f}", f"{meilleur['auc_mean'] - ref:+.3f}")
    c3.metric('Hasard', '0.500')

    ordre = [NOMS[k] for k in NOMS]
    m['couleur'] = m['features'].eq('marche_seul').map({True: 'Marché seul', False: 'Avec texte'})
    barres = alt.Chart(m).mark_bar(clip=True).encode(
        y=alt.Y('combinaison:N', sort=ordre, title=None, axis=alt.Axis(labelLimit=260)),
        x=alt.X('auc_mean:Q', title='AUC moyenne (8 trimestres)', scale=alt.Scale(domain=[0.45, 0.55])),
        color=alt.Color('couleur:N', title=None, scale=alt.Scale(domain=['Marché seul', 'Avec texte'], range=['#2b6cb0', '#e07b39']),
                        legend=alt.Legend(orient='bottom')),
        tooltip=[alt.Tooltip('combinaison:N', title='Combinaison'), alt.Tooltip('auc_mean:Q', title='AUC', format='.4f'),
                 alt.Tooltip('auc_std:Q', title='Écart-type', format='.4f'),
                 alt.Tooltip('gain_auc_vs_marche:Q', title='Gain vs marché', format='+.4f')])
    hasard = alt.Chart(pd.DataFrame({'x': [0.5]})).mark_rule(strokeDash=[4, 4], color='grey').encode(x='x:Q')
    st.altair_chart((barres + hasard).properties(height=320), width='stretch')
    st.caption("Pointillés : 0,5 = hasard.")

    st.subheader('Backtest long/short')
    st.write("Achat des 6 meilleures actions, vente des 6 moins bonnes, frais de 10 points de base.")
    c1, c2 = st.columns([1, 2])
    rebal = c1.radio('Rebalancement', [1, 5], format_func=lambda r: 'Quotidien' if r == 1 else 'Hebdomadaire')
    choix = c2.multiselect('Combinaisons', ordre, default=['Marché seul', NOMS[meilleur['features']]])
    q = btq[(btq['modele'] == mod) & (btq['rebalancement_jours'] == rebal) & (btq['combinaison'].isin(choix))].copy()
    q = q.sort_values('date')
    q['Capital net'] = q.groupby('combinaison')['net'].transform(lambda r: (1 + r).cumprod())
    courbe = alt.Chart(q).mark_line().encode(
        x=alt.X('date:T', title=None), y=alt.Y('Capital net:Q', title='Capital (départ = 1), net de frais'),
        color=alt.Color('combinaison:N', title=None, legend=alt.Legend(orient='bottom')))
    st.altair_chart(courbe.properties(height=320), width='stretch')

    t = bt[(bt['modele'] == mod) & (bt['rebalancement_jours'] == rebal) & (bt['combinaison'].isin(choix))]
    t = t[['combinaison', 'rendement_brut_annualise', 'rendement_annualise', 'sharpe', 'drawdown_max', 'turnover_moyen']]
    t.columns = ['Combinaison', 'Rendement brut / an', 'Rendement net / an', 'Sharpe', 'Drawdown max', 'Turnover moyen']
    st.dataframe(t.style.format({'Rendement brut / an': '{:+.1%}', 'Rendement net / an': '{:+.1%}', 'Sharpe': '{:.2f}',
                                 'Drawdown max': '{:.1%}', 'Turnover moyen': '{:.2f}'}), hide_index=True, width='stretch')
    st.info("Le texte ne fait pas mieux que le marché seul, et les frais rendent toutes les stratégies perdantes.")

# Page 2 : fine-tuning
elif page == 'Fine-tuning':
    st.title('Fine-tuning de DistilBERT')
    st.write("DistilBERT entraîné directement sur les titres, avec la même validation.")

    moy = ft.groupby('approche')['auc'].agg(['mean', 'std'])
    c1, c2, c3 = st.columns(3)
    for col, nom in zip((c1, c2, c3), APPROCHES.values()):
        col.metric(nom, f"{moy.loc[nom, 'mean']:.3f}", help=f"écart-type entre trimestres : {moy.loc[nom, 'std']:.3f}")

    ligne = alt.Chart(ft).mark_line(point=True).encode(
        x=alt.X('trimestre:N', title='Trimestre de test', axis=alt.Axis(labelAngle=0)),
        y=alt.Y('auc:Q', title='AUC', scale=alt.Scale(domain=[0.46, 0.57])),
        color=alt.Color('approche:N', title=None, legend=alt.Legend(orient='bottom', labelLimit=300),
                        scale=alt.Scale(domain=list(APPROCHES.values()), range=['#e07b39', '#38a169', '#2b6cb0'])),
        tooltip=[alt.Tooltip('approche:N', title='Approche'), alt.Tooltip('trimestre:N', title='Trimestre'),
                 alt.Tooltip('auc:Q', title='AUC', format='.3f')])
    hasard = alt.Chart(pd.DataFrame({'y': [0.5]})).mark_rule(strokeDash=[4, 4], color='grey').encode(y='y:Q')
    st.altair_chart((ligne + hasard).properties(height=360), width='stretch')
    st.info("Le fine-tuning fait à peine mieux que les embeddings gelés et reste sous le marché seul.")

# Page 3 : démo
else:
    st.title('Démo')
    st.write("Probabilité de hausse le lendemain, donnée par le DistilBERT entraîné.")

    if not os.path.isdir(MODELE):
        st.error("Dossier `modele_final` introuvable à côté de `app.py`.")
        st.stop()

    exemples = ['Intel wins record contract with Apple', 'Intel shares plunge after weak guidance',
                'Coca-Cola announces quarterly dividend', 'Boeing faces new safety investigation']
    ex = st.selectbox('Exemple', exemples)
    titre = st.text_input('Titre de presse (en anglais)', ex)

    if titre.strip():
        import torch
        tok, mod = charger_modele()
        with torch.no_grad():
            enc = tok([titre], truncation=True, max_length=48, return_tensors='pt')
            p = float(torch.softmax(mod(**enc).logits, 1)[0, 1])
        c1, c2 = st.columns([1, 2])
        c1.metric('Probabilité de hausse', f"{p:.1%}")
        c2.write('Proche du hasard' if abs(p - 0.5) < 0.05 else ('Plutôt hausse' if p > 0.5 else 'Plutôt baisse'))
        c2.progress(p)

    st.caption("La probabilité reste proche de 50 % : le modèle prédit à peine mieux que le hasard (AUC 0,508).")
