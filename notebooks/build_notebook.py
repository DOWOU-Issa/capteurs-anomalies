"""Construit et exécute notebooks/analyse.ipynb (python notebooks/build_notebook.py)."""
import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor
from pathlib import Path

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = []

cells.append(md("""# Détection d'anomalies sur une pompe industrielle

**Objectif.** Repérer à temps les pannes d'une pompe à partir de 4 capteurs (température, vibration, pression, courant), sans déclencher de fausses alertes en continu.

**Données.** Toutes **simulées** : une pompe qui tourne plus en journée que la nuit, une mesure toutes les 5 minutes pendant 30 jours. J'y insère 9 incidents de 4 types à des moments connus, ce qui permet de dire honnêtement ce que le détecteur trouve ou rate. La première semaine est saine (mise en service) : c'est la seule que le modèle voit à l'entraînement.

**Démarche.**
1. Regarder les données et pourquoi un simple seuil fixe ne suffit pas.
2. Comparer ce qu'on mesure à ce qui est *normal à cette heure-là*.
3. Transformer l'écart en score d'anomalie et fixer un seuil sans regarder les pannes.
4. Évaluer par incident, sur deux jeux, puis sur cinq autres simulations."""))

cells.append(code("""import sys, json
from pathlib import Path
sys.path.insert(0, str(Path('..').resolve()))
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from capteurs.simulate import simulate, train_slice, CHANNELS, SAMPLES_PER_DAY, TRAIN_DAYS, INCIDENTS
from capteurs.features import build_features, normal_profile, WINDOW
from capteurs.detector import AnomalyDetector
from capteurs.evaluate import evaluate, baseline_alerts

plt.rcParams.update({'figure.dpi': 110, 'axes.spines.top': False, 'axes.spines.right': False, 'font.size': 9})
LABELS = {'temperature_c': 'Température (°C)', 'vibration_mm_s': 'Vibration (mm/s)',
          'pressure_bar': 'Pression (bar)', 'current_a': 'Courant (A)'}
COLORS = {'surchauffe': '#d1495b', 'usure_roulement': '#edae49', 'pic_pression': '#00798c',
          'capteur_bloque': '#6c5b7b', 'fuite': '#2e86ab'}

df, events = simulate()
df['timestamp'] = pd.to_datetime(df['timestamp'])
print(f"{len(df):,} mesures sur {len(df)//SAMPLES_PER_DAY} jours ; {len(events)} incidents insérés")
events[['event_id', 'type', 'start', 'end']]""".replace(",", ",")))

cells.append(md("""## 1. Les données

Trois jours sains. La machine tourne à environ 80 % de sa charge de 6 h à 22 h, et à 35 % la nuit. **Tous les capteurs suivent ce cycle** : une température de 66 °C est normale à 15 h, et serait étrange à 3 h du matin."""))

cells.append(code("""fig, axes = plt.subplots(4, 1, figsize=(10, 7), sharex=True)
w = df.iloc[:3 * SAMPLES_PER_DAY]
for ax, c in zip(axes, CHANNELS):
    ax.plot(w.timestamp, w[c], lw=0.8, color='#1f3a5f'); ax.set_ylabel(LABELS[c])
fig.suptitle('Trois jours de fonctionnement normal'); fig.tight_layout(); plt.show()"""))

cells.append(md("""Maintenant le mois complet, avec les incidents en couleur. Les pannes **progressives** (usure d'un roulement, fuite) commencent sans que rien ne dépasse, ce qui les rend difficiles à voir tôt."""))

cells.append(code("""fig, axes = plt.subplots(4, 1, figsize=(11, 8), sharex=True)
for ax, c in zip(axes, CHANNELS):
    ax.plot(df.timestamp, df[c], lw=0.5, color='#1f3a5f'); ax.set_ylabel(LABELS[c])
    for _, e in events.iterrows():
        ax.axvspan(pd.Timestamp(e.start), pd.Timestamp(e.end), color=COLORS[e['type']], alpha=0.35, lw=0)
    ax.axvline(df.timestamp[TRAIN_DAYS * SAMPLES_PER_DAY], color='k', ls='--', lw=0.8)
axes[0].legend(handles=[Patch(color=v, alpha=.5, label=k) for k, v in COLORS.items()], ncol=5, fontsize=7, loc='upper left')
axes[0].set_title("Un mois de mesures ; pointillé = fin de la période d'apprentissage (7 jours sains)")
fig.tight_layout(); plt.show()"""))

cells.append(md("""## 2. Première idée : un seuil fixe par capteur

C'est ce que ferait un site sans outil : on regarde la moyenne et la dispersion de chaque capteur en période saine, et on alerte quand une mesure s'en éloigne de plus de 3 écarts-types, trois fois de suite. C'est ma **référence** de comparaison."""))

cells.append(code("""ref = evaluate(df, events, baseline_alerts(df.assign(timestamp=df.timestamp.astype(str))))
print(f"Référence : {ref['events_detected']}/{ref['events_total']} incidents trouvés, {ref['false_alert_episodes']} fausses alertes")
pd.DataFrame(ref['details'])[['type', 'detected', 'delay_min']]"""))

cells.append(md("""Elle manque les deux **capteurs bloqués** : un capteur figé reste dans la plage habituelle, donc aucun seuil ne se déclenche. Elle repère l'usure du roulement tard (entre 2 h 25 et 4 h 25 après le début) parce que la plage de normalité est large : le cycle jour/nuit étale les valeurs saines."""))

cells.append(md("""## 3. Comparer à ce qui est normal *à cette heure-là*

Au lieu de comparer une mesure à la moyenne globale, je la compare à la **moyenne de la même demi-heure** pendant la semaine saine. L'écart restant est du bruit tant que tout va bien, et il devient grand quand quelque chose change."""))

cells.append(code("""train = train_slice(df.assign(timestamp=df.timestamp.astype(str)))
profile = normal_profile(train)
day = df.iloc[10 * SAMPLES_PER_DAY: 11 * SAMPLES_PER_DAY]  # jour avant l'incident 1
exp = profile.loc[((day.timestamp.dt.hour * 2) + day.timestamp.dt.minute // 30).values].to_numpy()
fig, axes = plt.subplots(1, 2, figsize=(10, 3.2))
for ax, (j, c) in zip(axes, [(0, 'temperature_c'), (1, 'vibration_mm_s')]):
    ax.plot(day.timestamp, day[c], lw=0.8, label='mesuré'); ax.plot(day.timestamp, exp[:, CHANNELS.index(c)], lw=1.5, color='k', label='normal attendu')
    ax.set_title(LABELS[c]); ax.legend(fontsize=7); ax.tick_params(axis='x', rotation=30)
fig.tight_layout(); plt.show()"""))

cells.append(md("""Pour chaque capteur, trois variables calculées sur la dernière heure (12 mesures) :
- l'**écart** de la mesure au normal attendu ;
- la **moyenne** de cet écart (voir une dérive lente) ;
- l'**écart-type** de la mesure brute (un capteur bloqué a un écart-type nul, ce qui est très anormal)."""))

cells.append(md("""## 4. Score d'anomalie et seuil

Le score d'une mesure est **le plus grand écart normalisé** parmi les 12 variables : « de combien d'écarts-types la variable la plus bizarre s'éloigne-t-elle de son comportement sain ? ». C'est lisible par un technicien, et ça dit *quelle* variable pose problème.

Le **seuil** est fixé sur la période saine uniquement : 99,9 % des mesures saines restent en dessous. Une **alerte** exige 3 mesures anormales de suite (15 minutes), pour ignorer les pics isolés de bruit."""))

cells.append(code("""det = AnomalyDetector.fit(train_slice(df.assign(timestamp=df.timestamp.astype(str))), 'zscore')
dfs = df.assign(timestamp=df.timestamp.astype(str))
pred = det.predict(dfs)
print(f"Seuil du score : {det.threshold:.2f}")
fig, ax = plt.subplots(figsize=(11, 3.4))
ax.plot(df.timestamp, pred.score, lw=0.5, color='#1f3a5f'); ax.axhline(det.threshold, color='r', lw=1, label='seuil')
for _, e in events.iterrows():
    ax.axvspan(pd.Timestamp(e.start), pd.Timestamp(e.end), color=COLORS[e['type']], alpha=0.35, lw=0)
ax.set_yscale('log'); ax.set_ylabel("score d'anomalie (échelle log)"); ax.legend(); fig.tight_layout(); plt.show()"""))

cells.append(md("""## 5. Résultats

Un incident est **trouvé** si au moins une alerte tombe pendant sa durée. Une **fausse alerte** est une alerte hors de tout incident (avec 1 heure de tolérance après la fin, parce que les variables regardent 1 heure en arrière)."""))

cells.append(code("""res = evaluate(dfs, events, pred['alert'].to_numpy())
print(f"{res['events_detected']}/{res['events_total']} incidents trouvés | "
      f"{res['false_alert_episodes']} fausse(s) alerte(s) en 23 jours ({res['false_alerts_per_day']}/jour) | "
      f"délai médian : {res['median_delay_min']:.0f} min")
pd.DataFrame(res['details'])[['type', 'start', 'detected', 'delay_min']]"""))

cells.append(md("""Le **délai** est le temps entre le début de l'incident et la première alerte : 10 minutes pour un pic de pression, 40 à 60 minutes pour une surchauffe, 55 à 95 minutes pour les pannes progressives (usure, fuite). Il ne peut pas descendre beaucoup plus bas : il faut 3 mesures anormales de suite, et les variables moyennent la dernière heure. Pour comparer, la référence met 2 h 25 à 4 h 25 sur l'usure du roulement. **Attention** : ce bon résultat sur les pannes progressives tient en partie à un bruit simulé propre et stable ; avec de vrais capteurs, plus bruités, les dérives lentes seraient détectées plus tard."""))

cells.append(code("""fig, ax = plt.subplots(figsize=(9, 3))
d = pd.DataFrame(res['details']); d['delay_h'] = d.delay_min.fillna(0) / 60
ax.barh([f"{r.event_id} {r['type']}" for _, r in d.iterrows()][::-1], d.delay_h[::-1], color=[COLORS[t] for t in d['type']][::-1])
ax.set_xlabel("délai avant la première alerte (heures)"); fig.tight_layout(); plt.show()"""))

cells.append(md("""## 6. Ce que j'ai essayé d'abord (et qui a moins bien marché)

Mon premier essai était un **Isolation Forest** (algorithme classique de détection d'anomalies) sur les mesures brutes, sans tenir compte de l'heure : il ne trouvait que **4 incidents sur 9**, moins que la simple référence. Le cycle jour/nuit mélangeait le normal et l'anormal. En passant aux écarts au normal horaire, il est monté à 7/9, mais avec plus de fausses alertes. Avec la règle de seuil à 99,9 %, il retombe à 5/9, alors que le score simple « plus grand écart » trouve 9/9. Les trois approches, avec le même seuil et la même règle d'alerte :"""))

cells.append(code("""m = json.load(open('../models/metrics.json'))
rows = []
for jeu in ('developpement', 'validation'):
    for name, r in m[jeu].items():
        rows.append({'jeu': jeu, 'méthode': name, 'incidents trouvés': f"{r['events_detected']}/{r['events_total']}",
                     'fausses alertes/jour': r['false_alerts_per_day'], 'délai médian (min)': r['median_delay_min']})
pd.DataFrame(rows)"""))

cells.append(md("""**Précaution importante.** J'ai conçu les variables et choisi le détecteur en regardant le jeu « développement » (graine 42). Pour ne pas me juger sur les données qui m'ont servi à régler, le jeu « validation » est une autre simulation (autre bruit, incidents décalés de 7 h 15) évaluée avec le **même modèle, sans réglage**. Et 5 simulations de plus ci-dessous."""))

cells.append(code("""rob = pd.DataFrame([{'graine': x['params']['seed'], 'décalage (h)': x['params']['shift_h'],
                     'incidents trouvés': f"{x['zscore_ecarts']['events_detected']}/{x['zscore_ecarts']['events_total']}",
                     'fausses alertes/jour': x['zscore_ecarts']['false_alerts_per_day'],
                     'délai médian (min)': x['zscore_ecarts']['median_delay_min']} for x in m['robustesse']])
print(f"Fausses alertes par jour : de {rob['fausses alertes/jour'].min()} à {rob['fausses alertes/jour'].max()}")
rob"""))

cells.append(md("""## 7. Limites (à lire avant de croire ces chiffres)

- **Données simulées.** Le bruit est gaussien et les pannes sont propres. Des vraies mesures ont des trous, des capteurs qui dérivent, des changements de régime (arrêts, maintenance, saisons) que ce modèle ne connaît pas.
- **Un seul régime de fonctionnement.** Il suppose le même cycle jour/nuit tous les jours. Un week-end ou un arrêt planifié serait signalé comme anormal sans un profil par type de jour.
- **Fausses alertes non nulles** : de l'ordre de 0,04 à 0,26 par jour ici. Sur de vraies données il faudrait régler le seuil avec les équipes de maintenance (coût d'une fausse alerte contre coût d'une panne ratée).
- **Délai.** Une alerte exige 3 mesures de suite et des variables sur 1 heure : on ne détecte pas à la minute près.
- **Pas de diagnostic.** Le détecteur dit *quelle* grandeur s'éloigne du normal, pas la cause réelle de la panne.

**Pistes** : profil par jour de semaine, mise à jour du profil au fil du temps, données réelles d'un équipement, détection de dérive lente avec une méthode dédiée (CUSUM)."""))

nb = nbf.v4.new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
ExecutePreprocessor(timeout=300, kernel_name="python3").preprocess(nb, {"metadata": {"path": str(Path(__file__).parent)}})
nbf.write(nb, Path(__file__).parent / "analyse.ipynb")
print("notebook exécuté :", len(cells), "cellules")
