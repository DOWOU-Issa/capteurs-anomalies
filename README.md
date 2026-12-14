# Détection d'anomalies sur capteurs industriels

Un détecteur de pannes pour une pompe industrielle : il apprend à quoi ressemble le fonctionnement **normal** à chaque heure de la journée, puis signale quand les mesures s'en éloignent, en indiquant la grandeur en cause (température, vibration, pression ou courant).

> Projet de portfolio. Les données sont **entièrement simulées**, pour pouvoir dire précisément ce que le détecteur trouve et ce qu'il rate.

- **Tableau de bord** : ouvrir `dashboard/index.html` dans un navigateur (aucun serveur nécessaire).
- **Analyse complète** : `notebooks/analyse.ipynb` (déjà exécuté, lisible directement sur GitHub).
- **API** : `POST /detect` renvoie un score, un statut et la grandeur en cause pour chaque mesure.

## Résultats

Une pompe simulée sur 30 jours, une mesure toutes les 5 minutes, 9 incidents de 5 types (surchauffe, usure de roulement, pic de pression, capteur bloqué, fuite). La première semaine est saine : c'est la seule que le modèle voit. Le seuil est fixé sur cette semaine, **sans regarder les incidents**.

| Jeu | Méthode | Incidents trouvés | Fausses alertes par jour | Délai médian |
|---|---|---|---|---|
| Développement | **Détecteur final (écarts normalisés)** | **9/9** | 0,04 | 55 min |
| Développement | Isolation Forest | 5/9 | 0,04 | 150 min |
| Développement | Référence (seuil global par capteur) | 7/9 | 0 | 75 min |
| Validation (autre simulation) | **Détecteur final** | **9/9** | 0,17 | 65 min |
| Validation | Isolation Forest | 4/9 | 0 | 168 min |
| Validation | Référence | 7/9 | 0 | 125 min |

Sur 5 autres simulations (autres graines, incidents décalés) : 9 incidents sur 9 à chaque fois, 0,04 à 0,26 fausse alerte par jour, délai médian de 55 à 65 minutes.

**Comment lire ces chiffres.** J'ai conçu la méthode en regardant le jeu « développement ». Le jeu « validation » et les 5 simulations supplémentaires n'ont servi qu'à vérifier, sans réglage. Mon premier essai (Isolation Forest sur les mesures brutes) trouvait 4 incidents sur 9 : il est resté dans le tableau pour la comparaison.

## Comment ça marche

1. **Profil normal.** Moyenne de chaque capteur par demi-heure sur la semaine saine : la machine tourne plus en journée que la nuit, et tous les capteurs suivent ce cycle.
2. **Variables.** Pour chaque capteur, sur la dernière heure : l'écart au profil, la moyenne de cet écart, et l'écart-type de la mesure brute (un capteur bloqué a un écart-type nul).
3. **Score.** Le plus grand écart normalisé parmi ces 12 variables. Lisible par un technicien, et il dit *quelle* grandeur pose problème.
4. **Seuil.** 99,9 % des mesures de la semaine saine restent en dessous.
5. **Alerte.** Au moins 3 mesures anormales de suite (15 min), pour ignorer les pics isolés de bruit.

## Lancer le projet

Python 3.10 ou plus. Depuis la racine du projet :

```bash
pip install -r requirements.txt
python -m capteurs.train          # génère les données, entraîne, évalue (models/metrics.json)
python -m pytest                  # 19 tests
python dashboard/build_dashboard.py   # régénère le tableau de bord
python -m uvicorn api.main:app --reload   # API sur http://127.0.0.1:8000/docs
```

Sous Windows, remplacer `python` par `py` si besoin. Les données et le modèle entraîné sont déjà fournis : l'API et le tableau de bord fonctionnent sans réentraîner.

### Exemple d'appel

```bash
curl -X POST http://127.0.0.1:8000/detect -H "Content-Type: application/json" -d '{"readings": [
  {"timestamp": "2026-10-10T14:00:00", "temperature_c": 66.1, "vibration_mm_s": 3.2, "pressure_bar": 6.6, "current_a": 20.1}
]}'
```

Il faut au moins 12 mesures consécutives (une toutes les 5 minutes, triées, sans trou) pour obtenir des scores : les 11 premières servent d'échauffement. Un trou, un désordre ou une valeur manquante renvoie une erreur 422 claire.

## Structure

```
capteurs/    simulation, variables, détecteur, évaluation, entraînement
api/         API FastAPI (POST /detect, GET /health, GET /model)
tests/       19 tests (API et cœur du détecteur)
notebooks/   analyse.ipynb + son script de génération
dashboard/   tableau de bord autonome (index.html) et son générateur
data/        mesures et incidents simulés (CSV)
models/      détecteur entraîné et métriques
```

## Limites

- **Données simulées** : bruit gaussien propre et pannes nettes. De vraies mesures ont des trous, des dérives de capteurs et des changements de régime que ce modèle ne connaît pas.
- **Un seul régime** : même cycle jour/nuit tous les jours. Un week-end ou un arrêt planifié serait signalé comme anormal sans profil par type de jour.
- **Capteur bloqué** : détecté de justesse (score à peine au-dessus du seuil).
- **Fausses alertes non nulles** (jusqu'à environ 0,26 par jour ici) : sur de vraies données, le seuil se règle avec la maintenance selon le coût d'une fausse alerte contre celui d'une panne ratée.
- **Délai** : 3 mesures de suite et une fenêtre d'une heure empêchent de descendre sous 10 minutes.
- **Pas de diagnostic** : le détecteur indique quelle grandeur s'éloigne du normal, pas la cause réelle de la panne.

Pistes : profil par jour de semaine, mise à jour du profil au fil du temps, essai sur des données réelles d'un équipement, détection de dérive lente avec une méthode dédiée (CUSUM).
