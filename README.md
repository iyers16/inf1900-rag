# Assistant Virtuel INF1900 (RAG)

Ce projet est une preuve de concept (PoC) pour un assistant pédagogique virtuel. Il utilise une architecture **RAG (Retrieval Augmented Generation)** pour ingérer tout le contenu du site web du cours INF1900 et répondre aux questions des étudiants en temps réel.

*Évidemment il y a de l'optimisation à faire...*

## Prérequis

- Python 3.9+
- Une clé API Google (Gemini)
  - *Note : Gemini Pro est gratuite pour les étudiants.*
  - Si vous utilisez un autre LLM, suffit de changer les libs un peu dans langchain pour GPT ou quoi que ce soit c'est tout.

## Installation (30 secondes)

1. **Cloner le repo et installer les dépendances :**
```bash
python3 -m venv env
source env/bin/activate
pip install -r requirements.txt
```

2. **Configurer la clé API :**
```bash
export GOOGLE_API_KEY=votre_cle_api_ici
```



## Utilisation

### Étape 1 : Ingestion

Le script suivant va crawler le site web `cours.polymtl.ca/inf1900` et créer une base de données vectorielle locale (`./inf1900_db`).

```bash
python3 ingest.py
```

*Attendez de voir le message "🎉 Success! Database saved to ./inf1900_db".*

### Étape 2 : Démarrage

Démarrez l'interface web :

```bash
streamlit run app.py
```

## ⚙️ Stack Technique

* **LangChain** : Orchestration du pipeline RAG
* **ChromaDB** : Base de données vectorielle locale
* **Gemini Flash Latest** : Modèle LLM
* **Streamlit** : Interface utilisateur interactive