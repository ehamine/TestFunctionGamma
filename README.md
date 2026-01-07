# RestoFlow MVP - FunctionGemma POC

MVP pour valider l'utilisation de FunctionGemma + Ollama pour le function calling en langage naturel dans un contexte de gestion de restaurant.

## Objectifs

- **Précision:** >75% sur le dataset de test
- **Latence:** <500ms (P95)
- **Multilingue:** Support FR/AR/EN
- **6 fonctions restaurant** opérationnelles

## Installation

```bash
# 1. Créer l'environnement virtuel
python3 -m venv venv
source venv/bin/activate  # Linux/Mac
# ou: venv\Scripts\activate  # Windows

# 2. Installer les dépendances
pip install -r requirements.txt

# 3. Vérifier Ollama et FunctionGemma
ollama list  # Doit afficher functiongemma

# 4. Initialiser la base de données
python scripts/setup_database.py --verify
```

## Structure du projet

```
TestFunctionGamma/
├── README.md
├── requirements.txt
├── .env
├── data/
│   ├── mock_db.sqlite          # Base SQLite
│   └── test_dataset.json       # 100 cas de test
├── src/
│   ├── __init__.py
│   ├── agent.py                # Agent controller principal
│   ├── functions.py            # 6 fonctions restaurant
│   ├── database.py             # Couche accès données
│   ├── models.py               # Modèles Pydantic
│   └── utils.py                # Utilitaires
├── tests/
│   ├── test_database.py        # Tests couche DB
│   └── test_functions.py       # Tests fonctions
├── scripts/
│   ├── setup_database.py       # Init DB
│   └── run_tests.py            # Exécution tests
└── results/                    # Résultats de benchmark
```

## Utilisation

### CLI Interactive

```bash
source venv/bin/activate
python -m src.agent
```

Exemples de commandes:
- "Ajoute 2 pizzas margherita à la table 5"
- "C'est quoi le statut de la table 7?"
- "Quels desserts sont disponibles?"
- "Il reste combien de mozzarella?"

### Exécuter les tests

```bash
# Tests unitaires
python -m pytest tests/ -v

# Tests sur le dataset complet
python scripts/run_tests.py --verbose

# Tests limités à une catégorie
python scripts/run_tests.py --category simple_command --limit 10
```

## Fonctions disponibles

| Fonction | Description |
|----------|-------------|
| `add_order` | Ajoute une commande pour une table |
| `check_table_status` | Vérifie le statut d'une table |
| `get_menu_item` | Récupère les infos du menu |
| `check_inventory` | Vérifie le stock d'ingrédients |
| `send_to_kitchen` | Envoie une commande en cuisine |
| `update_table_status` | Met à jour le statut d'une table |

## Dataset de test

100 requêtes réparties en 5 catégories:
- **Commandes simples** (30): Ajout de commandes basiques
- **Multi-intentions** (25): Requêtes avec 2-3 intentions
- **Requêtes info** (20): Questions sur menu, tables, stock
- **Cas limites** (15): Ambiguïtés, erreurs, edge cases
- **Conversationnelles** (10): Contexte et références

Langues testées: Français, Arabe dialectal (darija), Anglais, Mixte

## Configuration

Variables d'environnement (`.env`):

```
OLLAMA_HOST=http://localhost:11434
MODEL_NAME=functiongemma
LOG_LEVEL=INFO
DATABASE_PATH=data/mock_db.sqlite
```

## Critères de succès

- [x] 6 fonctions opérationnelles
- [ ] Accuracy >75% sur dataset
- [ ] Latence P95 <500ms
- [ ] Support FR + 1 autre langue

## Licence

EMSYDEV Morocco - 2026
