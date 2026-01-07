# Spécifications Techniques - MVP RestoFlow avec FunctionGemma

**Version:** 1.0  
**Date:** 07 Janvier 2026  
**Auteur:** EMSYDEV Morocco  
**Objectif:** Valider l'utilisation de FunctionGemma + Ollama pour le function calling en langage naturel dans RestoFlow

---

## 1. CONTEXTE & OBJECTIFS

### 1.1 Contexte
- Tester FunctionGemma comme alternative aux modèles génériques pour le function calling
- Valider l'approche locale (pas de vendor lock-in) pour RestoFlow
- Évaluer la précision du modèle sur des cas d'usage restaurant réels
- Préparer l'architecture pour le fine-tuning ultérieur

### 1.2 Objectifs mesurables
- **Précision baseline:** Atteindre >70% de succès sur les commandes simples
- **Latence:** <500ms pour l'inférence + exécution des fonctions
- **Multilingue:** Supporter français, arabe dialectal, et anglais
- **Parallélisation:** Gérer 2-3 intentions simultanées dans une requête
- **Robustesse:** Gérer les erreurs et les cas ambigus gracieusement

---

## 2. ARCHITECTURE TECHNIQUE

### 2.1 Stack technologique

```
┌─────────────────────────────────────────────┐
│         Interface Utilisateur CLI           │
│         (Phase MVP - Python CLI)            │
└─────────────────┬───────────────────────────┘
                  │
                  ▼
┌─────────────────────────────────────────────┐
│      Agent Controller (Python)              │
│  - Gestion conversation                     │
│  - Context management                       │
│  - Error handling                           │
└─────────────────┬───────────────────────────┘
                  │
                  ▼
┌─────────────────────────────────────────────┐
│      FunctionGemma via Ollama               │
│  - Model: functiongemma                     │
│  - API: http://localhost:11434              │
└─────────────────┬───────────────────────────┘
                  │
                  ▼
┌─────────────────────────────────────────────┐
│      Restaurant Functions Layer             │
│  - add_order()                              │
│  - check_table()                            │
│  - get_menu_item()                          │
│  - update_inventory()                       │
│  - send_to_kitchen()                        │
│  - get_table_status()                       │
└─────────────────────────────────────────────┘
                  │
                  ▼
┌─────────────────────────────────────────────┐
│      Mock Database (SQLite)                 │
│  - Tables: orders, menu, inventory, tables  │
└─────────────────────────────────────────────┘
```

### 2.2 Composants

#### A. Ollama + FunctionGemma
- **Version Ollama:** Latest stable
- **Modèle:** `functiongemma` (270M paramètres)
- **Endpoint:** Local HTTP API (`localhost:11434`)
- **Format:** OpenAI-compatible chat completion

#### B. Agent Controller
- **Langage:** Python 3.11+
- **Bibliothèques:**
  - `ollama` - Client Python pour Ollama
  - `rich` - Affichage CLI élégant
  - `pydantic` - Validation des schémas de fonctions
  - `sqlite3` - Base de données mock
  - `typing` - Type hints stricts

#### C. Restaurant Functions
- 6 fonctions de base couvrant les opérations essentielles
- Schémas JSON stricts avec types explicites
- Docstrings détaillées pour guider le modèle
- Validation des paramètres avec Pydantic

---

## 3. FONCTIONS RESTAURANT (MVP)

### 3.1 Catalogue des fonctions

#### F1: `add_order`
```python
def add_order(table_number: int, item_name: str, quantity: int, 
              special_instructions: str = "") -> dict:
    """
    Ajoute une commande pour une table spécifique.
    
    Args:
        table_number: Numéro de la table (1-20)
        item_name: Nom exact du plat (doit exister dans le menu)
        quantity: Quantité commandée (>0)
        special_instructions: Instructions spéciales (ex: "sans oignons")
        
    Returns:
        dict: {
            "success": bool,
            "order_id": str,
            "table_number": int,
            "item": str,
            "quantity": int,
            "total_price": float,
            "message": str
        }
    """
```

**Cas d'usage:**
- "Ajoute 2 pizzas margherita à la table 5"
- "Table 3 veut un tajine sans olives"
- "Commande pour table 12: 3 thés à la menthe"

#### F2: `check_table_status`
```python
def check_table_status(table_number: int) -> dict:
    """
    Vérifie le statut actuel d'une table.
    
    Args:
        table_number: Numéro de la table (1-20)
        
    Returns:
        dict: {
            "table_number": int,
            "status": str,  # "libre", "occupée", "à nettoyer"
            "current_orders": list,
            "total_bill": float,
            "seated_at": str,  # ISO timestamp
            "guest_count": int
        }
    """
```

**Cas d'usage:**
- "C'est quoi le statut de la table 7?"
- "La table 5 est libre?"
- "Combien de personnes à la table 10?"

#### F3: `get_menu_item`
```python
def get_menu_item(item_name: str = "", category: str = "") -> dict:
    """
    Récupère les informations d'un plat ou d'une catégorie du menu.
    
    Args:
        item_name: Nom du plat (optionnel si category fournie)
        category: Catégorie (entrées, plats, desserts, boissons)
        
    Returns:
        dict: {
            "items": list[{
                "name": str,
                "category": str,
                "price": float,
                "description": str,
                "available": bool,
                "preparation_time": int  # minutes
            }],
            "count": int
        }
    """
```

**Cas d'usage:**
- "C'est quoi le prix du tajine?"
- "Montre-moi les desserts disponibles"
- "Qu'est-ce qu'on a comme entrées?"

#### F4: `check_inventory`
```python
def check_inventory(ingredient_name: str = "", low_stock_only: bool = False) -> dict:
    """
    Vérifie le stock d'ingrédients.
    
    Args:
        ingredient_name: Nom de l'ingrédient (optionnel)
        low_stock_only: Si True, ne retourne que les stocks faibles
        
    Returns:
        dict: {
            "items": list[{
                "ingredient": str,
                "quantity": float,
                "unit": str,
                "minimum_threshold": float,
                "status": str,  # "ok", "low", "critical"
                "last_updated": str
            }],
            "low_stock_count": int
        }
    """
```

**Cas d'usage:**
- "Il reste combien de mozzarella?"
- "Quels ingrédients sont en rupture?"
- "Vérifie le stock de tomates"

#### F5: `send_to_kitchen`
```python
def send_to_kitchen(order_id: str, priority: str = "normal") -> dict:
    """
    Envoie une commande validée en cuisine.
    
    Args:
        order_id: ID de la commande
        priority: Priorité (normal, urgent, vip)
        
    Returns:
        dict: {
            "success": bool,
            "order_id": str,
            "kitchen_ticket_number": int,
            "estimated_time": int,  # minutes
            "status": str,
            "message": str
        }
    """
```

**Cas d'usage:**
- "Envoie la commande de la table 8 en cuisine"
- "Commande urgente pour la table VIP"
- "Valide et envoie la commande #ORDER_123"

#### F6: `update_table_status`
```python
def update_table_status(table_number: int, new_status: str, 
                        guest_count: int = 0) -> dict:
    """
    Met à jour le statut d'une table.
    
    Args:
        table_number: Numéro de la table (1-20)
        new_status: Nouveau statut (libre, occupée, réservée, à_nettoyer)
        guest_count: Nombre de clients (si occupée)
        
    Returns:
        dict: {
            "success": bool,
            "table_number": int,
            "old_status": str,
            "new_status": str,
            "guest_count": int,
            "message": str
        }
    """
```

**Cas d'usage:**
- "Marque la table 4 comme libre"
- "Table 6 occupée avec 4 personnes"
- "La table 12 est à nettoyer"

### 3.2 Matrice de couverture fonctionnelle

| Catégorie | Fonction | Priorité | Complexité |
|-----------|----------|----------|------------|
| Commande | add_order | P0 | Moyenne |
| Commande | send_to_kitchen | P0 | Faible |
| Info | check_table_status | P0 | Faible |
| Info | get_menu_item | P0 | Faible |
| Stock | check_inventory | P1 | Moyenne |
| Gestion | update_table_status | P1 | Faible |

---

## 4. DONNÉES DE TEST

### 4.1 Base de données mock (SQLite)

#### Schema SQL
```sql
-- Tables
CREATE TABLE tables (
    table_number INTEGER PRIMARY KEY,
    status TEXT CHECK(status IN ('libre', 'occupée', 'réservée', 'à_nettoyer')),
    guest_count INTEGER DEFAULT 0,
    seated_at TIMESTAMP,
    server_name TEXT
);

-- Menu
CREATE TABLE menu (
    item_id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL UNIQUE,
    category TEXT CHECK(category IN ('entrées', 'plats', 'desserts', 'boissons')),
    price REAL NOT NULL,
    description TEXT,
    available BOOLEAN DEFAULT 1,
    preparation_time INTEGER  -- minutes
);

-- Inventory
CREATE TABLE inventory (
    ingredient_id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL UNIQUE,
    quantity REAL NOT NULL,
    unit TEXT,
    minimum_threshold REAL,
    last_updated TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Orders
CREATE TABLE orders (
    order_id TEXT PRIMARY KEY,
    table_number INTEGER,
    item_name TEXT,
    quantity INTEGER,
    special_instructions TEXT,
    status TEXT CHECK(status IN ('pending', 'sent_to_kitchen', 'preparing', 'ready', 'served')),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    sent_to_kitchen_at TIMESTAMP,
    FOREIGN KEY (table_number) REFERENCES tables(table_number)
);
```

#### Données initiales

**Menu (15 items)**
```python
MOCK_MENU = [
    # Entrées
    ("Salade marocaine", "entrées", 35.0, "Tomates, concombres, poivrons", True, 10),
    ("Briouates", "entrées", 45.0, "Feuilles de brick farcies", True, 15),
    ("Harira", "entrées", 30.0, "Soupe traditionnelle", True, 5),
    
    # Plats
    ("Tajine poulet", "plats", 85.0, "Poulet citron confit olives", True, 45),
    ("Couscous royal", "plats", 120.0, "Viandes variées et légumes", True, 50),
    ("Pizza margherita", "plats", 65.0, "Tomate mozzarella basilic", True, 20),
    ("Brochettes mixtes", "plats", 95.0, "Kefta, poulet, agneau", True, 25),
    ("Pastilla", "plats", 110.0, "Poulet amandes cannelle", True, 40),
    
    # Desserts
    ("Cornes de gazelle", "desserts", 40.0, "Pâtisserie aux amandes", True, 5),
    ("Chebakia", "desserts", 35.0, "Pâtisserie au miel", True, 5),
    ("Salade de fruits", "desserts", 30.0, "Fruits frais de saison", True, 10),
    
    # Boissons
    ("Thé à la menthe", "boissons", 15.0, "Thé vert menthe fraîche", True, 5),
    ("Jus d'orange frais", "boissons", 25.0, "Pressé minute", True, 5),
    ("Café", "boissons", 12.0, "Espresso ou noss noss", True, 3),
    ("Avocado smoothie", "boissons", 35.0, "Avocat lait amandes", True, 5),
]
```

**Inventory (20 ingrédients)**
```python
MOCK_INVENTORY = [
    ("Tomates", 25.0, "kg", 5.0),
    ("Poulet", 15.0, "kg", 8.0),
    ("Mozzarella", 3.0, "kg", 5.0),  # Low stock
    ("Olives", 8.0, "kg", 2.0),
    ("Citrons confits", 12.0, "unités", 5.0),
    ("Menthe fraîche", 2.0, "bottes", 3.0),  # Low stock
    ("Thé vert", 1.5, "kg", 1.0),
    ("Farine", 45.0, "kg", 10.0),
    ("Amandes", 8.0, "kg", 3.0),
    ("Miel", 6.0, "litres", 2.0),
    # ... (compléter avec 10 autres)
]
```

**Tables (20 tables)**
```python
MOCK_TABLES = [
    # 5 tables libres
    (1, "libre", 0, None, None),
    (2, "libre", 0, None, None),
    (3, "libre", 0, None, None),
    (4, "libre", 0, None, None),
    (5, "libre", 0, None, None),
    
    # 10 tables occupées
    (6, "occupée", 2, "2026-01-07 12:30:00", "Ahmed"),
    (7, "occupée", 4, "2026-01-07 13:00:00", "Fatima"),
    (8, "occupée", 3, "2026-01-07 13:15:00", "Ahmed"),
    # ... (7 autres)
    
    # 3 tables à nettoyer
    (16, "à_nettoyer", 0, None, None),
    (17, "à_nettoyer", 0, None, None),
    (18, "à_nettoyer", 0, None, None),
    
    # 2 tables réservées
    (19, "réservée", 0, None, None),
    (20, "réservée", 0, None, None),
]
```

### 4.2 Dataset de test (100 requêtes)

**Catégories de tests:**

#### A. Commandes simples (30 tests)
```python
SIMPLE_COMMANDS = [
    # Français
    "Ajoute 2 pizzas margherita à la table 5",
    "Table 3 veut un tajine poulet",
    "Commande de 3 thés à la menthe pour la table 7",
    "La table 8 prend un couscous royal",
    
    # Arabe dialectal (romanisé)
    "zid jouj pizza l table khamsa",
    "table telta bghat tajine djaj",
    "Table setta bghat couscous",
    
    # Anglais
    "Add 2 margherita pizzas to table 5",
    "Table 3 wants a chicken tajine",
    
    # Avec instructions spéciales
    "Table 4: pizza margherita sans olives",
    "2 tajines pour table 6, un sans citron",
    "Table 9 veut un couscous végétarien",
    # ... (17 autres)
]
```

#### B. Requêtes multi-intentions (25 tests)
```python
MULTI_INTENT = [
    # 2 intentions
    "Ajoute 2 pizzas à la table 5 et vérifie le statut de la table 7",
    "C'est quoi le prix du tajine et il reste combien de poulet?",
    "Table 3 prend un couscous et envoie la commande en cuisine",
    
    # 3 intentions
    "Ajoute 2 pizzas table 5, vérifie le stock de mozzarella et envoie en cuisine",
    "Montre-moi les desserts, vérifie table 8 et marque table 4 comme libre",
    "Commande de 3 thés table 6, vérifie si la table 10 est libre et check le stock de menthe",
    # ... (19 autres)
]
```

#### C. Requêtes d'information (20 tests)
```python
INFO_QUERIES = [
    "C'est quoi le statut de la table 7?",
    "Montre-moi le menu complet",
    "Quels desserts sont disponibles?",
    "Il reste combien de mozzarella?",
    "La table 5 est occupée ou libre?",
    "C'est quoi le prix du couscous royal?",
    "Liste-moi tous les plats disponibles",
    "Quels ingrédients sont en rupture de stock?",
    # ... (12 autres)
]
```

#### D. Cas limites et ambigus (15 tests)
```python
EDGE_CASES = [
    # Ambiguïté
    "Table 5 veut du poulet",  # Lequel? tajine ou brochettes?
    "Ajoute un tajine",  # Quelle table?
    "Vérifie le stock",  # De quoi?
    
    # Erreurs potentielles
    "Ajoute 5 pizzas Hawaii à la table 3",  # Pizza n'existe pas
    "Table 100 prend un couscous",  # Table n'existe pas
    "Commande de -2 thés",  # Quantité invalide
    
    # Formulations naturelles complexes
    "Je pense que la table 7 aimerait peut-être commander un tajine ou un couscous",
    "Est-ce qu'on pourrait éventuellement ajouter genre 2 ou 3 pizzas à la table 5?",
    
    # Multilangue mixte
    "Table 5 bghat pizza margherita sans olives please",
    "Zid 2 chicken tajine table seven",
    # ... (5 autres)
]
```

#### E. Requêtes conversationnelles (10 tests)
```python
CONVERSATIONAL = [
    # Contexte implicite
    "Oui, fais-le",  # Nécessite contexte de la conversation précédente
    "Et pour la table d'à côté?",
    "Pareil pour eux",
    
    # Corrections
    "Non, je voulais dire table 8, pas 7",
    "Change ça en 3 pizzas au lieu de 2",
    
    # Confirmations
    "C'est bon, valide",
    "OK, envoie",
    # ... (3 autres)
]
```

---

## 5. MÉTRIQUES D'ÉVALUATION

### 5.1 Métriques primaires

#### A. Précision (Accuracy)
```
Accuracy = (Succès corrects) / (Total requêtes) × 100
```

**Niveaux de succès:**
- **Succès complet:** Toutes les fonctions appelées correctement avec bons paramètres
- **Succès partiel:** ≥50% des intentions traitées correctement
- **Échec:** <50% correct ou erreur critique

**Objectifs:**
- Commandes simples: **>80%**
- Multi-intentions: **>70%**
- Information: **>85%**
- Cas limites: **>60%**
- **Global: >75%**

#### B. Latence
```python
LATENCY_METRICS = {
    "inference_time": "Temps FunctionGemma (ms)",
    "function_execution_time": "Temps exécution fonctions (ms)",
    "total_response_time": "Temps total (ms)",
}
```

**Objectifs:**
- Inference: <200ms
- Exécution: <100ms
- Total: **<500ms (P95)**

#### C. Token efficiency
```python
TOKEN_METRICS = {
    "prompt_tokens": "Tokens en input",
    "completion_tokens": "Tokens en output",
    "total_tokens": "Total par requête",
}
```

**Objectif:** <1000 tokens/requête en moyenne

### 5.2 Métriques secondaires

#### A. Qualité du function calling
- **Fonction correcte:** La bonne fonction est appelée
- **Paramètres corrects:** Tous les paramètres sont exacts
- **Types respectés:** Les types Python sont respectés
- **Parallélisation:** Multi-appels gérés correctement

#### B. Gestion d'erreurs
- **Graceful degradation:** Erreurs gérées proprement
- **Messages clairs:** Retours compréhensibles pour l'utilisateur
- **Recovery:** Capacité à se rattraper après une erreur

#### C. Multilingue
- Français: **>80%**
- Arabe dialectal: **>60%** (baseline plus basse acceptable)
- Anglais: **>75%**
- Mixte: **>65%**

---

## 6. PROTOCOLE DE TEST

### 6.1 Setup environnement

```bash
# 1. Installation Ollama
curl -fsSL https://ollama.com/install.sh | sh

# 2. Pull FunctionGemma
ollama pull functiongemma

# 3. Vérifier que le modèle tourne
ollama list

# 4. Setup projet Python
python -m venv venv
source venv/bin/activate  # ou venv\Scripts\activate sur Windows
pip install ollama rich pydantic sqlite3 pytest
```

### 6.2 Structure du projet

```
restoflow-functiongemma-mvp/
├── README.md
├── requirements.txt
├── .env
├── data/
│   ├── mock_db.sqlite
│   └── test_dataset.json
├── src/
│   ├── __init__.py
│   ├── agent.py              # Agent controller principal
│   ├── functions.py          # Les 6 fonctions restaurant
│   ├── database.py           # Couche d'accès données
│   ├── models.py             # Pydantic models pour validation
│   └── utils.py              # Helpers
├── tests/
│   ├── __init__.py
│   ├── test_functions.py     # Tests unitaires fonctions
│   ├── test_agent.py         # Tests intégration agent
│   └── test_dataset.py       # Tests sur dataset complet
├── scripts/
│   ├── setup_database.py     # Init DB avec données mock
│   ├── run_tests.py          # Script exécution tests
│   └── benchmark.py          # Script de benchmarking
├── notebooks/
│   └── analysis.ipynb        # Analyse des résultats
└── results/
    ├── test_results.json
    ├── metrics.json
    └── benchmark_report.md
```

### 6.3 Déroulement des tests

#### Phase 1: Tests unitaires (1 jour)
```bash
# Tester chaque fonction individuellement
pytest tests/test_functions.py -v

# Vérifier la DB mock
python scripts/setup_database.py --verify
```

#### Phase 2: Tests d'intégration (2 jours)
```bash
# Tester l'agent avec requêtes simples
pytest tests/test_agent.py::test_simple_commands -v

# Tester multi-intentions
pytest tests/test_agent.py::test_multi_intent -v

# Tester les cas limites
pytest tests/test_agent.py::test_edge_cases -v
```

#### Phase 3: Tests dataset complet (1 jour)
```bash
# Exécuter tous les 100 tests
python scripts/run_tests.py --dataset data/test_dataset.json --output results/

# Générer le rapport
python scripts/benchmark.py --input results/test_results.json
```

#### Phase 4: Analyse (1 jour)
- Ouvrir `notebooks/analysis.ipynb`
- Analyser les métriques
- Identifier les patterns d'échec
- Recommandations pour fine-tuning

### 6.4 Format des résultats

```json
{
  "test_id": "TEST_001",
  "category": "simple_command",
  "input": "Ajoute 2 pizzas margherita à la table 5",
  "language": "fr",
  "expected_functions": ["add_order"],
  "actual_functions": ["add_order"],
  "expected_params": {
    "table_number": 5,
    "item_name": "Pizza margherita",
    "quantity": 2
  },
  "actual_params": {
    "table_number": 5,
    "item_name": "Pizza margherita",
    "quantity": 2
  },
  "success": true,
  "success_type": "complete",
  "inference_time_ms": 145,
  "execution_time_ms": 23,
  "total_time_ms": 168,
  "tokens_used": 234,
  "errors": [],
  "notes": ""
}
```

---

## 7. CRITÈRES DE SUCCÈS MVP

### 7.1 Must-have (Bloquants)

✅ **M1:** Précision globale >75% sur le dataset
✅ **M2:** Latence P95 <500ms
✅ **M3:** Les 6 fonctions de base opérationnelles
✅ **M4:** Gestion basique des erreurs
✅ **M5:** Support français + 1 autre langue

### 7.2 Should-have (Importants)

🎯 **S1:** Précision >80% sur commandes simples
🎯 **S2:** Support des 3 langues (FR/AR/EN)
🎯 **S3:** Parallélisation de 2+ fonctions
🎯 **S4:** Logging détaillé pour debug
🎯 **S5:** Rapport d'analyse complet

### 7.3 Nice-to-have (Bonus)

⭐ **N1:** Interface CLI interactive avec Rich
⭐ **N2:** Context management (mémoire conversation)
⭐ **N3:** Suggestions intelligentes en cas d'ambiguïté
⭐ **N4:** Export des résultats en formats multiples
⭐ **N5:** Début de fine-tuning sur données custom

---

## 8. PROCHAINES ÉTAPES APRÈS MVP

### 8.1 Si succès (>75% accuracy)

1. **Fine-tuning FunctionGemma** (Semaine 2-3)
   - Collecter 500-1000 exemples réels Marchan Park
   - Fine-tuner avec Unsloth ou HF Transformers
   - Objectif: >85% accuracy

2. **Extension fonctionnelle** (Semaine 4)
   - Ajouter 10-15 fonctions supplémentaires
   - Paiements, réservations, analytics
   - Intégration Tool RAG pour sélection intelligente

3. **Interface utilisateur** (Semaine 5-6)
   - Web UI (React + Ollama backend)
   - Voice input (Whisper local)
   - Mobile app (React Native)

### 8.2 Si échec (<60% accuracy)

1. **Analyse approfondie**
   - Quels types de requêtes échouent?
   - Problèmes de compréhension ou d'exécution?
   - Limitations du modèle 270M?

2. **Alternatives à tester**
   - Essayer Qwen2.5 (7B) avec tool calling
   - Tester Llama 3.3 (70B) si hardware permet
   - Considérer architecture hybride (FunctionGemma + GPT-4 fallback)

3. **Optimisations**
   - Simplifier les schémas de fonctions
   - Ajouter des exemples few-shot dans les prompts
   - Réduire la complexité du langage naturel

---

## 9. RESSOURCES & RÉFÉRENCES

### 9.1 Documentation
- **Ollama:** https://ollama.com/library/functiongemma
- **FunctionGemma:** https://blog.google/technology/developers/functiongemma/
- **Hugging Face:** https://huggingface.co/google/functiongemma-2b

### 9.2 Outils de développement
- **Claude Code:** Pour le développement rapide du MVP
- **Cursor:** Alternative IDE avec AI
- **Jupyter:** Pour l'analyse des résultats

### 9.3 Datasets & benchmarks
- Mobile Actions Dataset (Google)
- Berkeley Function Calling Leaderboard
- Custom RestoFlow dataset (à créer)

---

## 10. PLANNING & ESTIMATION

### 10.1 Timeline (5 jours de développement)

**Jour 1:** Setup & Infrastructure
- Setup Ollama + FunctionGemma (1h)
- Structure du projet (1h)
- Database mock + données (2h)
- Tests unitaires fonctions (2h)
- **Livrables:** Projet initialisé, DB fonctionnelle

**Jour 2:** Agent Controller
- Implémentation agent principal (3h)
- Intégration Ollama (2h)
- Gestion du contexte basique (1h)
- **Livrables:** Agent fonctionnel pour commandes simples

**Jour 3:** Tests & Dataset
- Création dataset 100 tests (2h)
- Script de tests automatisés (2h)
- Premiers runs de tests (2h)
- **Livrables:** Dataset complet, premiers résultats

**Jour 4:** Optimisation & Debug
- Analyse des échecs (2h)
- Optimisation prompts/schémas (2h)
- Amélioration error handling (2h)
- **Livrables:** Accuracy améliorée, logs détaillés

**Jour 5:** Finalisation & Documentation
- Tests complets dataset (2h)
- Génération rapport (1h)
- Documentation & README (2h)
- Présentation résultats (1h)
- **Livrables:** MVP complet, rapport d'analyse

### 10.2 Effort estimation
- **Total:** 5 jours-homme
- **Avec Claude Code:** Potentiellement réductible à 3 jours
- **Risque buffer:** +1 jour pour imprévus

---

## 11. RISQUES & MITIGATION

| Risque | Impact | Probabilité | Mitigation |
|--------|--------|-------------|------------|
| FunctionGemma insuffisant (270M) | Élevé | Moyenne | Prévoir test avec Qwen2.5 (7B) |
| Ollama instable sur la machine | Moyen | Faible | Docker container comme fallback |
| Arabe dialectal mal supporté | Moyen | Élevée | Accepter baseline plus basse, fine-tune ultérieur |
| Dataset de test incomplet | Faible | Moyenne | Compléter avec cas réels Marchan Park |
| Latence trop élevée | Moyen | Faible | Optimiser avec quantization 4-bit |

---

## 12. DÉCISION GO/NO-GO

### Critères de validation (fin Jour 5)

**GO pour production:**
- ✅ Accuracy >75%
- ✅ Latence <500ms
- ✅ 0 crash sur dataset complet
- ✅ Support 2+ langues fonctionnel

**NO-GO (besoin d'itération):**
- ❌ Accuracy <60%
- ❌ Latence >1000ms
- ❌ Erreurs critiques fréquentes
- ❌ Support uniquement français

---

## ANNEXES

### A. Exemples de code

#### Agent Controller (sketch)
```python
from ollama import chat
from rich import print
from typing import List, Dict

class RestoFlowAgent:
    def __init__(self, model: str = "functiongemma"):
        self.model = model
        self.functions = self._load_functions()
        
    def process_query(self, user_input: str) -> Dict:
        """Traite une requête utilisateur"""
        messages = [{"role": "user", "content": user_input}]
        
        response = chat(
            model=self.model,
            messages=messages,
            tools=self.functions
        )
        
        results = []
        if response.message.tool_calls:
            for tool_call in response.message.tool_calls:
                result = self._execute_function(tool_call)
                results.append(result)
                
        return {
            "success": len(results) > 0,
            "results": results,
            "inference_time": response.total_duration
        }
```

### B. Configuration files

#### requirements.txt
```
ollama>=0.3.0
rich>=13.7.0
pydantic>=2.5.0
pytest>=7.4.0
jupyter>=1.0.0
pandas>=2.1.0
matplotlib>=3.8.0
```

#### .env
```
OLLAMA_HOST=http://localhost:11434
MODEL_NAME=functiongemma
LOG_LEVEL=INFO
DATABASE_PATH=data/mock_db.sqlite
```

---

**Version:** 1.0  
**Dernière mise à jour:** 07 Janvier 2026  
**Statut:** Draft pour validation

**Auteur:** EMSYDEV Morocco  
**Contact:** [votre email]  
**Projet:** RestoFlow MVP - FunctionGemma POC
