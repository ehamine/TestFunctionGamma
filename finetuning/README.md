# Fine-tuning FunctionGemma pour RestoFlow

Ce dossier contient tout le nécessaire pour fine-tuner FunctionGemma sur des requêtes restaurant en français, arabe dialectal et anglais.

## Contenu

```
finetuning/
├── README.md                           # Ce fichier
├── generate_training_data.py           # Génère le dataset
├── train_data.json                     # 540 exemples d'entraînement
├── val_data.json                       # 60 exemples de validation
├── finetune_functiongemma.py           # Script de fine-tuning (local)
├── RestoFlow_FineTune_Colab.ipynb      # Notebook Colab (recommandé)
├── requirements_finetune.txt           # Dépendances
└── Modelfile.template                  # Template pour Ollama
```

## Dataset

**600 exemples** répartis comme suit:

| Fonction | Exemples |
|----------|----------|
| add_order | 200 |
| check_table_status | 100 |
| get_menu_item | 100 |
| check_inventory | 80 |
| update_table_status | 80 |
| send_to_kitchen | 40 |

**Langues:** Français (54%), Arabe dialectal (23%), Anglais (23%)

## Méthode recommandée: Google Colab

1. Ouvrez [Google Colab](https://colab.research.google.com)
2. Uploadez le notebook `RestoFlow_FineTune_Colab.ipynb`
3. Sélectionnez **GPU T4** (Runtime > Change runtime type)
4. Exécutez les cellules dans l'ordre
5. Uploadez `train_data.json` et `val_data.json` quand demandé
6. Attendez ~30 minutes pour l'entraînement
7. Téléchargez le fichier `.gguf` généré

## Utilisation avec Ollama

Après avoir téléchargé le fichier GGUF:

```bash
# 1. Copier le Modelfile
cp Modelfile.template Modelfile

# 2. Mettre à jour le chemin vers le GGUF
# Éditez "FROM ./model.gguf" dans Modelfile

# 3. Créer le modèle Ollama
ollama create restoflow-gemma -f Modelfile

# 4. Tester
ollama run restoflow-gemma "Ajoute 2 pizzas à la table 5"
```

## Entraînement local (si GPU disponible)

```bash
# Installer les dépendances
pip install -r requirements_finetune.txt

# Générer le dataset (si pas déjà fait)
python generate_training_data.py

# Lancer le fine-tuning
python finetune_functiongemma.py --epochs 3
```

## Résultats attendus

Après fine-tuning, le modèle devrait:
- Comprendre les requêtes en français naturel
- Identifier correctement la fonction à appeler
- Extraire les bons paramètres
- Objectif: **>85% accuracy** sur le dataset de test

## Notes

- **GPU requis:** Fine-tuning nécessite un GPU (T4 minimum)
- **Temps:** ~30 min sur T4, ~15 min sur A100
- **Taille modèle:** ~1.5 GB (GGUF Q4)
- **Base model:** Google Gemma 2B
