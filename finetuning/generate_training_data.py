#!/usr/bin/env python3
"""
Génère un dataset d'entraînement pour fine-tuner FunctionGemma
sur des requêtes restaurant en français, arabe dialectal et anglais.
"""

import json
import random
from pathlib import Path

# ============= Templates de requêtes =============

# Variations pour add_order
ADD_ORDER_TEMPLATES = {
    "fr": [
        "Ajoute {qty} {item} à la table {table}",
        "Table {table} veut {qty} {item}",
        "Commande de {qty} {item} pour la table {table}",
        "La table {table} prend {qty} {item}",
        "{qty} {item} pour la table {table}",
        "Table {table} commande {qty} {item}",
        "Mets {qty} {item} pour table {table}",
        "La table {table} demande {qty} {item}",
        "Ajoute {qty} {item} table {table}",
        "Pour la table {table}, {qty} {item}",
        "Table {table}: {qty} {item}",
        "{qty} {item} table {table} s'il te plaît",
        "Je veux ajouter {qty} {item} à la table {table}",
        "Passe {qty} {item} pour la table {table}",
        "Enregistre {qty} {item} pour table {table}",
    ],
    "fr_special": [
        "Table {table} veut {qty} {item} sans {instruction}",
        "Ajoute {qty} {item} à la table {table}, {instruction}",
        "{qty} {item} pour table {table} avec {instruction}",
        "Table {table}: {qty} {item} ({instruction})",
        "La table {table} prend {qty} {item}, attention {instruction}",
    ],
    "ar": [
        "zid {qty} {item} l table {table}",
        "table {table} bghat {qty} {item}",
        "dir {qty} {item} l table {table}",
        "{qty} {item} l table {table}",
        "table {table} bghaw {qty} {item}",
        "commande dyal table {table}: {qty} {item}",
    ],
    "en": [
        "Add {qty} {item} to table {table}",
        "Table {table} wants {qty} {item}",
        "Order {qty} {item} for table {table}",
        "{qty} {item} for table {table}",
        "Table {table} orders {qty} {item}",
        "Put {qty} {item} on table {table}",
    ],
}

# Variations pour check_table_status
CHECK_TABLE_TEMPLATES = {
    "fr": [
        "C'est quoi le statut de la table {table}?",
        "Vérifie la table {table}",
        "La table {table} est libre?",
        "Table {table} occupée ou libre?",
        "Statut de la table {table}",
        "Comment va la table {table}?",
        "Qu'est-ce qu'il y a sur la table {table}?",
        "La table {table} est comment?",
        "Check la table {table}",
        "Donne-moi le statut de table {table}",
        "La table {table} a commandé quoi?",
        "Combien de personnes à la table {table}?",
        "Addition de la table {table}",
        "L'addition pour table {table}",
        "Qu'est-ce que la table {table} a pris?",
    ],
    "ar": [
        "table {table} wach occupée?",
        "chuf table {table}",
        "kifach table {table}?",
        "wach table {table} libre?",
        "statut dyal table {table}",
    ],
    "en": [
        "Check table {table} status",
        "Is table {table} free?",
        "What's the status of table {table}?",
        "Table {table} occupied or free?",
        "How is table {table}?",
    ],
}

# Variations pour get_menu_item
GET_MENU_TEMPLATES = {
    "fr_item": [
        "C'est quoi le prix du {item}?",
        "Combien coûte le {item}?",
        "Le {item} c'est combien?",
        "Prix du {item}?",
        "Montre-moi le {item}",
        "Infos sur le {item}",
        "C'est combien le {item}?",
        "Donne-moi les détails du {item}",
    ],
    "fr_category": [
        "Quels {category} sont disponibles?",
        "Montre-moi les {category}",
        "Liste des {category}",
        "Qu'est-ce qu'on a comme {category}?",
        "Les {category} disponibles",
        "Donne-moi les {category}",
        "C'est quoi les {category}?",
    ],
    "fr_all": [
        "Montre-moi le menu",
        "Le menu complet",
        "Qu'est-ce qu'on a au menu?",
        "Liste du menu",
        "Affiche le menu",
        "Je veux voir le menu",
        "C'est quoi le menu?",
    ],
    "ar": [
        "chhal {item}?",
        "bchhal {item}?",
        "le prix dyal {item}?",
        "menu s'il te plaît",
    ],
    "en": [
        "How much is the {item}?",
        "Price of {item}?",
        "Show me the {category}",
        "What {category} do you have?",
        "Show me the menu",
    ],
}

# Variations pour check_inventory
CHECK_INVENTORY_TEMPLATES = {
    "fr_item": [
        "Il reste combien de {ingredient}?",
        "Vérifie le stock de {ingredient}",
        "On a encore du {ingredient}?",
        "Stock de {ingredient}?",
        "Combien de {ingredient} en stock?",
        "Il reste du {ingredient}?",
        "Check le stock de {ingredient}",
        "C'est quoi le stock de {ingredient}?",
    ],
    "fr_low": [
        "Quels ingrédients sont en rupture?",
        "Stock faible?",
        "Qu'est-ce qui manque?",
        "Les ingrédients en rupture",
        "Vérifie les stocks faibles",
        "On manque de quoi?",
        "Quels stocks sont bas?",
    ],
    "fr_all": [
        "Vérifie l'inventaire",
        "Montre-moi l'inventaire",
        "État du stock",
        "Liste du stock",
    ],
    "ar": [
        "bqa {ingredient}?",
        "chhal bqa {ingredient}?",
        "stock dyal {ingredient}?",
    ],
    "en": [
        "How much {ingredient} left?",
        "Check {ingredient} stock",
        "Is there any {ingredient}?",
        "What's low in stock?",
    ],
}

# Variations pour update_table_status
UPDATE_TABLE_TEMPLATES = {
    "fr": [
        "Marque la table {table} comme {status}",
        "Table {table} est {status}",
        "Mets la table {table} en {status}",
        "Change table {table} à {status}",
        "La table {table} devient {status}",
        "Table {table}: {status}",
        "Libère la table {table}",  # -> libre
        "La table {table} est maintenant {status}",
    ],
    "fr_with_guests": [
        "Table {table} occupée avec {guests} personnes",
        "Marque table {table} occupée, {guests} clients",
        "{guests} personnes à la table {table}",
        "Table {table}: {guests} couverts",
    ],
    "ar": [
        "table {table} wella {status}",
        "dir table {table} {status}",
    ],
    "en": [
        "Mark table {table} as {status}",
        "Set table {table} to {status}",
        "Table {table} is now {status}",
    ],
}

# Variations pour send_to_kitchen
SEND_KITCHEN_TEMPLATES = {
    "fr": [
        "Envoie la commande {order_id} en cuisine",
        "Cuisine pour {order_id}",
        "Valide et envoie {order_id}",
        "Passe {order_id} en cuisine",
        "Envoie {order_id}",
        "La commande {order_id} est prête pour la cuisine",
    ],
    "fr_priority": [
        "Envoie {order_id} en urgence",
        "{order_id} priorité haute",
        "Commande urgente {order_id}",
        "{order_id} VIP, vite!",
    ],
    "en": [
        "Send {order_id} to kitchen",
        "Kitchen for {order_id}",
        "{order_id} urgent",
    ],
}

# ============= Données du restaurant =============

MENU_ITEMS = [
    ("Salade marocaine", "entrées"),
    ("Briouates", "entrées"),
    ("Harira", "entrées"),
    ("Tajine poulet", "plats"),
    ("Tajine", "plats"),  # Alias
    ("Couscous royal", "plats"),
    ("Couscous", "plats"),  # Alias
    ("Pizza margherita", "plats"),
    ("Pizza", "plats"),  # Alias
    ("Brochettes mixtes", "plats"),
    ("Brochettes", "plats"),  # Alias
    ("Pastilla", "plats"),
    ("Cornes de gazelle", "desserts"),
    ("Chebakia", "desserts"),
    ("Salade de fruits", "desserts"),
    ("Thé à la menthe", "boissons"),
    ("Thé", "boissons"),  # Alias
    ("Atay", "boissons"),  # Alias darija
    ("Jus d'orange frais", "boissons"),
    ("Jus d'orange", "boissons"),  # Alias
    ("Café", "boissons"),
    ("Kahwa", "boissons"),  # Alias darija
    ("Avocado smoothie", "boissons"),
]

INGREDIENTS = [
    "tomates", "poulet", "mozzarella", "olives", "citrons confits",
    "menthe fraîche", "thé vert", "farine", "amandes", "miel",
    "oignons", "poivrons", "concombres", "agneau", "boeuf",
    "oranges", "avocat", "lait", "cannelle", "sucre"
]

CATEGORIES = ["entrées", "plats", "desserts", "boissons"]

STATUSES = ["libre", "occupée", "réservée", "à_nettoyer"]

INSTRUCTIONS = [
    "sans oignons", "sans olives", "bien cuit", "peu épicé",
    "sans sel", "végétarien", "sans gluten", "extra sauce",
    "sans citron", "moins sucré"
]

QUANTITIES = list(range(1, 6))  # 1 à 5
TABLES = list(range(1, 21))  # 1 à 20
GUESTS = list(range(1, 9))  # 1 à 8 personnes


def generate_add_order_examples(count: int = 200) -> list:
    """Génère des exemples pour add_order"""
    examples = []

    for _ in range(count):
        # Choisir template et langue
        lang = random.choice(["fr", "fr", "fr", "ar", "en"])  # Plus de français

        if random.random() < 0.2:  # 20% avec instructions spéciales
            template = random.choice(ADD_ORDER_TEMPLATES.get("fr_special", ADD_ORDER_TEMPLATES["fr"]))
            instruction = random.choice(INSTRUCTIONS)
        else:
            template = random.choice(ADD_ORDER_TEMPLATES[lang])
            instruction = ""

        item_name, _ = random.choice(MENU_ITEMS)
        qty = random.choice(QUANTITIES)
        table = random.choice(TABLES)

        # Générer la requête
        query = template.format(
            qty=qty, item=item_name, table=table, instruction=instruction
        )

        # Générer la réponse attendue (fonction call)
        function_call = {
            "name": "add_order",
            "arguments": {
                "table_number": table,
                "item_name": item_name,
                "quantity": qty
            }
        }
        if instruction:
            function_call["arguments"]["special_instructions"] = instruction

        examples.append({
            "query": query,
            "function_call": function_call,
            "language": lang
        })

    return examples


def generate_check_table_examples(count: int = 100) -> list:
    """Génère des exemples pour check_table_status"""
    examples = []

    for _ in range(count):
        lang = random.choice(["fr", "fr", "fr", "ar", "en"])
        template = random.choice(CHECK_TABLE_TEMPLATES[lang])
        table = random.choice(TABLES)

        query = template.format(table=table)

        function_call = {
            "name": "check_table_status",
            "arguments": {
                "table_number": table
            }
        }

        examples.append({
            "query": query,
            "function_call": function_call,
            "language": lang
        })

    return examples


def generate_get_menu_examples(count: int = 100) -> list:
    """Génère des exemples pour get_menu_item"""
    examples = []

    for _ in range(count):
        choice = random.choice(["item", "category", "all"])
        lang = random.choice(["fr", "fr", "ar", "en"])

        if choice == "item":
            templates = GET_MENU_TEMPLATES.get(f"{lang}_item", GET_MENU_TEMPLATES["fr_item"])
            template = random.choice(templates)
            item_name, _ = random.choice(MENU_ITEMS)
            query = template.format(item=item_name)
            function_call = {
                "name": "get_menu_item",
                "arguments": {"item_name": item_name}
            }
        elif choice == "category":
            templates = GET_MENU_TEMPLATES.get(f"{lang}_category", GET_MENU_TEMPLATES["fr_category"])
            template = random.choice(templates)
            category = random.choice(CATEGORIES)
            query = template.format(category=category)
            function_call = {
                "name": "get_menu_item",
                "arguments": {"category": category}
            }
        else:
            templates = GET_MENU_TEMPLATES.get(f"{lang}_all", GET_MENU_TEMPLATES["fr_all"])
            template = random.choice(templates)
            query = template
            function_call = {
                "name": "get_menu_item",
                "arguments": {}
            }

        examples.append({
            "query": query,
            "function_call": function_call,
            "language": lang
        })

    return examples


def generate_check_inventory_examples(count: int = 80) -> list:
    """Génère des exemples pour check_inventory"""
    examples = []

    for _ in range(count):
        choice = random.choice(["item", "low", "all"])
        lang = random.choice(["fr", "fr", "ar", "en"])

        if choice == "item":
            templates = CHECK_INVENTORY_TEMPLATES.get(f"{lang}_item", CHECK_INVENTORY_TEMPLATES["fr_item"])
            template = random.choice(templates)
            ingredient = random.choice(INGREDIENTS)
            query = template.format(ingredient=ingredient)
            function_call = {
                "name": "check_inventory",
                "arguments": {"ingredient_name": ingredient}
            }
        elif choice == "low":
            templates = CHECK_INVENTORY_TEMPLATES.get(f"{lang}_low", CHECK_INVENTORY_TEMPLATES["fr_low"])
            template = random.choice(templates)
            query = template
            function_call = {
                "name": "check_inventory",
                "arguments": {"low_stock_only": True}
            }
        else:
            templates = CHECK_INVENTORY_TEMPLATES.get(f"{lang}_all", CHECK_INVENTORY_TEMPLATES["fr_all"])
            template = random.choice(templates)
            query = template
            function_call = {
                "name": "check_inventory",
                "arguments": {}
            }

        examples.append({
            "query": query,
            "function_call": function_call,
            "language": lang
        })

    return examples


def generate_update_table_examples(count: int = 80) -> list:
    """Génère des exemples pour update_table_status"""
    examples = []

    for _ in range(count):
        lang = random.choice(["fr", "fr", "ar", "en"])
        table = random.choice(TABLES)
        status = random.choice(STATUSES)

        if status == "occupée" and random.random() < 0.4:
            templates = UPDATE_TABLE_TEMPLATES.get("fr_with_guests", UPDATE_TABLE_TEMPLATES["fr"])
            template = random.choice(templates)
            guests = random.choice(GUESTS)
            query = template.format(table=table, status=status, guests=guests)
            function_call = {
                "name": "update_table_status",
                "arguments": {
                    "table_number": table,
                    "new_status": status,
                    "guest_count": guests
                }
            }
        else:
            template = random.choice(UPDATE_TABLE_TEMPLATES[lang])
            query = template.format(table=table, status=status)
            function_call = {
                "name": "update_table_status",
                "arguments": {
                    "table_number": table,
                    "new_status": status
                }
            }

        examples.append({
            "query": query,
            "function_call": function_call,
            "language": lang
        })

    return examples


def generate_send_kitchen_examples(count: int = 40) -> list:
    """Génère des exemples pour send_to_kitchen"""
    examples = []

    for i in range(count):
        lang = random.choice(["fr", "fr", "en"])
        order_id = f"ORD_{1000 + i:04d}"

        if random.random() < 0.3:
            templates = SEND_KITCHEN_TEMPLATES.get("fr_priority", SEND_KITCHEN_TEMPLATES["fr"])
            priority = random.choice(["urgent", "vip"])
        else:
            templates = SEND_KITCHEN_TEMPLATES[lang]
            priority = "normal"

        template = random.choice(templates)
        query = template.format(order_id=order_id)

        function_call = {
            "name": "send_to_kitchen",
            "arguments": {
                "order_id": order_id,
                "priority": priority
            }
        }

        examples.append({
            "query": query,
            "function_call": function_call,
            "language": lang
        })

    return examples


def format_for_training(examples: list) -> list:
    """
    Formate les exemples pour le fine-tuning.
    Format: conversation avec user query et assistant function call.
    """
    formatted = []

    for ex in examples:
        # Format pour fine-tuning (style chat)
        formatted.append({
            "messages": [
                {
                    "role": "user",
                    "content": ex["query"]
                },
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [{
                        "type": "function",
                        "function": ex["function_call"]
                    }]
                }
            ],
            "metadata": {
                "language": ex["language"],
                "function": ex["function_call"]["name"]
            }
        })

    return formatted


def main():
    """Génère le dataset complet"""
    print("=" * 50)
    print("Génération du dataset d'entraînement")
    print("=" * 50)

    # Générer les exemples
    all_examples = []

    print("\n[1/6] add_order...")
    all_examples.extend(generate_add_order_examples(200))

    print("[2/6] check_table_status...")
    all_examples.extend(generate_check_table_examples(100))

    print("[3/6] get_menu_item...")
    all_examples.extend(generate_get_menu_examples(100))

    print("[4/6] check_inventory...")
    all_examples.extend(generate_check_inventory_examples(80))

    print("[5/6] update_table_status...")
    all_examples.extend(generate_update_table_examples(80))

    print("[6/6] send_to_kitchen...")
    all_examples.extend(generate_send_kitchen_examples(40))

    # Mélanger
    random.shuffle(all_examples)

    # Formater
    formatted = format_for_training(all_examples)

    # Split train/val
    split_idx = int(len(formatted) * 0.9)
    train_data = formatted[:split_idx]
    val_data = formatted[split_idx:]

    # Sauvegarder
    output_dir = Path(__file__).parent

    with open(output_dir / "train_data.json", "w", encoding="utf-8") as f:
        json.dump(train_data, f, ensure_ascii=False, indent=2)

    with open(output_dir / "val_data.json", "w", encoding="utf-8") as f:
        json.dump(val_data, f, ensure_ascii=False, indent=2)

    # Stats
    print("\n" + "=" * 50)
    print("Dataset généré avec succès!")
    print("=" * 50)
    print(f"\nTotal exemples: {len(formatted)}")
    print(f"  - Train: {len(train_data)}")
    print(f"  - Validation: {len(val_data)}")

    # Stats par fonction
    from collections import Counter
    func_counts = Counter(ex["metadata"]["function"] for ex in formatted)
    print("\nPar fonction:")
    for func, count in func_counts.most_common():
        print(f"  - {func}: {count}")

    # Stats par langue
    lang_counts = Counter(ex["metadata"]["language"] for ex in formatted)
    print("\nPar langue:")
    for lang, count in lang_counts.most_common():
        print(f"  - {lang}: {count}")

    print(f"\nFichiers créés:")
    print(f"  - {output_dir / 'train_data.json'}")
    print(f"  - {output_dir / 'val_data.json'}")


if __name__ == "__main__":
    main()
