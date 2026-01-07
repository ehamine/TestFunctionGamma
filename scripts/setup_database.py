#!/usr/bin/env python3
"""Script d'initialisation de la base de données avec les données mock"""

import sys
from pathlib import Path

# Ajouter src au path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.database import Database


# ============= Données Mock =============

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
    ("Oignons", 20.0, "kg", 5.0),
    ("Poivrons", 8.0, "kg", 3.0),
    ("Concombres", 10.0, "kg", 4.0),
    ("Agneau", 10.0, "kg", 5.0),
    ("Boeuf", 8.0, "kg", 5.0),
    ("Oranges", 15.0, "kg", 8.0),
    ("Avocat", 5.0, "kg", 3.0),
    ("Lait", 10.0, "litres", 5.0),
    ("Cannelle", 0.5, "kg", 0.2),
    ("Sucre", 15.0, "kg", 5.0),
]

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
    (9, "occupée", 2, "2026-01-07 12:45:00", "Karim"),
    (10, "occupée", 5, "2026-01-07 13:30:00", "Fatima"),
    (11, "occupée", 4, "2026-01-07 12:00:00", "Sara"),
    (12, "occupée", 6, "2026-01-07 11:45:00", "Ahmed"),
    (13, "occupée", 2, "2026-01-07 14:00:00", "Karim"),
    (14, "occupée", 3, "2026-01-07 13:45:00", "Sara"),
    (15, "occupée", 4, "2026-01-07 14:15:00", "Fatima"),

    # 3 tables à nettoyer
    (16, "à_nettoyer", 0, None, None),
    (17, "à_nettoyer", 0, None, None),
    (18, "à_nettoyer", 0, None, None),

    # 2 tables réservées
    (19, "réservée", 0, None, None),
    (20, "réservée", 0, None, None),
]


def setup_database(db_path: str = None, verify: bool = False):
    """
    Initialise la base de données avec les données mock.

    Args:
        db_path: Chemin vers la base de données (optionnel)
        verify: Si True, affiche les stats après insertion
    """
    print("=" * 50)
    print("Setup Database - RestoFlow MVP")
    print("=" * 50)

    with Database(db_path) as db:
        # Supprimer les anciennes tables
        print("\n[1/5] Suppression des anciennes tables...")
        db.drop_tables()

        # Créer les nouvelles tables
        print("[2/5] Création des tables...")
        db.create_tables()

        # Insérer le menu
        print(f"[3/5] Insertion du menu ({len(MOCK_MENU)} items)...")
        for item in MOCK_MENU:
            db.insert_menu_item(*item)

        # Insérer l'inventaire
        print(f"[4/5] Insertion de l'inventaire ({len(MOCK_INVENTORY)} items)...")
        for item in MOCK_INVENTORY:
            db.insert_inventory_item(*item)

        # Insérer les tables
        print(f"[5/5] Insertion des tables ({len(MOCK_TABLES)} tables)...")
        for table in MOCK_TABLES:
            db.insert_table(*table)

        print("\n" + "=" * 50)
        print("Setup terminé avec succès!")
        print("=" * 50)

        if verify:
            print("\n--- Vérification ---")

            # Stats tables
            tables = db.get_all_tables()
            status_counts = {}
            for t in tables:
                status = t["status"]
                status_counts[status] = status_counts.get(status, 0) + 1
            print(f"\nTables ({len(tables)} total):")
            for status, count in status_counts.items():
                print(f"  - {status}: {count}")

            # Stats menu
            menu = db.get_all_menu_items()
            cat_counts = {}
            for item in menu:
                cat = item["category"]
                cat_counts[cat] = cat_counts.get(cat, 0) + 1
            print(f"\nMenu ({len(menu)} items):")
            for cat, count in cat_counts.items():
                print(f"  - {cat}: {count}")

            # Stats inventaire
            inventory = db.get_all_inventory()
            low_stock = db.get_low_stock_items()
            print(f"\nInventaire ({len(inventory)} items):")
            print(f"  - Stock normal: {len(inventory) - len(low_stock)}")
            print(f"  - Stock faible: {len(low_stock)}")

            if low_stock:
                print("\n  Items en stock faible:")
                for item in low_stock:
                    print(f"    - {item['name']}: {item['quantity']} {item['unit']} "
                          f"(min: {item['minimum_threshold']})")


def main():
    """Point d'entrée principal"""
    import argparse

    parser = argparse.ArgumentParser(description="Setup database RestoFlow MVP")
    parser.add_argument("--db-path", type=str, default=None,
                        help="Chemin vers la base de données")
    parser.add_argument("--verify", action="store_true",
                        help="Afficher les stats après setup")

    args = parser.parse_args()
    setup_database(db_path=args.db_path, verify=args.verify)


if __name__ == "__main__":
    main()
