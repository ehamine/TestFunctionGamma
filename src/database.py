"""Database layer for RestoFlow MVP - SQLite management"""

import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Optional
import os

from dotenv import load_dotenv

load_dotenv()


class Database:
    """Gestion de la base de données SQLite pour RestoFlow"""

    def __init__(self, db_path: Optional[str] = None):
        """
        Initialise la connexion à la base de données.

        Args:
            db_path: Chemin vers le fichier SQLite. Si None, utilise DATABASE_PATH de .env
        """
        if db_path is None:
            db_path = os.getenv("DATABASE_PATH", "data/mock_db.sqlite")

        # Créer le dossier parent si nécessaire
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)

        self.db_path = db_path
        self.conn: Optional[sqlite3.Connection] = None

    def connect(self) -> sqlite3.Connection:
        """Ouvre une connexion à la base de données"""
        if self.conn is None:
            self.conn = sqlite3.connect(self.db_path)
            self.conn.row_factory = sqlite3.Row
        return self.conn

    def close(self):
        """Ferme la connexion à la base de données"""
        if self.conn:
            self.conn.close()
            self.conn = None

    def __enter__(self):
        self.connect()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    def create_tables(self):
        """Crée les tables si elles n'existent pas"""
        conn = self.connect()
        cursor = conn.cursor()

        # Table: tables
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS tables (
                table_number INTEGER PRIMARY KEY,
                status TEXT CHECK(status IN ('libre', 'occupée', 'réservée', 'à_nettoyer')),
                guest_count INTEGER DEFAULT 0,
                seated_at TIMESTAMP,
                server_name TEXT
            )
        """)

        # Table: menu
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS menu (
                item_id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL UNIQUE,
                category TEXT CHECK(category IN ('entrées', 'plats', 'desserts', 'boissons')),
                price REAL NOT NULL,
                description TEXT,
                available BOOLEAN DEFAULT 1,
                preparation_time INTEGER
            )
        """)

        # Table: inventory
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS inventory (
                ingredient_id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL UNIQUE,
                quantity REAL NOT NULL,
                unit TEXT,
                minimum_threshold REAL,
                last_updated TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        # Table: orders
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS orders (
                order_id TEXT PRIMARY KEY,
                table_number INTEGER,
                item_name TEXT,
                quantity INTEGER,
                special_instructions TEXT,
                status TEXT CHECK(status IN ('pending', 'sent_to_kitchen', 'preparing', 'ready', 'served')),
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                sent_to_kitchen_at TIMESTAMP,
                FOREIGN KEY (table_number) REFERENCES tables(table_number)
            )
        """)

        # Table: kitchen_tickets (pour send_to_kitchen)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS kitchen_tickets (
                ticket_number INTEGER PRIMARY KEY AUTOINCREMENT,
                order_id TEXT,
                priority TEXT DEFAULT 'normal',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (order_id) REFERENCES orders(order_id)
            )
        """)

        conn.commit()

    def drop_tables(self):
        """Supprime toutes les tables (pour les tests)"""
        conn = self.connect()
        cursor = conn.cursor()
        cursor.execute("DROP TABLE IF EXISTS kitchen_tickets")
        cursor.execute("DROP TABLE IF EXISTS orders")
        cursor.execute("DROP TABLE IF EXISTS inventory")
        cursor.execute("DROP TABLE IF EXISTS menu")
        cursor.execute("DROP TABLE IF EXISTS tables")
        conn.commit()

    # ============= Tables Operations =============

    def get_table(self, table_number: int) -> Optional[dict]:
        """Récupère les infos d'une table"""
        conn = self.connect()
        cursor = conn.cursor()
        cursor.execute(
            "SELECT * FROM tables WHERE table_number = ?",
            (table_number,)
        )
        row = cursor.fetchone()
        return dict(row) if row else None

    def get_all_tables(self) -> list[dict]:
        """Récupère toutes les tables"""
        conn = self.connect()
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM tables ORDER BY table_number")
        return [dict(row) for row in cursor.fetchall()]

    def insert_table(self, table_number: int, status: str, guest_count: int = 0,
                     seated_at: Optional[str] = None, server_name: Optional[str] = None):
        """Insère une nouvelle table"""
        conn = self.connect()
        cursor = conn.cursor()
        cursor.execute(
            """INSERT OR REPLACE INTO tables
               (table_number, status, guest_count, seated_at, server_name)
               VALUES (?, ?, ?, ?, ?)""",
            (table_number, status, guest_count, seated_at, server_name)
        )
        conn.commit()

    def update_table_status(self, table_number: int, new_status: str,
                            guest_count: int = 0) -> Optional[str]:
        """
        Met à jour le statut d'une table.

        Returns:
            L'ancien statut ou None si la table n'existe pas
        """
        conn = self.connect()
        cursor = conn.cursor()

        # Récupérer l'ancien statut
        cursor.execute(
            "SELECT status FROM tables WHERE table_number = ?",
            (table_number,)
        )
        row = cursor.fetchone()
        if not row:
            return None

        old_status = row["status"]

        # Mettre à jour
        seated_at = datetime.now().isoformat() if new_status == "occupée" else None
        cursor.execute(
            """UPDATE tables
               SET status = ?, guest_count = ?, seated_at = ?
               WHERE table_number = ?""",
            (new_status, guest_count, seated_at, table_number)
        )
        conn.commit()

        return old_status

    # ============= Menu Operations =============

    def get_menu_item(self, item_name: str) -> Optional[dict]:
        """Récupère un item du menu par son nom"""
        conn = self.connect()
        cursor = conn.cursor()
        cursor.execute(
            "SELECT * FROM menu WHERE LOWER(name) = LOWER(?)",
            (item_name,)
        )
        row = cursor.fetchone()
        return dict(row) if row else None

    def get_menu_by_category(self, category: str) -> list[dict]:
        """Récupère les items d'une catégorie"""
        conn = self.connect()
        cursor = conn.cursor()
        cursor.execute(
            "SELECT * FROM menu WHERE LOWER(category) = LOWER(?) AND available = 1",
            (category,)
        )
        return [dict(row) for row in cursor.fetchall()]

    def get_all_menu_items(self) -> list[dict]:
        """Récupère tout le menu"""
        conn = self.connect()
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM menu WHERE available = 1 ORDER BY category, name")
        return [dict(row) for row in cursor.fetchall()]

    def insert_menu_item(self, name: str, category: str, price: float,
                         description: str, available: bool = True,
                         preparation_time: int = 15):
        """Insère un item au menu"""
        conn = self.connect()
        cursor = conn.cursor()
        cursor.execute(
            """INSERT OR REPLACE INTO menu
               (name, category, price, description, available, preparation_time)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (name, category, price, description, available, preparation_time)
        )
        conn.commit()

    def search_menu_item(self, search_term: str) -> list[dict]:
        """Recherche un item dans le menu (recherche partielle)"""
        conn = self.connect()
        cursor = conn.cursor()
        cursor.execute(
            "SELECT * FROM menu WHERE LOWER(name) LIKE LOWER(?) AND available = 1",
            (f"%{search_term}%",)
        )
        return [dict(row) for row in cursor.fetchall()]

    # ============= Inventory Operations =============

    def get_ingredient(self, ingredient_name: str) -> Optional[dict]:
        """Récupère un ingrédient par son nom"""
        conn = self.connect()
        cursor = conn.cursor()
        cursor.execute(
            "SELECT * FROM inventory WHERE LOWER(name) = LOWER(?)",
            (ingredient_name,)
        )
        row = cursor.fetchone()
        return dict(row) if row else None

    def get_low_stock_items(self) -> list[dict]:
        """Récupère les items en stock faible (quantity <= minimum_threshold)"""
        conn = self.connect()
        cursor = conn.cursor()
        cursor.execute(
            "SELECT * FROM inventory WHERE quantity <= minimum_threshold"
        )
        return [dict(row) for row in cursor.fetchall()]

    def get_all_inventory(self) -> list[dict]:
        """Récupère tout l'inventaire"""
        conn = self.connect()
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM inventory ORDER BY name")
        return [dict(row) for row in cursor.fetchall()]

    def insert_inventory_item(self, name: str, quantity: float, unit: str,
                              minimum_threshold: float):
        """Insère un item d'inventaire"""
        conn = self.connect()
        cursor = conn.cursor()
        cursor.execute(
            """INSERT OR REPLACE INTO inventory
               (name, quantity, unit, minimum_threshold, last_updated)
               VALUES (?, ?, ?, ?, ?)""",
            (name, quantity, unit, minimum_threshold, datetime.now().isoformat())
        )
        conn.commit()

    def update_inventory_quantity(self, ingredient_name: str,
                                   quantity_change: float) -> bool:
        """Met à jour la quantité d'un ingrédient (ajoute ou retire)"""
        conn = self.connect()
        cursor = conn.cursor()
        cursor.execute(
            """UPDATE inventory
               SET quantity = quantity + ?, last_updated = ?
               WHERE LOWER(name) = LOWER(?)""",
            (quantity_change, datetime.now().isoformat(), ingredient_name)
        )
        conn.commit()
        return cursor.rowcount > 0

    # ============= Orders Operations =============

    def get_order(self, order_id: str) -> Optional[dict]:
        """Récupère une commande par son ID"""
        conn = self.connect()
        cursor = conn.cursor()
        cursor.execute(
            "SELECT * FROM orders WHERE order_id = ?",
            (order_id,)
        )
        row = cursor.fetchone()
        return dict(row) if row else None

    def get_orders_for_table(self, table_number: int) -> list[dict]:
        """Récupère toutes les commandes d'une table"""
        conn = self.connect()
        cursor = conn.cursor()
        cursor.execute(
            """SELECT o.*, m.price
               FROM orders o
               LEFT JOIN menu m ON LOWER(o.item_name) = LOWER(m.name)
               WHERE o.table_number = ?
               AND o.status NOT IN ('served')
               ORDER BY o.created_at""",
            (table_number,)
        )
        return [dict(row) for row in cursor.fetchall()]

    def get_pending_orders_for_table(self, table_number: int) -> list[dict]:
        """Récupère les commandes en attente d'une table"""
        conn = self.connect()
        cursor = conn.cursor()
        cursor.execute(
            """SELECT * FROM orders
               WHERE table_number = ? AND status = 'pending'
               ORDER BY created_at""",
            (table_number,)
        )
        return [dict(row) for row in cursor.fetchall()]

    def insert_order(self, order_id: str, table_number: int, item_name: str,
                     quantity: int, special_instructions: str = "") -> bool:
        """Insère une nouvelle commande"""
        conn = self.connect()
        cursor = conn.cursor()
        try:
            cursor.execute(
                """INSERT INTO orders
                   (order_id, table_number, item_name, quantity,
                    special_instructions, status, created_at)
                   VALUES (?, ?, ?, ?, ?, 'pending', ?)""",
                (order_id, table_number, item_name, quantity,
                 special_instructions, datetime.now().isoformat())
            )
            conn.commit()
            return True
        except sqlite3.IntegrityError:
            return False

    def update_order_status(self, order_id: str, new_status: str) -> bool:
        """Met à jour le statut d'une commande"""
        conn = self.connect()
        cursor = conn.cursor()

        extra_update = ""
        if new_status == "sent_to_kitchen":
            extra_update = f", sent_to_kitchen_at = '{datetime.now().isoformat()}'"

        cursor.execute(
            f"UPDATE orders SET status = ?{extra_update} WHERE order_id = ?",
            (new_status, order_id)
        )
        conn.commit()
        return cursor.rowcount > 0

    # ============= Kitchen Tickets Operations =============

    def create_kitchen_ticket(self, order_id: str, priority: str = "normal") -> int:
        """Crée un ticket cuisine et retourne son numéro"""
        conn = self.connect()
        cursor = conn.cursor()
        cursor.execute(
            """INSERT INTO kitchen_tickets (order_id, priority, created_at)
               VALUES (?, ?, ?)""",
            (order_id, priority, datetime.now().isoformat())
        )
        conn.commit()
        return cursor.lastrowid

    def get_next_ticket_number(self) -> int:
        """Retourne le prochain numéro de ticket"""
        conn = self.connect()
        cursor = conn.cursor()
        cursor.execute("SELECT MAX(ticket_number) FROM kitchen_tickets")
        row = cursor.fetchone()
        return (row[0] or 0) + 1

    # ============= Stats & Helpers =============

    def get_table_bill(self, table_number: int) -> float:
        """Calcule l'addition totale d'une table"""
        conn = self.connect()
        cursor = conn.cursor()
        cursor.execute(
            """SELECT SUM(o.quantity * COALESCE(m.price, 0)) as total
               FROM orders o
               LEFT JOIN menu m ON LOWER(o.item_name) = LOWER(m.name)
               WHERE o.table_number = ?
               AND o.status != 'served'""",
            (table_number,)
        )
        row = cursor.fetchone()
        return row["total"] or 0.0

    def table_exists(self, table_number: int) -> bool:
        """Vérifie si une table existe"""
        return self.get_table(table_number) is not None

    def menu_item_exists(self, item_name: str) -> bool:
        """Vérifie si un item existe au menu"""
        return self.get_menu_item(item_name) is not None
