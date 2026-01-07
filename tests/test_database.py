"""Tests pour la couche database"""

import pytest
import tempfile
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.database import Database


@pytest.fixture
def temp_db():
    """Crée une base de données temporaire pour les tests"""
    with tempfile.NamedTemporaryFile(suffix=".sqlite", delete=False) as f:
        db_path = f.name

    db = Database(db_path)
    db.create_tables()

    yield db

    db.close()
    os.unlink(db_path)


class TestDatabaseConnection:
    def test_connect(self, temp_db):
        """Test de connexion à la base"""
        assert temp_db.conn is not None

    def test_context_manager(self):
        """Test du context manager"""
        with tempfile.NamedTemporaryFile(suffix=".sqlite", delete=False) as f:
            db_path = f.name

        with Database(db_path) as db:
            assert db.conn is not None
            db.create_tables()

        os.unlink(db_path)


class TestTables:
    def test_insert_and_get_table(self, temp_db):
        """Test insertion et récupération d'une table"""
        temp_db.insert_table(1, "libre", 0, None, None)
        table = temp_db.get_table(1)

        assert table is not None
        assert table["table_number"] == 1
        assert table["status"] == "libre"

    def test_get_nonexistent_table(self, temp_db):
        """Test récupération d'une table inexistante"""
        table = temp_db.get_table(999)
        assert table is None

    def test_update_table_status(self, temp_db):
        """Test mise à jour du statut d'une table"""
        temp_db.insert_table(1, "libre", 0, None, None)
        old_status = temp_db.update_table_status(1, "occupée", 4)

        assert old_status == "libre"

        table = temp_db.get_table(1)
        assert table["status"] == "occupée"
        assert table["guest_count"] == 4

    def test_get_all_tables(self, temp_db):
        """Test récupération de toutes les tables"""
        temp_db.insert_table(1, "libre", 0, None, None)
        temp_db.insert_table(2, "occupée", 2, None, "Ahmed")

        tables = temp_db.get_all_tables()
        assert len(tables) == 2


class TestMenu:
    def test_insert_and_get_menu_item(self, temp_db):
        """Test insertion et récupération d'un item menu"""
        temp_db.insert_menu_item("Pizza", "plats", 65.0, "Pizza test", True, 20)
        item = temp_db.get_menu_item("Pizza")

        assert item is not None
        assert item["name"] == "Pizza"
        assert item["price"] == 65.0

    def test_get_menu_by_category(self, temp_db):
        """Test récupération par catégorie"""
        temp_db.insert_menu_item("Tajine", "plats", 85.0, "Tajine test", True, 45)
        temp_db.insert_menu_item("Harira", "entrées", 30.0, "Soupe", True, 5)

        plats = temp_db.get_menu_by_category("plats")
        assert len(plats) == 1
        assert plats[0]["name"] == "Tajine"

    def test_search_menu_item(self, temp_db):
        """Test recherche dans le menu"""
        temp_db.insert_menu_item("Pizza margherita", "plats", 65.0, "Pizza", True, 20)
        temp_db.insert_menu_item("Pizza pepperoni", "plats", 70.0, "Pizza", True, 20)

        results = temp_db.search_menu_item("pizza")
        assert len(results) == 2

    def test_get_all_menu_items(self, temp_db):
        """Test récupération de tout le menu"""
        temp_db.insert_menu_item("Item1", "plats", 10.0, "Test", True, 10)
        temp_db.insert_menu_item("Item2", "boissons", 5.0, "Test", True, 5)

        items = temp_db.get_all_menu_items()
        assert len(items) == 2


class TestInventory:
    def test_insert_and_get_ingredient(self, temp_db):
        """Test insertion et récupération d'un ingrédient"""
        temp_db.insert_inventory_item("Tomates", 25.0, "kg", 5.0)
        item = temp_db.get_ingredient("Tomates")

        assert item is not None
        assert item["quantity"] == 25.0

    def test_get_low_stock_items(self, temp_db):
        """Test récupération des stocks faibles"""
        temp_db.insert_inventory_item("Normal", 10.0, "kg", 5.0)  # OK
        temp_db.insert_inventory_item("Low", 3.0, "kg", 5.0)  # Low stock

        low_items = temp_db.get_low_stock_items()
        assert len(low_items) == 1
        assert low_items[0]["name"] == "Low"

    def test_update_inventory_quantity(self, temp_db):
        """Test mise à jour de quantité"""
        temp_db.insert_inventory_item("Test", 10.0, "kg", 5.0)
        temp_db.update_inventory_quantity("Test", -3.0)

        item = temp_db.get_ingredient("Test")
        assert item["quantity"] == 7.0


class TestOrders:
    def test_insert_and_get_order(self, temp_db):
        """Test insertion et récupération d'une commande"""
        temp_db.insert_table(1, "occupée", 2, None, None)
        success = temp_db.insert_order("ORD_001", 1, "Pizza", 2, "")

        assert success
        order = temp_db.get_order("ORD_001")
        assert order is not None
        assert order["quantity"] == 2

    def test_get_orders_for_table(self, temp_db):
        """Test récupération des commandes d'une table"""
        temp_db.insert_table(1, "occupée", 2, None, None)
        temp_db.insert_menu_item("Pizza", "plats", 65.0, "Test", True, 20)
        temp_db.insert_order("ORD_001", 1, "Pizza", 2, "")
        temp_db.insert_order("ORD_002", 1, "Pizza", 1, "")

        orders = temp_db.get_orders_for_table(1)
        assert len(orders) == 2

    def test_update_order_status(self, temp_db):
        """Test mise à jour du statut de commande"""
        temp_db.insert_table(1, "occupée", 2, None, None)
        temp_db.insert_order("ORD_001", 1, "Pizza", 2, "")

        success = temp_db.update_order_status("ORD_001", "sent_to_kitchen")
        assert success

        order = temp_db.get_order("ORD_001")
        assert order["status"] == "sent_to_kitchen"


class TestKitchenTickets:
    def test_create_kitchen_ticket(self, temp_db):
        """Test création de ticket cuisine"""
        temp_db.insert_table(1, "occupée", 2, None, None)
        temp_db.insert_order("ORD_001", 1, "Pizza", 2, "")

        ticket_num = temp_db.create_kitchen_ticket("ORD_001", "normal")
        assert ticket_num > 0

    def test_get_next_ticket_number(self, temp_db):
        """Test récupération du prochain numéro de ticket"""
        next_num = temp_db.get_next_ticket_number()
        assert next_num == 1

        temp_db.insert_table(1, "occupée", 2, None, None)
        temp_db.insert_order("ORD_001", 1, "Pizza", 2, "")
        temp_db.create_kitchen_ticket("ORD_001", "normal")

        next_num = temp_db.get_next_ticket_number()
        assert next_num == 2


class TestHelpers:
    def test_get_table_bill(self, temp_db):
        """Test calcul de l'addition"""
        temp_db.insert_table(1, "occupée", 2, None, None)
        temp_db.insert_menu_item("Pizza", "plats", 65.0, "Test", True, 20)
        temp_db.insert_order("ORD_001", 1, "Pizza", 2, "")

        bill = temp_db.get_table_bill(1)
        assert bill == 130.0  # 2 x 65

    def test_table_exists(self, temp_db):
        """Test existence de table"""
        assert not temp_db.table_exists(1)
        temp_db.insert_table(1, "libre", 0, None, None)
        assert temp_db.table_exists(1)

    def test_menu_item_exists(self, temp_db):
        """Test existence d'item menu"""
        assert not temp_db.menu_item_exists("Pizza")
        temp_db.insert_menu_item("Pizza", "plats", 65.0, "Test", True, 20)
        assert temp_db.menu_item_exists("Pizza")
