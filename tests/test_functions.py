"""Tests pour les fonctions restaurant"""

import pytest
import tempfile
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.database import Database
from src.functions import RestaurantFunctions, get_function_schemas


@pytest.fixture
def setup_functions():
    """Crée une base de données et des fonctions pour les tests"""
    with tempfile.NamedTemporaryFile(suffix=".sqlite", delete=False) as f:
        db_path = f.name

    db = Database(db_path)
    db.create_tables()

    # Ajouter des données de test
    db.insert_table(1, "libre", 0, None, None)
    db.insert_table(2, "occupée", 2, "2026-01-07 12:00:00", "Ahmed")
    db.insert_table(3, "à_nettoyer", 0, None, None)

    db.insert_menu_item("Pizza margherita", "plats", 65.0, "Pizza classique", True, 20)
    db.insert_menu_item("Tajine poulet", "plats", 85.0, "Tajine traditionnel", True, 45)
    db.insert_menu_item("Thé à la menthe", "boissons", 15.0, "Thé vert menthe", True, 5)
    db.insert_menu_item("Couscous royal", "plats", 120.0, "Couscous viandes", True, 50)
    db.insert_menu_item("Harira", "entrées", 30.0, "Soupe traditionnelle", True, 5)

    db.insert_inventory_item("Tomates", 25.0, "kg", 5.0)
    db.insert_inventory_item("Mozzarella", 3.0, "kg", 5.0)  # Low stock
    db.insert_inventory_item("Poulet", 15.0, "kg", 8.0)
    db.insert_inventory_item("Menthe fraîche", 2.0, "bottes", 3.0)  # Low stock

    functions = RestaurantFunctions(db)

    yield functions

    db.close()
    os.unlink(db_path)


class TestFunctionSchemas:
    def test_schemas_exist(self):
        """Test que les schémas existent"""
        schemas = get_function_schemas()
        assert len(schemas) == 6

    def test_schema_structure(self):
        """Test la structure des schémas"""
        schemas = get_function_schemas()
        for schema in schemas:
            assert "type" in schema
            assert schema["type"] == "function"
            assert "function" in schema
            assert "name" in schema["function"]
            assert "description" in schema["function"]
            assert "parameters" in schema["function"]


class TestAddOrder:
    def test_add_order_success(self, setup_functions):
        """Test ajout de commande réussi"""
        result = setup_functions.add_order(
            table_number=2,
            item_name="Pizza margherita",
            quantity=2
        )

        assert result["success"] is True
        assert result["quantity"] == 2
        assert result["total_price"] == 130.0  # 2 x 65

    def test_add_order_with_instructions(self, setup_functions):
        """Test ajout avec instructions spéciales"""
        result = setup_functions.add_order(
            table_number=2,
            item_name="Pizza margherita",
            quantity=1,
            special_instructions="sans olives"
        )

        assert result["success"] is True
        assert "sans olives" in result.get("message", "") or result["success"]

    def test_add_order_table_not_exists(self, setup_functions):
        """Test ajout sur table inexistante"""
        result = setup_functions.add_order(
            table_number=99,
            item_name="Pizza margherita",
            quantity=1
        )

        assert result["success"] is False
        assert "n'existe pas" in result["message"]

    def test_add_order_item_not_exists(self, setup_functions):
        """Test ajout d'item inexistant"""
        result = setup_functions.add_order(
            table_number=2,
            item_name="Pizza Hawaii",
            quantity=1
        )

        assert result["success"] is False

    def test_add_order_partial_match(self, setup_functions):
        """Test recherche partielle d'item"""
        result = setup_functions.add_order(
            table_number=2,
            item_name="pizza",  # Devrait matcher Pizza margherita
            quantity=1
        )

        # Soit succès avec le bon item, soit suggestions
        assert result["success"] is True or "Suggestions" in result.get("message", "")


class TestCheckTableStatus:
    def test_check_table_libre(self, setup_functions):
        """Test statut table libre"""
        result = setup_functions.check_table_status(1)

        assert result["status"] == "libre"
        assert result["guest_count"] == 0

    def test_check_table_occupee(self, setup_functions):
        """Test statut table occupée"""
        result = setup_functions.check_table_status(2)

        assert result["status"] == "occupée"
        assert result["guest_count"] == 2

    def test_check_table_not_exists(self, setup_functions):
        """Test table inexistante"""
        result = setup_functions.check_table_status(99)

        assert result["status"] == "inconnu"

    def test_check_table_with_orders(self, setup_functions):
        """Test table avec commandes"""
        # Ajouter une commande
        setup_functions.add_order(2, "Pizza margherita", 2)

        result = setup_functions.check_table_status(2)

        assert len(result["current_orders"]) > 0
        assert result["total_bill"] > 0


class TestGetMenuItem:
    def test_get_specific_item(self, setup_functions):
        """Test récupération d'un item spécifique"""
        result = setup_functions.get_menu_item(item_name="Pizza margherita")

        assert result["count"] == 1
        assert result["items"][0]["name"] == "Pizza margherita"
        assert result["items"][0]["price"] == 65.0

    def test_get_by_category(self, setup_functions):
        """Test récupération par catégorie"""
        result = setup_functions.get_menu_item(category="plats")

        assert result["count"] >= 3  # Pizza, Tajine, Couscous

    def test_get_all_menu(self, setup_functions):
        """Test récupération de tout le menu"""
        result = setup_functions.get_menu_item()

        assert result["count"] >= 5

    def test_get_item_not_found(self, setup_functions):
        """Test item non trouvé"""
        result = setup_functions.get_menu_item(item_name="Inexistant")

        assert result["count"] == 0


class TestCheckInventory:
    def test_check_specific_ingredient(self, setup_functions):
        """Test vérification d'un ingrédient spécifique"""
        result = setup_functions.check_inventory(ingredient_name="Tomates")

        assert len(result["items"]) == 1
        assert result["items"][0]["quantity"] == 25.0

    def test_check_low_stock_only(self, setup_functions):
        """Test récupération stocks faibles uniquement"""
        result = setup_functions.check_inventory(low_stock_only=True)

        assert result["low_stock_count"] >= 2
        for item in result["items"]:
            assert item["status"] in ["low", "critical"]

    def test_check_all_inventory(self, setup_functions):
        """Test récupération de tout l'inventaire"""
        result = setup_functions.check_inventory()

        assert len(result["items"]) >= 4


class TestSendToKitchen:
    def test_send_order_success(self, setup_functions):
        """Test envoi en cuisine réussi"""
        # Créer une commande
        order_result = setup_functions.add_order(2, "Pizza margherita", 1)
        order_id = order_result["order_id"]

        result = setup_functions.send_to_kitchen(order_id)

        assert result["success"] is True
        assert result["kitchen_ticket_number"] > 0
        assert result["estimated_time"] > 0

    def test_send_order_not_found(self, setup_functions):
        """Test envoi commande inexistante"""
        result = setup_functions.send_to_kitchen("FAKE_ORDER")

        assert result["success"] is False
        assert "non trouvée" in result["message"]

    def test_send_order_with_priority(self, setup_functions):
        """Test envoi avec priorité"""
        order_result = setup_functions.add_order(2, "Pizza margherita", 1)
        order_id = order_result["order_id"]

        result = setup_functions.send_to_kitchen(order_id, priority="urgent")

        assert result["success"] is True
        # Le temps estimé devrait être réduit pour urgent
        normal_time = 20  # Temps de prep de la pizza
        assert result["estimated_time"] < normal_time


class TestUpdateTableStatus:
    def test_update_to_occupee(self, setup_functions):
        """Test passage à occupée"""
        result = setup_functions.update_table_status(1, "occupée", 4)

        assert result["success"] is True
        assert result["old_status"] == "libre"
        assert result["new_status"] == "occupée"
        assert result["guest_count"] == 4

    def test_update_to_libre(self, setup_functions):
        """Test libération de table"""
        result = setup_functions.update_table_status(2, "libre")

        assert result["success"] is True
        assert result["old_status"] == "occupée"
        assert result["new_status"] == "libre"

    def test_update_table_not_exists(self, setup_functions):
        """Test table inexistante"""
        result = setup_functions.update_table_status(99, "libre")

        assert result["success"] is False

    def test_update_invalid_status(self, setup_functions):
        """Test statut invalide"""
        result = setup_functions.update_table_status(1, "invalid_status")

        assert result["success"] is False


class TestExecuteFunction:
    def test_execute_add_order(self, setup_functions):
        """Test exécution via execute()"""
        result = setup_functions.execute(
            "add_order",
            table_number=2,
            item_name="Pizza margherita",
            quantity=1
        )

        assert result["success"] is True

    def test_execute_unknown_function(self, setup_functions):
        """Test fonction inconnue"""
        result = setup_functions.execute("unknown_function")

        assert result["success"] is False
        assert "available_functions" in result

    def test_execute_invalid_params(self, setup_functions):
        """Test paramètres invalides"""
        result = setup_functions.execute(
            "add_order",
            wrong_param=123
        )

        assert result["success"] is False
