"""Restaurant functions for RestoFlow MVP"""

import uuid
from datetime import datetime
from typing import Optional

from .database import Database
from .models import (
    InventoryStatus,
    OrderStatus,
    TableStatus,
)


# ============= Schémas JSON pour Ollama Tools =============

FUNCTION_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "add_order",
            "description": "Ajoute une commande pour une table spécifique du restaurant. "
                          "Utilisez cette fonction quand un client veut commander un plat.",
            "parameters": {
                "type": "object",
                "properties": {
                    "table_number": {
                        "type": "integer",
                        "description": "Numéro de la table (entre 1 et 20)",
                        "minimum": 1,
                        "maximum": 20
                    },
                    "item_name": {
                        "type": "string",
                        "description": "Nom exact du plat à commander (ex: 'Pizza margherita', 'Tajine poulet', 'Couscous royal')"
                    },
                    "quantity": {
                        "type": "integer",
                        "description": "Quantité à commander (doit être supérieur à 0)",
                        "minimum": 1
                    },
                    "special_instructions": {
                        "type": "string",
                        "description": "Instructions spéciales pour la commande (ex: 'sans oignons', 'bien cuit')",
                        "default": ""
                    }
                },
                "required": ["table_number", "item_name", "quantity"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "check_table_status",
            "description": "Vérifie le statut actuel d'une table: si elle est libre, occupée, "
                          "réservée ou à nettoyer. Retourne aussi les commandes en cours.",
            "parameters": {
                "type": "object",
                "properties": {
                    "table_number": {
                        "type": "integer",
                        "description": "Numéro de la table à vérifier (entre 1 et 20)",
                        "minimum": 1,
                        "maximum": 20
                    }
                },
                "required": ["table_number"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_menu_item",
            "description": "Récupère les informations d'un plat ou d'une catégorie du menu. "
                          "Utilisez pour connaître le prix, la disponibilité ou lister les plats.",
            "parameters": {
                "type": "object",
                "properties": {
                    "item_name": {
                        "type": "string",
                        "description": "Nom du plat à rechercher (optionnel si category est fournie)",
                        "default": ""
                    },
                    "category": {
                        "type": "string",
                        "description": "Catégorie du menu: 'entrées', 'plats', 'desserts', ou 'boissons'",
                        "enum": ["entrées", "plats", "desserts", "boissons", ""],
                        "default": ""
                    }
                },
                "required": []
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "check_inventory",
            "description": "Vérifie le stock d'ingrédients dans l'inventaire. "
                          "Peut rechercher un ingrédient spécifique ou lister les stocks faibles.",
            "parameters": {
                "type": "object",
                "properties": {
                    "ingredient_name": {
                        "type": "string",
                        "description": "Nom de l'ingrédient à vérifier (ex: 'mozzarella', 'poulet')",
                        "default": ""
                    },
                    "low_stock_only": {
                        "type": "boolean",
                        "description": "Si true, retourne uniquement les ingrédients en stock faible",
                        "default": False
                    }
                },
                "required": []
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "send_to_kitchen",
            "description": "Envoie une commande validée en cuisine pour préparation. "
                          "Génère un ticket cuisine avec numéro et temps estimé.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {
                        "type": "string",
                        "description": "ID de la commande à envoyer en cuisine"
                    },
                    "priority": {
                        "type": "string",
                        "description": "Priorité de la commande",
                        "enum": ["normal", "urgent", "vip"],
                        "default": "normal"
                    }
                },
                "required": ["order_id"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "update_table_status",
            "description": "Met à jour le statut d'une table. "
                          "Utilisez pour marquer une table comme libre, occupée, réservée ou à nettoyer.",
            "parameters": {
                "type": "object",
                "properties": {
                    "table_number": {
                        "type": "integer",
                        "description": "Numéro de la table (entre 1 et 20)",
                        "minimum": 1,
                        "maximum": 20
                    },
                    "new_status": {
                        "type": "string",
                        "description": "Nouveau statut de la table",
                        "enum": ["libre", "occupée", "réservée", "à_nettoyer"]
                    },
                    "guest_count": {
                        "type": "integer",
                        "description": "Nombre de clients (utilisé si statut = 'occupée')",
                        "minimum": 0,
                        "default": 0
                    }
                },
                "required": ["table_number", "new_status"]
            }
        }
    }
]


class RestaurantFunctions:
    """Classe regroupant les 6 fonctions restaurant"""

    def __init__(self, db: Optional[Database] = None):
        """
        Initialise les fonctions avec une connexion DB.

        Args:
            db: Instance Database. Si None, en crée une nouvelle.
        """
        self.db = db if db else Database()
        self._ensure_connected()

    def _ensure_connected(self):
        """S'assure que la DB est connectée"""
        if self.db.conn is None:
            self.db.connect()

    def add_order(self, table_number: int, item_name: str, quantity: int,
                  special_instructions: str = "") -> dict:
        """
        Ajoute une commande pour une table spécifique.

        Args:
            table_number: Numéro de la table (1-20)
            item_name: Nom exact du plat (doit exister dans le menu)
            quantity: Quantité commandée (>0)
            special_instructions: Instructions spéciales (ex: "sans oignons")

        Returns:
            dict: Résultat avec success, order_id, total_price, etc.
        """
        # Vérifier que la table existe
        table = self.db.get_table(table_number)
        if not table:
            return {
                "success": False,
                "order_id": "",
                "table_number": table_number,
                "item": item_name,
                "quantity": quantity,
                "total_price": 0.0,
                "message": f"La table {table_number} n'existe pas"
            }

        # Vérifier que l'item existe au menu
        menu_item = self.db.get_menu_item(item_name)
        if not menu_item:
            # Essayer une recherche partielle
            similar_items = self.db.search_menu_item(item_name)

            # Si pas de résultat, essayer sans le 's' final (pluriel)
            if not similar_items and item_name.endswith('s'):
                similar_items = self.db.search_menu_item(item_name[:-1])

            # Si un seul résultat proche, l'utiliser directement
            if len(similar_items) == 1:
                menu_item = similar_items[0]
            elif similar_items:
                suggestions = [item["name"] for item in similar_items[:3]]
                return {
                    "success": False,
                    "order_id": "",
                    "table_number": table_number,
                    "item": item_name,
                    "quantity": quantity,
                    "total_price": 0.0,
                    "message": f"'{item_name}' non trouvé. Suggestions: {', '.join(suggestions)}"
                }
            return {
                "success": False,
                "order_id": "",
                "table_number": table_number,
                "item": item_name,
                "quantity": quantity,
                "total_price": 0.0,
                "message": f"'{item_name}' n'existe pas au menu"
            }

        # Vérifier la disponibilité
        if not menu_item.get("available", True):
            return {
                "success": False,
                "order_id": "",
                "table_number": table_number,
                "item": item_name,
                "quantity": quantity,
                "total_price": 0.0,
                "message": f"'{menu_item['name']}' n'est pas disponible actuellement"
            }

        # Générer l'order_id
        order_id = f"ORD_{datetime.now().strftime('%Y%m%d%H%M%S')}_{uuid.uuid4().hex[:6].upper()}"

        # Insérer la commande
        success = self.db.insert_order(
            order_id=order_id,
            table_number=table_number,
            item_name=menu_item["name"],  # Utiliser le nom exact du menu
            quantity=quantity,
            special_instructions=special_instructions
        )

        if success:
            total_price = menu_item["price"] * quantity
            return {
                "success": True,
                "order_id": order_id,
                "table_number": table_number,
                "item": menu_item["name"],
                "quantity": quantity,
                "total_price": total_price,
                "message": f"Commande ajoutée: {quantity}x {menu_item['name']} pour table {table_number}"
            }
        else:
            return {
                "success": False,
                "order_id": "",
                "table_number": table_number,
                "item": item_name,
                "quantity": quantity,
                "total_price": 0.0,
                "message": "Erreur lors de l'insertion de la commande"
            }

    def check_table_status(self, table_number: int) -> dict:
        """
        Vérifie le statut actuel d'une table.

        Args:
            table_number: Numéro de la table (1-20)

        Returns:
            dict: Statut de la table, commandes en cours, addition totale
        """
        table = self.db.get_table(table_number)
        if not table:
            return {
                "table_number": table_number,
                "status": "inconnu",
                "current_orders": [],
                "total_bill": 0.0,
                "seated_at": None,
                "guest_count": 0,
                "message": f"La table {table_number} n'existe pas"
            }

        # Récupérer les commandes en cours
        orders = self.db.get_orders_for_table(table_number)
        current_orders = []
        for order in orders:
            current_orders.append({
                "order_id": order["order_id"],
                "item": order["item_name"],
                "quantity": order["quantity"],
                "status": order["status"],
                "price": order.get("price", 0) * order["quantity"]
            })

        # Calculer l'addition
        total_bill = self.db.get_table_bill(table_number)

        return {
            "table_number": table_number,
            "status": table["status"],
            "current_orders": current_orders,
            "total_bill": total_bill,
            "seated_at": table.get("seated_at"),
            "guest_count": table.get("guest_count", 0)
        }

    def get_menu_item(self, item_name: str = "", category: str = "") -> dict:
        """
        Récupère les informations d'un plat ou d'une catégorie du menu.

        Args:
            item_name: Nom du plat (optionnel si category fournie)
            category: Catégorie (entrées, plats, desserts, boissons)

        Returns:
            dict: Liste des items correspondants
        """
        items = []

        if item_name:
            # Recherche par nom
            menu_item = self.db.get_menu_item(item_name)
            if menu_item:
                items = [menu_item]
            else:
                # Recherche partielle
                items = self.db.search_menu_item(item_name)

        elif category:
            # Recherche par catégorie
            items = self.db.get_menu_by_category(category)

        else:
            # Tout le menu
            items = self.db.get_all_menu_items()

        formatted_items = []
        for item in items:
            formatted_items.append({
                "name": item["name"],
                "category": item["category"],
                "price": item["price"],
                "description": item["description"],
                "available": bool(item.get("available", True)),
                "preparation_time": item.get("preparation_time", 15)
            })

        return {
            "items": formatted_items,
            "count": len(formatted_items)
        }

    def check_inventory(self, ingredient_name: str = "",
                        low_stock_only: bool = False) -> dict:
        """
        Vérifie le stock d'ingrédients.

        Args:
            ingredient_name: Nom de l'ingrédient (optionnel)
            low_stock_only: Si True, ne retourne que les stocks faibles

        Returns:
            dict: Liste des items d'inventaire avec leur statut
        """
        items = []

        if ingredient_name:
            # Recherche spécifique
            item = self.db.get_ingredient(ingredient_name)
            if item:
                items = [item]
        elif low_stock_only:
            # Uniquement les stocks faibles
            items = self.db.get_low_stock_items()
        else:
            # Tout l'inventaire
            items = self.db.get_all_inventory()

        formatted_items = []
        low_stock_count = 0

        for item in items:
            quantity = item["quantity"]
            threshold = item["minimum_threshold"]

            # Déterminer le statut
            if quantity <= threshold * 0.5:
                status = InventoryStatus.CRITICAL.value
                low_stock_count += 1
            elif quantity <= threshold:
                status = InventoryStatus.LOW.value
                low_stock_count += 1
            else:
                status = InventoryStatus.OK.value

            formatted_items.append({
                "ingredient": item["name"],
                "quantity": quantity,
                "unit": item["unit"],
                "minimum_threshold": threshold,
                "status": status,
                "last_updated": item.get("last_updated", "")
            })

        return {
            "items": formatted_items,
            "low_stock_count": low_stock_count
        }

    def send_to_kitchen(self, order_id: str, priority: str = "normal") -> dict:
        """
        Envoie une commande validée en cuisine.

        Args:
            order_id: ID de la commande
            priority: Priorité (normal, urgent, vip)

        Returns:
            dict: Résultat avec ticket_number, temps estimé, etc.
        """
        # Vérifier que la commande existe
        order = self.db.get_order(order_id)
        if not order:
            return {
                "success": False,
                "order_id": order_id,
                "kitchen_ticket_number": 0,
                "estimated_time": 0,
                "status": "error",
                "message": f"Commande {order_id} non trouvée"
            }

        # Vérifier que la commande est en pending
        if order["status"] != "pending":
            return {
                "success": False,
                "order_id": order_id,
                "kitchen_ticket_number": 0,
                "estimated_time": 0,
                "status": order["status"],
                "message": f"Commande déjà traitée (statut: {order['status']})"
            }

        # Créer le ticket cuisine
        ticket_number = self.db.create_kitchen_ticket(order_id, priority)

        # Mettre à jour le statut de la commande
        self.db.update_order_status(order_id, "sent_to_kitchen")

        # Calculer le temps estimé (basé sur le menu item)
        menu_item = self.db.get_menu_item(order["item_name"])
        base_time = menu_item.get("preparation_time", 20) if menu_item else 20

        # Ajuster selon la priorité
        if priority == "urgent":
            estimated_time = int(base_time * 0.7)
        elif priority == "vip":
            estimated_time = int(base_time * 0.8)
        else:
            estimated_time = base_time

        return {
            "success": True,
            "order_id": order_id,
            "kitchen_ticket_number": ticket_number,
            "estimated_time": estimated_time,
            "status": "sent_to_kitchen",
            "message": f"Commande envoyée en cuisine - Ticket #{ticket_number}"
        }

    def update_table_status(self, table_number: int, new_status: str,
                            guest_count: int = 0) -> dict:
        """
        Met à jour le statut d'une table.

        Args:
            table_number: Numéro de la table (1-20)
            new_status: Nouveau statut (libre, occupée, réservée, à_nettoyer)
            guest_count: Nombre de clients (si occupée)

        Returns:
            dict: Résultat avec ancien et nouveau statut
        """
        # Valider le statut
        valid_statuses = ["libre", "occupée", "réservée", "à_nettoyer"]
        if new_status not in valid_statuses:
            return {
                "success": False,
                "table_number": table_number,
                "old_status": "",
                "new_status": new_status,
                "guest_count": guest_count,
                "message": f"Statut invalide. Valeurs possibles: {', '.join(valid_statuses)}"
            }

        # Mettre à jour
        old_status = self.db.update_table_status(table_number, new_status, guest_count)

        if old_status is None:
            return {
                "success": False,
                "table_number": table_number,
                "old_status": "",
                "new_status": new_status,
                "guest_count": guest_count,
                "message": f"La table {table_number} n'existe pas"
            }

        return {
            "success": True,
            "table_number": table_number,
            "old_status": old_status,
            "new_status": new_status,
            "guest_count": guest_count,
            "message": f"Table {table_number}: {old_status} -> {new_status}"
        }

    def execute(self, function_name: str, **kwargs) -> dict:
        """
        Exécute une fonction par son nom.

        Args:
            function_name: Nom de la fonction à exécuter
            **kwargs: Paramètres de la fonction

        Returns:
            dict: Résultat de la fonction
        """
        functions_map = {
            "add_order": self.add_order,
            "check_table_status": self.check_table_status,
            "get_menu_item": self.get_menu_item,
            "check_inventory": self.check_inventory,
            "send_to_kitchen": self.send_to_kitchen,
            "update_table_status": self.update_table_status,
        }

        func = functions_map.get(function_name)
        if func is None:
            return {
                "success": False,
                "error": f"Fonction inconnue: {function_name}",
                "available_functions": list(functions_map.keys())
            }

        try:
            return func(**kwargs)
        except TypeError as e:
            return {
                "success": False,
                "error": f"Paramètres invalides pour {function_name}: {str(e)}"
            }
        except Exception as e:
            return {
                "success": False,
                "error": f"Erreur lors de l'exécution de {function_name}: {str(e)}"
            }


def get_function_schemas() -> list:
    """Retourne les schémas JSON des fonctions pour Ollama"""
    return FUNCTION_SCHEMAS
