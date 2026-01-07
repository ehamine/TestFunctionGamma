"""Pydantic models for RestoFlow MVP"""

from datetime import datetime
from enum import Enum
from typing import Optional
from pydantic import BaseModel, Field


class TableStatus(str, Enum):
    """Status possibles pour une table"""
    LIBRE = "libre"
    OCCUPEE = "occupée"
    RESERVEE = "réservée"
    A_NETTOYER = "à_nettoyer"


class OrderStatus(str, Enum):
    """Status possibles pour une commande"""
    PENDING = "pending"
    SENT_TO_KITCHEN = "sent_to_kitchen"
    PREPARING = "preparing"
    READY = "ready"
    SERVED = "served"


class MenuCategory(str, Enum):
    """Catégories du menu"""
    ENTREES = "entrées"
    PLATS = "plats"
    DESSERTS = "desserts"
    BOISSONS = "boissons"


class InventoryStatus(str, Enum):
    """Status du stock"""
    OK = "ok"
    LOW = "low"
    CRITICAL = "critical"


class Priority(str, Enum):
    """Priorités pour les commandes"""
    NORMAL = "normal"
    URGENT = "urgent"
    VIP = "vip"


# ============= Input Models =============

class AddOrderInput(BaseModel):
    """Input pour add_order"""
    table_number: int = Field(..., ge=1, le=20, description="Numéro de la table (1-20)")
    item_name: str = Field(..., min_length=1, description="Nom exact du plat")
    quantity: int = Field(..., gt=0, description="Quantité commandée (>0)")
    special_instructions: str = Field(default="", description="Instructions spéciales")


class CheckTableStatusInput(BaseModel):
    """Input pour check_table_status"""
    table_number: int = Field(..., ge=1, le=20, description="Numéro de la table (1-20)")


class GetMenuItemInput(BaseModel):
    """Input pour get_menu_item"""
    item_name: str = Field(default="", description="Nom du plat (optionnel)")
    category: str = Field(default="", description="Catégorie du menu (optionnel)")


class CheckInventoryInput(BaseModel):
    """Input pour check_inventory"""
    ingredient_name: str = Field(default="", description="Nom de l'ingrédient (optionnel)")
    low_stock_only: bool = Field(default=False, description="Retourner uniquement les stocks faibles")


class SendToKitchenInput(BaseModel):
    """Input pour send_to_kitchen"""
    order_id: str = Field(..., description="ID de la commande")
    priority: Priority = Field(default=Priority.NORMAL, description="Priorité (normal, urgent, vip)")


class UpdateTableStatusInput(BaseModel):
    """Input pour update_table_status"""
    table_number: int = Field(..., ge=1, le=20, description="Numéro de la table (1-20)")
    new_status: TableStatus = Field(..., description="Nouveau statut")
    guest_count: int = Field(default=0, ge=0, description="Nombre de clients")


# ============= Output Models =============

class AddOrderOutput(BaseModel):
    """Output pour add_order"""
    success: bool
    order_id: str
    table_number: int
    item: str
    quantity: int
    total_price: float
    message: str


class OrderInfo(BaseModel):
    """Info d'une commande dans une table"""
    order_id: str
    item: str
    quantity: int
    status: OrderStatus
    price: float


class CheckTableStatusOutput(BaseModel):
    """Output pour check_table_status"""
    table_number: int
    status: TableStatus
    current_orders: list[OrderInfo]
    total_bill: float
    seated_at: Optional[str]
    guest_count: int


class MenuItem(BaseModel):
    """Item du menu"""
    name: str
    category: MenuCategory
    price: float
    description: str
    available: bool
    preparation_time: int


class GetMenuItemOutput(BaseModel):
    """Output pour get_menu_item"""
    items: list[MenuItem]
    count: int


class InventoryItem(BaseModel):
    """Item d'inventaire"""
    ingredient: str
    quantity: float
    unit: str
    minimum_threshold: float
    status: InventoryStatus
    last_updated: str


class CheckInventoryOutput(BaseModel):
    """Output pour check_inventory"""
    items: list[InventoryItem]
    low_stock_count: int


class SendToKitchenOutput(BaseModel):
    """Output pour send_to_kitchen"""
    success: bool
    order_id: str
    kitchen_ticket_number: int
    estimated_time: int
    status: str
    message: str


class UpdateTableStatusOutput(BaseModel):
    """Output pour update_table_status"""
    success: bool
    table_number: int
    old_status: TableStatus
    new_status: TableStatus
    guest_count: int
    message: str


# ============= Database Models =============

class Table(BaseModel):
    """Modèle de table pour la DB"""
    table_number: int
    status: TableStatus
    guest_count: int = 0
    seated_at: Optional[datetime] = None
    server_name: Optional[str] = None


class MenuItemDB(BaseModel):
    """Modèle de menu item pour la DB"""
    item_id: Optional[int] = None
    name: str
    category: MenuCategory
    price: float
    description: str
    available: bool = True
    preparation_time: int


class InventoryItemDB(BaseModel):
    """Modèle d'inventaire pour la DB"""
    ingredient_id: Optional[int] = None
    name: str
    quantity: float
    unit: str
    minimum_threshold: float
    last_updated: Optional[datetime] = None


class Order(BaseModel):
    """Modèle de commande pour la DB"""
    order_id: str
    table_number: int
    item_name: str
    quantity: int
    special_instructions: str = ""
    status: OrderStatus = OrderStatus.PENDING
    created_at: Optional[datetime] = None
    sent_to_kitchen_at: Optional[datetime] = None


# ============= Test Result Models =============

class TestResult(BaseModel):
    """Résultat d'un test"""
    test_id: str
    category: str
    input: str
    language: str
    expected_functions: list[str]
    actual_functions: list[str]
    expected_params: dict
    actual_params: dict
    success: bool
    success_type: str  # "complete", "partial", "failed"
    inference_time_ms: float
    execution_time_ms: float
    total_time_ms: float
    tokens_used: int
    errors: list[str]
    notes: str = ""
