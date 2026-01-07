"""Agent Controller for RestoFlow MVP - FunctionGemma integration"""

import json
import os
import time
from typing import Optional

import ollama
from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from .database import Database
from .functions import RestaurantFunctions, get_function_schemas

load_dotenv()

console = Console()


class RestoFlowAgent:
    """Agent principal pour RestoFlow utilisant FunctionGemma via Ollama"""

    def __init__(self, model: str = None, db: Optional[Database] = None):
        """
        Initialise l'agent.

        Args:
            model: Nom du modèle Ollama (défaut: functiongemma)
            db: Instance Database (optionnelle)
        """
        self.model = model or os.getenv("MODEL_NAME", "functiongemma")
        self.ollama_host = os.getenv("OLLAMA_HOST", "http://localhost:11434")

        # Initialiser la DB et les fonctions
        self.db = db if db else Database()
        self.db.connect()
        self.functions = RestaurantFunctions(self.db)

        # Schémas pour le function calling
        self.tool_schemas = get_function_schemas()

        # Métriques
        self.metrics = {
            "total_requests": 0,
            "successful_calls": 0,
            "failed_calls": 0,
            "total_inference_time_ms": 0,
            "total_execution_time_ms": 0,
            "total_tokens": 0,
        }

        # Historique de conversation
        self.conversation_history = []

        # System prompt
        self.system_prompt = """Tu es un assistant pour un restaurant marocain appelé RestoFlow.
Tu aides le personnel à gérer les commandes, les tables et l'inventaire.

Tu peux:
- Ajouter des commandes pour les tables
- Vérifier le statut des tables
- Consulter le menu et les prix
- Vérifier le stock d'ingrédients
- Envoyer des commandes en cuisine
- Mettre à jour le statut des tables

Utilise les fonctions disponibles pour répondre aux demandes.
Réponds toujours en français de manière concise et professionnelle.
"""

    def process_query(self, user_input: str) -> dict:
        """
        Traite une requête utilisateur.

        Args:
            user_input: La requête en langage naturel

        Returns:
            dict: Résultat contenant success, results, metrics, response
        """
        self.metrics["total_requests"] += 1
        start_time = time.time()

        # Préparer les messages
        messages = [
            {"role": "system", "content": self.system_prompt}
        ]

        # Ajouter l'historique (limité aux 10 derniers échanges)
        for msg in self.conversation_history[-10:]:
            messages.append(msg)

        # Ajouter la nouvelle requête
        messages.append({"role": "user", "content": user_input})

        try:
            # Appel à Ollama avec les tools
            inference_start = time.time()
            response = ollama.chat(
                model=self.model,
                messages=messages,
                tools=self.tool_schemas
            )
            inference_time_ms = (time.time() - inference_start) * 1000
            self.metrics["total_inference_time_ms"] += inference_time_ms

            # Extraire les métriques
            tokens_used = response.get("prompt_eval_count", 0) + response.get("eval_count", 0)
            self.metrics["total_tokens"] += tokens_used

            # Traiter les tool calls
            results = []
            execution_time_ms = 0

            if response.message.tool_calls:
                for tool_call in response.message.tool_calls:
                    exec_start = time.time()
                    result = self._execute_function(tool_call)
                    exec_time = (time.time() - exec_start) * 1000
                    execution_time_ms += exec_time
                    results.append({
                        "function": tool_call.function.name,
                        "arguments": tool_call.function.arguments,
                        "result": result,
                        "execution_time_ms": exec_time
                    })

                self.metrics["total_execution_time_ms"] += execution_time_ms
                self.metrics["successful_calls"] += len(results)

            total_time_ms = (time.time() - start_time) * 1000

            # Générer la réponse textuelle
            text_response = self._format_response(results, response.message.content)

            # Sauvegarder dans l'historique
            self.conversation_history.append({"role": "user", "content": user_input})
            self.conversation_history.append({"role": "assistant", "content": text_response})

            return {
                "success": True,
                "results": results,
                "response": text_response,
                "raw_content": response.message.content,
                "metrics": {
                    "inference_time_ms": inference_time_ms,
                    "execution_time_ms": execution_time_ms,
                    "total_time_ms": total_time_ms,
                    "tokens_used": tokens_used,
                    "functions_called": len(results)
                }
            }

        except ollama.ResponseError as e:
            self.metrics["failed_calls"] += 1
            return {
                "success": False,
                "results": [],
                "response": f"Erreur Ollama: {str(e)}",
                "metrics": {
                    "total_time_ms": (time.time() - start_time) * 1000,
                    "error": str(e)
                }
            }
        except Exception as e:
            self.metrics["failed_calls"] += 1
            return {
                "success": False,
                "results": [],
                "response": f"Erreur: {str(e)}",
                "metrics": {
                    "total_time_ms": (time.time() - start_time) * 1000,
                    "error": str(e)
                }
            }

    def _execute_function(self, tool_call) -> dict:
        """
        Exécute une fonction à partir d'un tool_call.

        Args:
            tool_call: L'appel de fonction depuis Ollama

        Returns:
            dict: Résultat de l'exécution
        """
        function_name = tool_call.function.name
        arguments = tool_call.function.arguments

        # Si arguments est une string JSON, la parser
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except json.JSONDecodeError:
                return {
                    "success": False,
                    "error": f"Arguments JSON invalides: {arguments}"
                }

        return self.functions.execute(function_name, **arguments)

    def _format_response(self, results: list, raw_content: str = "") -> str:
        """
        Formate la réponse pour l'utilisateur.

        Args:
            results: Liste des résultats des fonctions
            raw_content: Contenu brut de la réponse du modèle

        Returns:
            str: Réponse formatée
        """
        if not results:
            return raw_content or "Je n'ai pas compris la demande. Pouvez-vous reformuler?"

        response_parts = []

        for r in results:
            func_name = r["function"]
            result = r["result"]

            if func_name == "add_order":
                if result.get("success"):
                    response_parts.append(
                        f"✓ Commande ajoutée: {result['quantity']}x {result['item']} "
                        f"pour table {result['table_number']} "
                        f"(Total: {result['total_price']:.2f} DH)"
                    )
                else:
                    response_parts.append(f"✗ {result.get('message', 'Erreur')}")

            elif func_name == "check_table_status":
                status = result.get("status", "inconnu")
                table_num = result.get("table_number")
                guest_count = result.get("guest_count", 0)
                total = result.get("total_bill", 0)
                orders = result.get("current_orders", [])

                response_parts.append(
                    f"Table {table_num}: {status}"
                    + (f" ({guest_count} personnes)" if guest_count > 0 else "")
                )
                if orders:
                    response_parts.append(f"  Commandes: {len(orders)}")
                    response_parts.append(f"  Addition: {total:.2f} DH")

            elif func_name == "get_menu_item":
                items = result.get("items", [])
                count = result.get("count", 0)
                if items:
                    if count == 1:
                        item = items[0]
                        response_parts.append(
                            f"{item['name']} ({item['category']}): {item['price']:.2f} DH"
                            f"\n  {item['description']}"
                            f"\n  Temps de préparation: {item['preparation_time']} min"
                        )
                    else:
                        response_parts.append(f"Menu ({count} items):")
                        for item in items[:5]:
                            response_parts.append(
                                f"  - {item['name']}: {item['price']:.2f} DH"
                            )
                        if count > 5:
                            response_parts.append(f"  ... et {count - 5} autres")
                else:
                    response_parts.append("Aucun item trouvé au menu")

            elif func_name == "check_inventory":
                items = result.get("items", [])
                low_count = result.get("low_stock_count", 0)
                if items:
                    if len(items) == 1:
                        item = items[0]
                        response_parts.append(
                            f"{item['ingredient']}: {item['quantity']} {item['unit']} "
                            f"(statut: {item['status']})"
                        )
                    else:
                        response_parts.append(f"Inventaire ({len(items)} items):")
                        for item in items[:5]:
                            status_icon = "⚠️" if item["status"] != "ok" else "✓"
                            response_parts.append(
                                f"  {status_icon} {item['ingredient']}: "
                                f"{item['quantity']} {item['unit']}"
                            )
                        if low_count > 0:
                            response_parts.append(f"  ⚠️ {low_count} items en stock faible")
                else:
                    response_parts.append("Aucun ingrédient trouvé")

            elif func_name == "send_to_kitchen":
                if result.get("success"):
                    response_parts.append(
                        f"✓ Commande envoyée en cuisine - "
                        f"Ticket #{result['kitchen_ticket_number']}"
                        f"\n  Temps estimé: {result['estimated_time']} min"
                    )
                else:
                    response_parts.append(f"✗ {result.get('message', 'Erreur')}")

            elif func_name == "update_table_status":
                if result.get("success"):
                    response_parts.append(
                        f"✓ Table {result['table_number']}: "
                        f"{result['old_status']} → {result['new_status']}"
                    )
                else:
                    response_parts.append(f"✗ {result.get('message', 'Erreur')}")

            else:
                response_parts.append(f"{func_name}: {json.dumps(result, ensure_ascii=False)}")

        return "\n".join(response_parts)

    def get_metrics(self) -> dict:
        """Retourne les métriques cumulées"""
        avg_inference = 0
        avg_execution = 0

        if self.metrics["total_requests"] > 0:
            avg_inference = (
                self.metrics["total_inference_time_ms"] /
                self.metrics["total_requests"]
            )
        if self.metrics["successful_calls"] > 0:
            avg_execution = (
                self.metrics["total_execution_time_ms"] /
                self.metrics["successful_calls"]
            )

        return {
            **self.metrics,
            "avg_inference_time_ms": avg_inference,
            "avg_execution_time_ms": avg_execution,
        }

    def clear_history(self):
        """Efface l'historique de conversation"""
        self.conversation_history = []

    def display_result(self, result: dict):
        """Affiche le résultat de manière formatée avec Rich"""
        if result["success"]:
            console.print(Panel(
                result["response"],
                title="[green]Réponse[/green]",
                border_style="green"
            ))
        else:
            console.print(Panel(
                result["response"],
                title="[red]Erreur[/red]",
                border_style="red"
            ))

        # Afficher les métriques si disponibles
        metrics = result.get("metrics", {})
        if metrics:
            table = Table(title="Métriques", show_header=False)
            table.add_column("Métrique", style="cyan")
            table.add_column("Valeur", style="magenta")

            if "inference_time_ms" in metrics:
                table.add_row("Inference", f"{metrics['inference_time_ms']:.1f} ms")
            if "execution_time_ms" in metrics:
                table.add_row("Exécution", f"{metrics['execution_time_ms']:.1f} ms")
            if "total_time_ms" in metrics:
                table.add_row("Total", f"{metrics['total_time_ms']:.1f} ms")
            if "functions_called" in metrics:
                table.add_row("Fonctions", str(metrics["functions_called"]))

            console.print(table)


def run_cli():
    """Lance l'interface CLI interactive"""
    console.print(Panel(
        "[bold blue]RestoFlow MVP[/bold blue]\n"
        "Agent de gestion restaurant avec FunctionGemma",
        title="Bienvenue",
        border_style="blue"
    ))

    try:
        agent = RestoFlowAgent()
        console.print(f"[green]✓[/green] Modèle chargé: {agent.model}")
        console.print("[dim]Tapez 'quit' pour quitter, 'clear' pour effacer l'historique[/dim]\n")

        while True:
            try:
                user_input = console.input("[bold cyan]Vous:[/bold cyan] ").strip()

                if not user_input:
                    continue

                if user_input.lower() in ["quit", "exit", "q"]:
                    console.print("\n[yellow]Au revoir![/yellow]")
                    break

                if user_input.lower() == "clear":
                    agent.clear_history()
                    console.print("[dim]Historique effacé[/dim]\n")
                    continue

                if user_input.lower() == "metrics":
                    metrics = agent.get_metrics()
                    table = Table(title="Métriques globales")
                    table.add_column("Métrique", style="cyan")
                    table.add_column("Valeur", style="magenta")
                    for key, value in metrics.items():
                        if isinstance(value, float):
                            table.add_row(key, f"{value:.2f}")
                        else:
                            table.add_row(key, str(value))
                    console.print(table)
                    continue

                # Traiter la requête
                result = agent.process_query(user_input)
                console.print()
                agent.display_result(result)
                console.print()

            except KeyboardInterrupt:
                console.print("\n[yellow]Interruption...[/yellow]")
                break

    except ollama.ResponseError as e:
        console.print(f"[red]Erreur Ollama:[/red] {e}")
        console.print("[dim]Vérifiez que Ollama est lancé et que le modèle est disponible[/dim]")
    except Exception as e:
        console.print(f"[red]Erreur:[/red] {e}")
        raise


if __name__ == "__main__":
    run_cli()
