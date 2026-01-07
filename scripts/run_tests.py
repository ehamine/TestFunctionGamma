#!/usr/bin/env python3
"""Script d'exécution des tests sur le dataset complet"""

import argparse
import json
import sys
import time
from pathlib import Path

# Ajouter src au path
sys.path.insert(0, str(Path(__file__).parent.parent))

from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn
from rich.table import Table
from rich.panel import Panel

from src.agent import RestoFlowAgent
from src.database import Database
from src.utils import calculate_metrics, save_results, generate_report

console = Console()


def load_dataset(path: str) -> list:
    """Charge le dataset de test"""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def evaluate_result(test_case: dict, agent_result: dict) -> dict:
    """
    Évalue le résultat de l'agent par rapport aux attentes.

    Returns:
        dict: Résultat d'évaluation avec success, success_type, etc.
    """
    expected_functions = set(test_case.get("expected_functions", []))
    actual_functions = set()

    # Extraire les fonctions appelées
    for result in agent_result.get("results", []):
        func_name = result.get("function", "")
        if func_name:
            actual_functions.add(func_name)

    # Évaluer le succès
    if not expected_functions:
        # Cas ambigus ou conversationnels - pas d'attente spécifique
        success = True
        success_type = "no_expectation"
    elif expected_functions == actual_functions:
        success = True
        success_type = "complete"
    elif actual_functions & expected_functions:  # Au moins une fonction commune
        overlap = len(actual_functions & expected_functions)
        total = len(expected_functions)
        if overlap >= total / 2:
            success = True
            success_type = "partial"
        else:
            success = False
            success_type = "failed"
    else:
        success = False
        success_type = "failed"

    # Vérifier les paramètres si succès et paramètres attendus
    param_match = True
    if success and test_case.get("expected_params"):
        expected_params = test_case["expected_params"]
        for result in agent_result.get("results", []):
            actual_args = result.get("arguments", {})
            for key, expected_val in expected_params.items():
                actual_val = actual_args.get(key)
                if actual_val is not None and actual_val != expected_val:
                    # Comparaison insensible à la casse pour les strings
                    if isinstance(expected_val, str) and isinstance(actual_val, str):
                        if expected_val.lower() != actual_val.lower():
                            param_match = False
                    else:
                        param_match = False

    return {
        "test_id": test_case["test_id"],
        "category": test_case["category"],
        "input": test_case["input"],
        "language": test_case["language"],
        "expected_functions": list(expected_functions),
        "actual_functions": list(actual_functions),
        "expected_params": test_case.get("expected_params", {}),
        "actual_params": {r["function"]: r.get("arguments", {})
                         for r in agent_result.get("results", [])},
        "success": success,
        "success_type": success_type,
        "param_match": param_match,
        "inference_time_ms": agent_result.get("metrics", {}).get("inference_time_ms", 0),
        "execution_time_ms": agent_result.get("metrics", {}).get("execution_time_ms", 0),
        "total_time_ms": agent_result.get("metrics", {}).get("total_time_ms", 0),
        "tokens_used": agent_result.get("metrics", {}).get("tokens_used", 0),
        "errors": [agent_result["response"]] if not agent_result.get("success") else [],
        "response": agent_result.get("response", ""),
        "notes": test_case.get("notes", "")
    }


def run_tests(dataset_path: str, output_dir: str = "results",
              limit: int = None, category: str = None,
              verbose: bool = False) -> dict:
    """
    Exécute les tests sur le dataset.

    Args:
        dataset_path: Chemin vers le fichier de test
        output_dir: Dossier de sortie
        limit: Nombre max de tests à exécuter
        category: Catégorie à tester (optionnel)
        verbose: Afficher les détails

    Returns:
        dict: Résultats et métriques
    """
    console.print(Panel(
        "[bold blue]RestoFlow MVP - Test Runner[/bold blue]",
        border_style="blue"
    ))

    # Charger le dataset
    console.print(f"\n[cyan]Chargement du dataset:[/cyan] {dataset_path}")
    dataset = load_dataset(dataset_path)

    # Filtrer par catégorie si spécifié
    if category:
        dataset = [t for t in dataset if t["category"] == category]
        console.print(f"[dim]Filtré par catégorie: {category}[/dim]")

    # Limiter si spécifié
    if limit:
        dataset = dataset[:limit]

    console.print(f"[green]✓[/green] {len(dataset)} tests chargés\n")

    # Initialiser l'agent
    console.print("[cyan]Initialisation de l'agent...[/cyan]")
    try:
        # Réinitialiser la DB
        from scripts.setup_database import setup_database
        setup_database(verify=False)

        agent = RestoFlowAgent()
        console.print(f"[green]✓[/green] Agent initialisé avec modèle: {agent.model}\n")
    except Exception as e:
        console.print(f"[red]Erreur d'initialisation:[/red] {e}")
        return {"error": str(e)}

    # Exécuter les tests
    results = []
    errors = []

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        console=console
    ) as progress:
        task = progress.add_task("Tests en cours...", total=len(dataset))

        for i, test_case in enumerate(dataset):
            try:
                # Effacer l'historique entre les tests
                agent.clear_history()

                # Exécuter la requête
                agent_result = agent.process_query(test_case["input"])

                # Évaluer le résultat
                eval_result = evaluate_result(test_case, agent_result)
                results.append(eval_result)

                if verbose:
                    status = "[green]✓[/green]" if eval_result["success"] else "[red]✗[/red]"
                    console.print(f"{status} {eval_result['test_id']}: {eval_result['success_type']}")

            except Exception as e:
                errors.append({
                    "test_id": test_case["test_id"],
                    "error": str(e)
                })
                results.append({
                    "test_id": test_case["test_id"],
                    "category": test_case["category"],
                    "input": test_case["input"],
                    "language": test_case["language"],
                    "success": False,
                    "success_type": "error",
                    "errors": [str(e)],
                    "inference_time_ms": 0,
                    "execution_time_ms": 0,
                    "total_time_ms": 0,
                    "tokens_used": 0
                })

            progress.update(task, advance=1)

    # Calculer les métriques
    metrics = calculate_metrics(results)

    # Sauvegarder les résultats
    results_path = save_results(results, output_dir)
    console.print(f"\n[green]✓[/green] Résultats sauvegardés: {results_path}")

    # Générer le rapport
    report_path = generate_report(metrics, f"{output_dir}/benchmark_report.md")
    console.print(f"[green]✓[/green] Rapport généré: {report_path}")

    # Afficher le résumé
    display_summary(metrics, errors)

    return {
        "results": results,
        "metrics": metrics,
        "errors": errors,
        "results_path": results_path,
        "report_path": report_path
    }


def display_summary(metrics: dict, errors: list):
    """Affiche un résumé des résultats"""
    console.print("\n" + "=" * 60)
    console.print("[bold]RÉSUMÉ DES TESTS[/bold]")
    console.print("=" * 60 + "\n")

    # Tableau global
    table = Table(title="Résultats globaux")
    table.add_column("Métrique", style="cyan")
    table.add_column("Valeur", style="magenta")

    table.add_row("Total tests", str(metrics.get("total", 0)))
    table.add_row("Succès", f"[green]{metrics.get('successful', 0)}[/green]")
    table.add_row("Partiels", f"[yellow]{metrics.get('partial', 0)}[/yellow]")
    table.add_row("Échecs", f"[red]{metrics.get('failed', 0)}[/red]")
    table.add_row("Accuracy", f"[bold]{metrics.get('accuracy', 0):.1f}%[/bold]")

    console.print(table)

    # Par catégorie
    if metrics.get("by_category"):
        cat_table = Table(title="\nPar catégorie")
        cat_table.add_column("Catégorie", style="cyan")
        cat_table.add_column("Total")
        cat_table.add_column("Succès")
        cat_table.add_column("Accuracy")

        for cat, data in metrics["by_category"].items():
            acc = data["accuracy"]
            acc_style = "green" if acc >= 75 else "yellow" if acc >= 60 else "red"
            cat_table.add_row(
                cat,
                str(data["total"]),
                str(data["success"]),
                f"[{acc_style}]{acc:.1f}%[/{acc_style}]"
            )

        console.print(cat_table)

    # Par langue
    if metrics.get("by_language"):
        lang_table = Table(title="\nPar langue")
        lang_table.add_column("Langue", style="cyan")
        lang_table.add_column("Total")
        lang_table.add_column("Succès")
        lang_table.add_column("Accuracy")

        for lang, data in metrics["by_language"].items():
            acc = data["accuracy"]
            acc_style = "green" if acc >= 75 else "yellow" if acc >= 60 else "red"
            lang_table.add_row(
                lang,
                str(data["total"]),
                str(data["success"]),
                f"[{acc_style}]{acc:.1f}%[/{acc_style}]"
            )

        console.print(lang_table)

    # Latences
    latency = metrics.get("latency", {})
    if latency:
        lat_table = Table(title="\nLatences")
        lat_table.add_column("Métrique", style="cyan")
        lat_table.add_column("Valeur", style="magenta")

        lat_table.add_row("Inference (avg)", f"{latency.get('inference_avg_ms', 0):.1f} ms")
        lat_table.add_row("Inference (P95)", f"{latency.get('inference_p95_ms', 0):.1f} ms")
        lat_table.add_row("Total (avg)", f"{latency.get('total_avg_ms', 0):.1f} ms")
        lat_table.add_row("Total (P95)", f"{latency.get('total_p95_ms', 0):.1f} ms")

        console.print(lat_table)

    # Critères de succès
    console.print("\n[bold]Critères de succès:[/bold]")
    accuracy = metrics.get("accuracy", 0)
    p95 = latency.get("total_p95_ms", 0) if latency else 0

    if accuracy >= 75:
        console.print(f"  [green]✓[/green] Accuracy >75%: {accuracy:.1f}%")
    else:
        console.print(f"  [red]✗[/red] Accuracy >75%: {accuracy:.1f}%")

    if p95 < 500:
        console.print(f"  [green]✓[/green] Latence P95 <500ms: {p95:.1f}ms")
    else:
        console.print(f"  [red]✗[/red] Latence P95 <500ms: {p95:.1f}ms")

    # Erreurs
    if errors:
        console.print(f"\n[red]Erreurs ({len(errors)}):[/red]")
        for err in errors[:5]:
            console.print(f"  - {err['test_id']}: {err['error']}")
        if len(errors) > 5:
            console.print(f"  ... et {len(errors) - 5} autres erreurs")


def main():
    parser = argparse.ArgumentParser(description="Run RestoFlow MVP tests")
    parser.add_argument("--dataset", type=str, default="data/test_dataset.json",
                        help="Path to test dataset")
    parser.add_argument("--output", type=str, default="results",
                        help="Output directory")
    parser.add_argument("--limit", type=int, default=None,
                        help="Max number of tests to run")
    parser.add_argument("--category", type=str, default=None,
                        help="Test category to run")
    parser.add_argument("--verbose", action="store_true",
                        help="Verbose output")

    args = parser.parse_args()
    run_tests(
        dataset_path=args.dataset,
        output_dir=args.output,
        limit=args.limit,
        category=args.category,
        verbose=args.verbose
    )


if __name__ == "__main__":
    main()
