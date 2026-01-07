"""Utility functions for RestoFlow MVP"""

import json
import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

load_dotenv()


def setup_logging(level: str = None) -> logging.Logger:
    """
    Configure le logging pour l'application.

    Args:
        level: Niveau de log (DEBUG, INFO, WARNING, ERROR)

    Returns:
        Logger configuré
    """
    level = level or os.getenv("LOG_LEVEL", "INFO")

    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )

    return logging.getLogger("restoflow")


def detect_language(text: str) -> str:
    """
    Détecte la langue d'un texte (heuristique simple).

    Args:
        text: Texte à analyser

    Returns:
        str: Code langue ("fr", "ar", "en", "mixed")
    """
    text_lower = text.lower()

    # Mots clés arabe dialectal (darija)
    arabic_keywords = [
        "bghat", "zid", "bghit", "chhal", "kifach", "wach",
        "jouj", "tleta", "rbaa", "khamsa", "setta", "sbaa",
        "tabla", "l", "f", "mashi", "wakha", "safi"
    ]

    # Mots clés français
    french_keywords = [
        "table", "ajoute", "commande", "menu", "prix", "vérifie",
        "statut", "cuisine", "stock", "boissons", "plats", "entrées",
        "combien", "est-ce", "quoi", "libre", "occupée"
    ]

    # Mots clés anglais
    english_keywords = [
        "add", "order", "check", "table", "menu", "price",
        "status", "kitchen", "inventory", "how", "what", "is", "the"
    ]

    # Compter les occurrences
    ar_count = sum(1 for kw in arabic_keywords if kw in text_lower)
    fr_count = sum(1 for kw in french_keywords if kw in text_lower)
    en_count = sum(1 for kw in english_keywords if kw in text_lower)

    total = ar_count + fr_count + en_count

    if total == 0:
        return "fr"  # Défaut

    # Déterminer la langue dominante
    if ar_count > 0 and (fr_count > 0 or en_count > 0):
        return "mixed"
    elif ar_count >= fr_count and ar_count >= en_count:
        return "ar"
    elif en_count >= fr_count:
        return "en"
    else:
        return "fr"


def normalize_item_name(name: str) -> str:
    """
    Normalise le nom d'un plat pour la recherche.

    Args:
        name: Nom du plat

    Returns:
        str: Nom normalisé
    """
    # Mappings courants
    mappings = {
        "pizza": "Pizza margherita",
        "tajine": "Tajine poulet",
        "tajine djaj": "Tajine poulet",
        "tajine poulet": "Tajine poulet",
        "couscous": "Couscous royal",
        "thé": "Thé à la menthe",
        "the": "Thé à la menthe",
        "atay": "Thé à la menthe",
        "café": "Café",
        "cafe": "Café",
        "kahwa": "Café",
        "jus": "Jus d'orange frais",
        "harira": "Harira",
        "briouate": "Briouates",
        "briouates": "Briouates",
        "pastilla": "Pastilla",
        "brochettes": "Brochettes mixtes",
    }

    name_lower = name.lower().strip()
    return mappings.get(name_lower, name)


def format_duration(ms: float) -> str:
    """
    Formate une durée en millisecondes.

    Args:
        ms: Durée en millisecondes

    Returns:
        str: Durée formatée
    """
    if ms < 1000:
        return f"{ms:.1f}ms"
    elif ms < 60000:
        return f"{ms/1000:.2f}s"
    else:
        return f"{ms/60000:.1f}min"


def save_results(results: list, output_dir: str = "results") -> str:
    """
    Sauvegarde les résultats de test en JSON.

    Args:
        results: Liste des résultats
        output_dir: Dossier de sortie

    Returns:
        str: Chemin du fichier créé
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{output_dir}/test_results_{timestamp}.json"

    with open(filename, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    return filename


def load_test_dataset(path: str = "data/test_dataset.json") -> list:
    """
    Charge le dataset de test.

    Args:
        path: Chemin vers le fichier JSON

    Returns:
        list: Liste des cas de test
    """
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def calculate_metrics(results: list) -> dict:
    """
    Calcule les métriques à partir des résultats.

    Args:
        results: Liste des résultats de test

    Returns:
        dict: Métriques calculées
    """
    if not results:
        return {}

    total = len(results)
    successful = sum(1 for r in results if r.get("success"))
    partial = sum(1 for r in results if r.get("success_type") == "partial")
    failed = total - successful

    # Par catégorie
    by_category = {}
    for r in results:
        cat = r.get("category", "unknown")
        if cat not in by_category:
            by_category[cat] = {"total": 0, "success": 0}
        by_category[cat]["total"] += 1
        if r.get("success"):
            by_category[cat]["success"] += 1

    # Par langue
    by_language = {}
    for r in results:
        lang = r.get("language", "unknown")
        if lang not in by_language:
            by_language[lang] = {"total": 0, "success": 0}
        by_language[lang]["total"] += 1
        if r.get("success"):
            by_language[lang]["success"] += 1

    # Latences
    inference_times = [r["inference_time_ms"] for r in results if "inference_time_ms" in r]
    execution_times = [r["execution_time_ms"] for r in results if "execution_time_ms" in r]
    total_times = [r["total_time_ms"] for r in results if "total_time_ms" in r]

    return {
        "total": total,
        "successful": successful,
        "partial": partial,
        "failed": failed,
        "accuracy": successful / total * 100 if total > 0 else 0,
        "by_category": {
            cat: {
                **data,
                "accuracy": data["success"] / data["total"] * 100 if data["total"] > 0 else 0
            }
            for cat, data in by_category.items()
        },
        "by_language": {
            lang: {
                **data,
                "accuracy": data["success"] / data["total"] * 100 if data["total"] > 0 else 0
            }
            for lang, data in by_language.items()
        },
        "latency": {
            "inference_avg_ms": sum(inference_times) / len(inference_times) if inference_times else 0,
            "inference_p95_ms": sorted(inference_times)[int(len(inference_times) * 0.95)] if len(inference_times) > 20 else max(inference_times) if inference_times else 0,
            "execution_avg_ms": sum(execution_times) / len(execution_times) if execution_times else 0,
            "total_avg_ms": sum(total_times) / len(total_times) if total_times else 0,
            "total_p95_ms": sorted(total_times)[int(len(total_times) * 0.95)] if len(total_times) > 20 else max(total_times) if total_times else 0,
        }
    }


def generate_report(metrics: dict, output_path: str = "results/benchmark_report.md") -> str:
    """
    Génère un rapport Markdown à partir des métriques.

    Args:
        metrics: Dictionnaire de métriques
        output_path: Chemin du fichier de sortie

    Returns:
        str: Chemin du rapport généré
    """
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    lines = [
        "# Rapport de Benchmark - RestoFlow MVP",
        "",
        f"**Date:** {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        "",
        "---",
        "",
        "## Résumé global",
        "",
        f"- **Total tests:** {metrics.get('total', 0)}",
        f"- **Réussites:** {metrics.get('successful', 0)}",
        f"- **Échecs:** {metrics.get('failed', 0)}",
        f"- **Accuracy:** {metrics.get('accuracy', 0):.1f}%",
        "",
        "---",
        "",
        "## Par catégorie",
        "",
        "| Catégorie | Total | Succès | Accuracy |",
        "|-----------|-------|--------|----------|",
    ]

    for cat, data in metrics.get("by_category", {}).items():
        lines.append(
            f"| {cat} | {data['total']} | {data['success']} | {data['accuracy']:.1f}% |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## Par langue",
        "",
        "| Langue | Total | Succès | Accuracy |",
        "|--------|-------|--------|----------|",
    ])

    for lang, data in metrics.get("by_language", {}).items():
        lines.append(
            f"| {lang} | {data['total']} | {data['success']} | {data['accuracy']:.1f}% |"
        )

    latency = metrics.get("latency", {})
    lines.extend([
        "",
        "---",
        "",
        "## Latences",
        "",
        f"- **Inference (avg):** {latency.get('inference_avg_ms', 0):.1f} ms",
        f"- **Inference (P95):** {latency.get('inference_p95_ms', 0):.1f} ms",
        f"- **Exécution (avg):** {latency.get('execution_avg_ms', 0):.1f} ms",
        f"- **Total (avg):** {latency.get('total_avg_ms', 0):.1f} ms",
        f"- **Total (P95):** {latency.get('total_p95_ms', 0):.1f} ms",
        "",
        "---",
        "",
        "## Critères de succès",
        "",
    ])

    # Évaluer les critères
    accuracy = metrics.get("accuracy", 0)
    p95 = latency.get("total_p95_ms", 0)

    lines.append(f"- [{'x' if accuracy >= 75 else ' '}] Accuracy >75% ({accuracy:.1f}%)")
    lines.append(f"- [{'x' if p95 < 500 else ' '}] Latence P95 <500ms ({p95:.1f}ms)")

    content = "\n".join(lines)

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(content)

    return output_path
