import csv
import math
from pathlib import Path
import matplotlib.pyplot as plt

# Racine du projet
ROOT_PATH = Path(__file__).resolve().parent.parent

# Emplacement des résultats
RESULTS_PATH = ROOT_PATH / "results" / "analysis" / "analysis.csv"

# Emplacement des graphiques
PLOTS_PATH = ROOT_PATH / "plots"
PLOTS_PATH.mkdir(parents=True, exist_ok=True)

MODELS = [
    "camembert_base",
    "camembert_large",
    "flaubert_base",
    "flaubert_large",
]

REPRESENTATIONS = ["word", "subtoken"]

POPULATIONS = ["short", "medium", "long", "global"]

COSINE_POPULATIONS = [
    "short-short",
    "short-medium",
    "short-long",
    "medium-medium",
    "medium-long",
    "long-long",
    "global",
]

COLORS = {
    "short": "tab:blue",
    "medium": "tab:orange",
    "long": "tab:green",
    "short-short": "tab:blue",
    "short-medium": "tab:orange",
    "short-long": "tab:green",
    "medium-medium": "tab:red",
    "medium-long": "tab:purple",
    "long-long": "tab:brown",
    "global": "black",
}



def filter_results(
    results: list[dict],
    model: str = None,
    metric: str = None,
    representation: str = None,
    population: str = None,
    centered: bool = None,
) -> list[dict]:
    """
    Filtre les observations selon les paramètres fournis.
    Les paramètres laissés à None ne sont pas filtrés.
    """

    filtered = [
        row for row in results
        if (model is None or row["model"] == model)
        and (metric is None or row["metric"] == metric)
        and (representation is None or row["representation"] == representation)
        and (population is None or row["population"] == population)
        and (centered is None or row["centered"] == centered)
    ]

    return filtered

def get_layer_values(results: list[dict]) -> tuple[list[int], list[float]]:
    """
    Extrait les numéros de couche et les valeurs associées,
    en les triant par ordre croissant de couche.
    """

    sorted_results = sorted(
        results,
        key=lambda row: row["layer"]
    )

    layers = [row["layer"] for row in sorted_results]
    values = [row["value"] for row in sorted_results]

    return layers, values

def load_results() -> list[dict]:
    """
    Charge les résultats du CSV et vérifie leur structure.
    Retourne une liste de dictionnaires.
    """

    # Colonnes obligatoires dans le CSV
    required_columns = {
        "model",
        "layer",
        "representation",
        "metric",
        "population",
        "centered",
        "value",
    }

    # Vérification de l'existence du fichier
    if not RESULTS_PATH.is_file():
        raise FileNotFoundError(
            f"Fichier de résultats introuvable : {RESULTS_PATH}"
        )

    results = []

    # Ouverture du CSV
    with RESULTS_PATH.open(
        mode="r",
        encoding="utf-8",
        newline=""
    ) as file:

        reader = csv.DictReader(file)

        # Vérification des colonnes
        if reader.fieldnames is None:
            raise ValueError("Le fichier CSV est vide.")

        missing_columns = required_columns - set(reader.fieldnames)

        if missing_columns:
            raise ValueError(
                f"Colonnes manquantes dans le CSV : {missing_columns}"
            )

        # Lecture de chaque ligne
        for line_number, row in enumerate(reader, start=2):

            try:
                # Conversion des types
                row["layer"] = int(row["layer"])
                row["value"] = float(row["value"])

                if row["centered"] not in ("True", "False"):
                    raise ValueError("Valeur centered invalide")

                row["centered"] = row["centered"] == "True"

                # Vérification de la valeur numérique
                if not math.isfinite(row["value"]):
                    raise ValueError("Valeur numérique non finie")

                results.append(row)

            except (ValueError, TypeError) as error:
                raise ValueError(
                    f"Erreur à la ligne {line_number} : {error}"
                ) from error

    if not results:
        raise ValueError("Le CSV ne contient aucune donnée.")

    # Détection des doublons
    seen = set()

    for row in results:
        key = (
            row["model"],
            row["layer"],
            row["representation"],
            row["metric"],
            row["population"],
            row["centered"],
        )

        if key in seen:
            raise ValueError(f"Mesure dupliquée : {key}")

        seen.add(key)

    return results



def plot_metric(
    results: list[dict],
    metric: str,
    representation: str,
    populations: list[str],
    centered: bool,
    ylabel: str,
    output_name: str,
    sharey: bool,
    ylim: tuple,
) -> None:
    """
    Génère une figure pour une métrique donnée,
    avec un sous-graphique par modèle.
    """

    centering_label = (
        "centered" if centered else "uncentered"
    )

    fig, axes = plt.subplots(
        2, 2,
        figsize=(12, 8),
        sharex=False,
        sharey=sharey
    )

    fig.suptitle(
        f"{ylabel} - {representation} - {centering_label}",
        fontsize=14
    )

    legend_handles = {}

    for ax, model in zip(axes.flat, MODELS):

        for population in populations:

            data = filter_results(
                results,
                model=model,
                metric=metric,
                representation=representation,
                population=population,
                centered=centered
            )

            if not data:
                print(
                    f"Données manquantes : {model}, {metric}, "
                    f"{representation}, {population}, {centered}"
                )
                continue

            layers, values = get_layer_values(data)

            line, = ax.plot(
                layers,
                values,
                marker=".",
                color=COLORS[population],
                linestyle="--" if population == "global" else "-",
                label=population
            )

            legend_handles[population] = line

        ax.set_title(model)
        ax.set_xlabel("Couche")
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3)

        if metric == "cosine":
            ax.axhline(0, color="gray", alpha=0.5)

    # Définition des limites après le tracé de toutes les courbes
    for ax in axes.flat:
        ax.set_ylim(*ylim)

    if legend_handles:
        fig.legend(
            handles=list(legend_handles.values()),
            loc="lower center",
            ncol=4,
            fontsize=9
        )

    fig.tight_layout(rect=(0, 0.10, 1, 0.95))

    output_path = PLOTS_PATH / output_name

    fig.savefig(output_path, dpi=300)
    plt.close(fig)

    print(f"Graphique enregistré : {output_path}")







def plot_variance(results: list[dict]) -> None:

    for representation in REPRESENTATIONS:

        plot_metric(
            results=results,
            metric="variance",
            representation=representation,
            populations=POPULATIONS,
            centered=False,
            ylabel="Variance",
            output_name=f"variance_by_model_{representation}.png",
            sharey=False,
            ylim=(0, None)
        )



def plot_effective_rank(results: list[dict]) -> None:

    metrics = [
        "effective_rank",
        "effective_rank_normalized"
    ]

    max_rank = max(
        row["value"]
        for row in results
        if row["metric"] == "effective_rank"
    )

    for representation in REPRESENTATIONS:

        for metric in metrics:

            for centered in [False, True]:

                centering_label = (
                    "centered" if centered else "uncentered"
                )

                if metric == "effective_rank_normalized":
                    ylabel = "Rang effectif normalisé"
                    ylim = (0, 1)
                else:
                    ylabel = "Rang effectif"
                    ylim = (0, max_rank * 1.05)

                plot_metric(
                    results=results,
                    metric=metric,
                    representation=representation,
                    populations=POPULATIONS,
                    centered=centered,
                    ylabel=ylabel,
                    output_name=(
                        f"{metric}_{representation}_{centering_label}.png"
                    ),
                    sharey=True,
                    ylim=ylim
                )





def plot_cosine(results: list[dict]) -> None:

    for representation in REPRESENTATIONS:

        for centered in [False, True]:

            centering_label = (
                "centered" if centered else "uncentered"
            )

            plot_metric(
                results=results,
                metric="cosine",
                representation=representation,
                populations=COSINE_POPULATIONS,
                centered=centered,
                ylabel="Similarité cosinus",
                output_name=(
                    f"cosine_{representation}_{centering_label}.png"
                ),
                sharey=True,
                ylim=(-0.1, 0.1) if centered else (-1, 1)
            )




def main():
    results = load_results()

    print(f"{len(results)} observations chargées.")

    plot_variance(results)
    plot_effective_rank(results)
    plot_cosine(results)


if __name__ == "__main__":
    main()





