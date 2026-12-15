"""Unified 25-species (5 genera x 5 species) IOC taxonomy registry for bioacoustic-gnn."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SpeciesInfo:
    """Metadata for one target bird species class."""

    idx: int
    scientific_name: str
    russian_name: str
    genus: str
    genus_idx: int
    genus_russian: str
    is_rare: bool = False

    @property
    def dirname(self) -> str:
        """Canonical lowercase directory name, e.g. 'strix_nebulosa'."""
        return self.scientific_name.strip().lower().replace(" ", "_")

    @property
    def short_name(self) -> str:
        """Compact label for plots/tables, e.g. 'S. nebulosa'."""
        parts = self.scientific_name.split()
        if len(parts) >= 2:
            return f"{parts[0][0]}. {parts[1]}"
        return self.scientific_name


GENERA: tuple[str, ...] = (
    "Strix",
    "Phylloscopus",
    "Turdus",
    "Poecile",
    "Emberiza",
)

GENUS_RUSSIAN: dict[str, str] = {
    "Strix": "Неясыти",
    "Phylloscopus": "Пеночки",
    "Turdus": "Дрозды",
    "Poecile": "Гаички",
    "Emberiza": "Овсянки",
}

TAXONOMY: tuple[SpeciesInfo, ...] = (
    # Genus 0: Strix (Неясыти)
    SpeciesInfo(0, "Strix nebulosa", "Бородатая неясыть", "Strix", 0, "Неясыти", is_rare=True),
    SpeciesInfo(1, "Strix aluco", "Серая неясыть", "Strix", 0, "Неясыти", is_rare=False),
    SpeciesInfo(2, "Strix uralensis", "Длиннохвостая неясыть", "Strix", 0, "Неясыти", is_rare=True),
    SpeciesInfo(3, "Strix varia", "Пёстрая неясыть", "Strix", 0, "Неясыти", is_rare=False),
    SpeciesInfo(4, "Strix leptogrammica", "Малайская неясыть", "Strix", 0, "Неясыти", is_rare=True),
    # Genus 1: Phylloscopus (Пеночки)
    SpeciesInfo(5, "Phylloscopus collybita", "Пеночка-теньковка", "Phylloscopus", 1, "Пеночки", is_rare=False),
    SpeciesInfo(6, "Phylloscopus trochilus", "Пеночка-весничка", "Phylloscopus", 1, "Пеночки", is_rare=False),
    SpeciesInfo(7, "Phylloscopus sibilatrix", "Пеночка-трещотка", "Phylloscopus", 1, "Пеночки", is_rare=False),
    SpeciesInfo(8, "Phylloscopus trochiloides", "Зелёная пеночка", "Phylloscopus", 1, "Пеночки", is_rare=False),
    SpeciesInfo(9, "Phylloscopus inornatus", "Пеночка-зарничка", "Phylloscopus", 1, "Пеночки", is_rare=False),
    # Genus 2: Turdus (Дрозды)
    SpeciesInfo(10, "Turdus merula", "Чёрный дрозд", "Turdus", 2, "Дрозды", is_rare=False),
    SpeciesInfo(11, "Turdus philomelos", "Певчий дрозд", "Turdus", 2, "Дрозды", is_rare=False),
    SpeciesInfo(12, "Turdus iliacus", "Белобровик", "Turdus", 2, "Дрозды", is_rare=False),
    SpeciesInfo(13, "Turdus pilaris", "Рябинник", "Turdus", 2, "Дрозды", is_rare=False),
    SpeciesInfo(14, "Turdus viscivorus", "Деряба", "Turdus", 2, "Дрозды", is_rare=False),
    # Genus 3: Poecile (Гаички)
    SpeciesInfo(15, "Poecile montanus", "Буроголовая гаичка", "Poecile", 3, "Гаички", is_rare=False),
    SpeciesInfo(16, "Poecile palustris", "Черноголовая гаичка", "Poecile", 3, "Гаички", is_rare=False),
    SpeciesInfo(17, "Poecile cinctus", "Сероголовая гаичка", "Poecile", 3, "Гаички", is_rare=True),
    SpeciesInfo(18, "Poecile atricapillus", "Черношапочная гаичка", "Poecile", 3, "Гаички", is_rare=False),
    SpeciesInfo(19, "Poecile lugubris", "Средиземноморская гаичка", "Poecile", 3, "Гаички", is_rare=True),
    # Genus 4: Emberiza (Овсянки)
    SpeciesInfo(20, "Emberiza citrinella", "Обыкновенная овсянка", "Emberiza", 4, "Овсянки", is_rare=False),
    SpeciesInfo(21, "Emberiza schoeniclus", "Камышовая овсянка", "Emberiza", 4, "Овсянки", is_rare=False),
    SpeciesInfo(22, "Emberiza calandra", "Просянка", "Emberiza", 4, "Овсянки", is_rare=False),
    SpeciesInfo(23, "Emberiza hortulana", "Садовая овсянка", "Emberiza", 4, "Овсянки", is_rare=False),
    SpeciesInfo(24, "Emberiza pusilla", "Овсянка-крошка", "Emberiza", 4, "Овсянки", is_rare=True),
)

NUM_CLASSES: int = len(TAXONOMY)
NUM_GENERA: int = len(GENERA)

SPECIES: list[str] = [sp.scientific_name for sp in TAXONOMY]
SPECIES_TO_LABEL: dict[str, int] = {sp.scientific_name: sp.idx for sp in TAXONOMY}
DIRNAME_TO_LABEL: dict[str, int] = {sp.dirname: sp.idx for sp in TAXONOMY}
SPECIES_TO_GENUS_IDX: dict[str, int] = {sp.scientific_name: sp.genus_idx for sp in TAXONOMY}
LABEL_TO_GENUS_IDX: dict[int, int] = {sp.idx: sp.genus_idx for sp in TAXONOMY}
RARE_SPECIES_INDICES: tuple[int, ...] = tuple(sp.idx for sp in TAXONOMY if sp.is_rare)


def species_dirname(species: str) -> str:
    """Convert scientific name to canonical lowercase folder name."""
    return species.strip().lower().replace(" ", "_")


def short_species_name(species: str) -> str:
    """Return compact 'G. species' name for matrix ticks and logs."""
    parts = species.strip().split()
    if len(parts) >= 2:
        return f"{parts[0][0]}. {parts[1]}"
    return species
