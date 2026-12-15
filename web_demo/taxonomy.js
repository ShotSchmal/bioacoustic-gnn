// Unified 25-species (5 genera x 5 species) taxonomy registry matching src/taxonomy.py.

export const GENERA = ["Strix", "Phylloscopus", "Turdus", "Poecile", "Emberiza"];

export const GENUS_RUSSIAN = {
  Strix: "Неясыти",
  Phylloscopus: "Пеночки",
  Turdus: "Дрозды",
  Poecile: "Гаички",
  Emberiza: "Овсянки",
};

export const TAXONOMY = [
  // Genus 0: Strix
  { idx: 0, scientific: "Strix nebulosa", russian: "Бородатая неясыть", genus: "Strix", genusIdx: 0, isRare: true },
  { idx: 1, scientific: "Strix aluco", russian: "Серая неясыть", genus: "Strix", genusIdx: 0, isRare: false },
  { idx: 2, scientific: "Strix uralensis", russian: "Длиннохвостая неясыть", genus: "Strix", genusIdx: 0, isRare: true },
  { idx: 3, scientific: "Strix varia", russian: "Пёстрая неясыть", genus: "Strix", genusIdx: 0, isRare: false },
  { idx: 4, scientific: "Strix leptogrammica", russian: "Малайская неясыть", genus: "Strix", genusIdx: 0, isRare: true },
  // Genus 1: Phylloscopus
  { idx: 5, scientific: "Phylloscopus collybita", russian: "Пеночка-теньковка", genus: "Phylloscopus", genusIdx: 1, isRare: false },
  { idx: 6, scientific: "Phylloscopus trochilus", russian: "Пеночка-весничка", genus: "Phylloscopus", genusIdx: 1, isRare: false },
  { idx: 7, scientific: "Phylloscopus sibilatrix", russian: "Пеночка-трещотка", genus: "Phylloscopus", genusIdx: 1, isRare: false },
  { idx: 8, scientific: "Phylloscopus trochiloides", russian: "Зелёная пеночка", genus: "Phylloscopus", genusIdx: 1, isRare: false },
  { idx: 9, scientific: "Phylloscopus inornatus", russian: "Пеночка-зарничка", genus: "Phylloscopus", genusIdx: 1, isRare: false },
  // Genus 2: Turdus
  { idx: 10, scientific: "Turdus merula", russian: "Чёрный дрозд", genus: "Turdus", genusIdx: 2, isRare: false },
  { idx: 11, scientific: "Turdus philomelos", russian: "Певчий дрозд", genus: "Turdus", genusIdx: 2, isRare: false },
  { idx: 12, scientific: "Turdus iliacus", russian: "Белобровик", genus: "Turdus", genusIdx: 2, isRare: false },
  { idx: 13, scientific: "Turdus pilaris", russian: "Рябинник", genus: "Turdus", genusIdx: 2, isRare: false },
  { idx: 14, scientific: "Turdus viscivorus", russian: "Деряба", genus: "Turdus", genusIdx: 2, isRare: false },
  // Genus 3: Poecile
  { idx: 15, scientific: "Poecile montanus", russian: "Буроголовая гаичка", genus: "Poecile", genusIdx: 3, isRare: false },
  { idx: 16, scientific: "Poecile palustris", russian: "Черноголовая гаичка", genus: "Poecile", genusIdx: 3, isRare: false },
  { idx: 17, scientific: "Poecile cinctus", russian: "Сероголовая гаичка", genus: "Poecile", genusIdx: 3, isRare: true },
  { idx: 18, scientific: "Poecile atricapillus", russian: "Черношапочная гаичка", genus: "Poecile", genusIdx: 3, isRare: false },
  { idx: 19, scientific: "Poecile lugubris", russian: "Средиземноморская гаичка", genus: "Poecile", genusIdx: 3, isRare: true },
  // Genus 4: Emberiza
  { idx: 20, scientific: "Emberiza citrinella", russian: "Обыкновенная овсянка", genus: "Emberiza", genusIdx: 4, isRare: false },
  { idx: 21, scientific: "Emberiza schoeniclus", russian: "Камышовая овсянка", genus: "Emberiza", genusIdx: 4, isRare: false },
  { idx: 22, scientific: "Emberiza calandra", russian: "Просянка", genus: "Emberiza", genusIdx: 4, isRare: false },
  { idx: 23, scientific: "Emberiza hortulana", russian: "Садовая овсянка", genus: "Emberiza", genusIdx: 4, isRare: false },
  { idx: 24, scientific: "Emberiza pusilla", russian: "Овсянка-крошка", genus: "Emberiza", genusIdx: 4, isRare: true },
];
