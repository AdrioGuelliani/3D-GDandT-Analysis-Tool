# Projekt-Kontext & Übergabe (`GD&T Studio 3D`)

Dieses Dokument fasst alle bisherigen Architektur- und UX-Entscheidungen zusammen, sodass ein neuer Chat mit verbundenem GitHub-Repository (`AdrioGuelliani/Toleranzen`) ohne Wissensverlust direkt weiterarbeiten kann.

## 1. Projektziel & Strategie
- **Hauptanwendung**: Modulare **Web-App** in `webapp/` (**Vite + TypeScript + Vanilla CSS + Three.js + OpenCascade-WASM `occt-import-js`**), direkt über **GitHub Pages** (`.github/workflows/deploy-pages.yml`) nutzbar.
- **Python-Desktop-App**: Bestehende PySide6/PyVista/OCP-Anwendung unter `src/` bleibt parallel intakt (`33/33` pytest bestanden), falls später wieder zu einer nativen Desktop-App gewechselt werden soll.

## 2. Bereits umgesetzte Kernfunktionen (`webapp/`)
1. **STEP-Import & B-Rep-Klassifikation (`webapp/src/cad/`)**
   - `stepLoader.ts`: Primär **OpenCascade-WASM (`occt-import-js`)** für beliebige `.step`/`.stp`-Teile & Baugruppen, plus reiner TypeScript **STEP-ASCII-Fallback** (Ebenen, Zylinder, Kegel inkl. `SURFACE_CURVE`).
   - `featureClassifier.ts`: Analytische Klassifikation in `plane`, `cylinder`, `cone`, `sphere`, `freeform` (gesperrt) sowie automatische Erzeugung abgeleiteter **DIN ISO 128-24 Mittellinien** (`A001`, `A002`, …).
   - `sampleModels.ts`: 3 Referenzmodelle (*Einfacher Zylinder ⌀20×40*, *Aufnahmestift mit Koaxialität & 45°-Fase*, *Flansch + Buchse 2-Teile-Baugruppe*).

2. **GD&T-Regelwerk & Mathematik (`webapp/src/gdt/`)**
   - `dofValidator.ts`: 6-DOF Gram-Schmidt-Validator (`analyzeDrf`), normkonforme Prüfung (`validateTolerance`), Bezugs-Formwarnungen (`getDatumFormIssues`) sowie **kontextsensitive Toleranzarten** (`getToleranceCompatibility`): unzulässige Arten werden ausgegraut & gesperrt; `◎ Koaxialität` und `∠ Neigung` schalten sich dynamisch bei koaxialen Zylindern / Kegeln / schrägen Flächen frei.
   - `combinedEnvelope.ts`: **Kombinierte 3D-Toleranzzone (`∑ Kombinierte Zone`)** – berechnet Worst-Case & RSS über die Bezugskette (Ebenenzone & echte 3D-Kegelstumpf-Aufweitung bei kippendem Bezug).
   - `kinematics.ts`: **Asymmetrische 3D-Formverformung** (streng `< 1,0` innerhalb aller aktiven Toleranzzonen) + **DIN EN ISO 5459 Bezugs-Ersatz** (`computeAssociatedPlaneDatum` über exakten 2D-Dual-Simplex-Algorithmus mit 3 Kontaktpunkten und 0 µm Durchdringung; `computeAssociatedAxisDatum` mit Hüll-/Pferchzylinder).
   - `sdtSolver.ts`: Small-Displacement-Torsor Monte-Carlo (`N = 4.000`) + Worst-Case + Grenzwert-Check + Histogramm.

3. **3D-Viewport & Interaktions-UX (`webapp/src/viewer/ThreeViewport.ts`, `webapp/src/ui/AppController.ts`)**
   - Orthografisch (Standard) & Perspektive, exakte ±90°-Ansichten ohne Gimbal-Lock, natürliche vertikale Drehung, RMB-Ziehen = Pan, Mausrad = Zoom, Standard-Cursor.
   - Automatischer 2D-Canvas-3D-Software-Fallback, falls WebGL in einem Browser/Iframe gesperrt ist.
   - **Rechtsklick** & **`Shift + Rechtsklick`** direkt auf 3D-Flächen und durch verdeckende Flächen hindurch auf die Mittellinie (`A001`) mit Tiefen-Umschaltern, Bezugszuweisung (`A`/`B`/`C`) und kontextsensitiven Toleranz-Buttons.
   - Inline-editierbare DIN EN ISO 1101 Toleranzrahmen (`[ ∥ | 0,030 | A ]`), Drag & Drop von Bezügen (`▲─[A]/[B]/[C]`) & STEP-Dateien, Blender-artige Playback-Leiste (`Space` = Play/Pause), dockbare Panels (`⋮⋮`, `⇄`, `▾`).

## 3. Verifizierte Tests & Befehle
- Web-App: `cd webapp && npm test` (`9/9` Vitest bestanden), `npm run build` (GitHub Pages), `npm run build:preview` (Einzeldatei-HTML).
- Python-App: `.venv/bin/pytest -q` (`33/33` bestanden).

## 4. Sinnvolle nächste Ausbaustufen (Backlog)
- Maximum-/Minimum-Material-Bedingung (`Ⓜ` MMC / `Ⓛ` LMC) mit Bonus-Toleranz.
- Lauf- & Gesamtlauftoleranzen (`↗`, `⌰`) sowie Linien-/Flächenprofil (`⌒`, `⌓`).
- Projekt-Export/Import als JSON & PDF/Report-Export der Toleranzanalyse.
- Baugruppen-Passungen & Kontaktketten (Mehrteil-Stackup über Fügeflächen).
