# 3D GD&T Studio – Toleranzanalyse & Zonen-Visualisierung

Modulare **Web-App** (`webapp/`, Vite + TypeScript + Three.js + OpenCascade-WASM `occt-import-js`) sowie ergänzende **Python-Desktop-Anwendung** (`src/`) zur normkonformen 3D-Form- und Lagetoleranzanalyse nach **DIN EN ISO 1101 / 5459**.

## Web-App starten (`webapp/`)

```bash
cd webapp
npm install          # kopiert automatisch occt-import-js.wasm nach public/
npm run dev          # lokaler Dev-Server mit Hot-Reload
npm test             # Vitest Unit-Tests (inkl. echtem OpenCascade-WASM STEP-Import)
npm run build        # Produktions-Build für GitHub Pages (webapp/dist/)
npm run build:preview # Einzeldatei-HTML-Vorschau ohne externe Abhängigkeiten
```

### Automatisches GitHub-Pages-Deployment

Der Workflow [`.github/workflows/deploy-pages.yml`](.github/workflows/deploy-pages.yml) testet und baut `webapp/dist` bei jedem Push auf `main` automatisch. Auf GitHub genügt unter **Settings → Pages → Build and deployment → Source: GitHub Actions** einmalig zu aktivieren.

## Projektstruktur

```text
gdt-analyzer/
├── .github/workflows/
│   └── deploy-pages.yml             # Automatisches GitHub-Pages-Deployment der Web-App
├── webapp/                          # Haupt-Web-App (Vite + TypeScript + Three.js + OpenCascade-WASM)
│   ├── src/cad/                     # STEP-Import (WASM + ASCII-Fallback), B-Rep-Klassifikation, Referenzmodelle
│   ├── src/gdt/                     # DIN-Symbole, 6-DOF-Validator, Kombinierte Zone, ISO-5459-Kinematik, SDT-Solver
│   ├── src/viewer/                  # Three.js WebGL 3D-Viewport + 2D-DIN-HUD + Shift-Durchklick-Raycasting
│   ├── src/ui/                      # AppController (Dock-Panels, Kontextmenü, Inline-DIN-FCF, Playback-Leiste)
│   └── src/__tests__/               # Vitest-Testsuite
├── pyproject.toml                   # Python-Desktop-Packaging (src-Layout), pytest & ruff
├── requirements.txt                 # Direkte pip-Abhängigkeiten
├── data/
│   └── sample_models/
│       └── aufnahmestift.step       # Generiertes STEP-Referenzmodell (Bauteil 1)
├── scripts/
│   └── generate_test_pin.py         # Parametrische OCP-Erzeugung des Aufnahmestifts
├── src/
│   ├── cad/
│   │   └── step_loader.py           # STEP-Import, Grundkörper-Klassifikation, Triangulierung
│   ├── gdt/
│   │   ├── models.py                # Datenklassen (GeometricFeature, Datum, DRF, ToleranceSpec, ValidationResult)
│   │   ├── dof_validator.py         # ISO-5459 / TTRS 6-DOF-Unterraum-Engine & Gatekeeper
│   │   └── zone_generator.py        # Bedingte 3D-Toleranzzonen-Erzeugung (PyVista)
│   ├── solver/
│   │   └── sdt_solver.py            # Small Displacement Torsors (Worst-Case, Monte-Carlo, Sensitivität, Goldene Regel)
│   └── ui/
│       ├── main_window.py           # PySide6-Hauptfenster & CLI-Einstiegspunkt
│       ├── viewport_3d.py           # PyVistaQt-3D-Viewer mit Face-Picking, Hilfsgeometrie & Zonen
│       ├── feature_tree.py          # B-Rep-Flächenbaum (analytisch vs. gesperrt)
│       ├── properties_panel.py      # Analytische Parameter & TTRS-Invarianzanzeige
│       ├── gdt_panel.py             # DRF-Editor, Live-DOF-Validierung & Zonen-Überhöhung
│       └── solver_panel.py          # SDT-Solver-Steuerung, Goldene Regel & Sensitivitätstabelle
└── tests/
    ├── test_generate_test_pin.py    # STEP-Generator- & Modell-Tests
    ├── test_step_loader.py          # CAD-Zerlegungs- & Triangulierungstests
    ├── test_dof_validator.py        # ISO-5459 / TTRS-Validierungstests (eindeutig vs. unterbestimmt)
    ├── test_zone_generator.py       # Gatekeeper- & 3D-Zonen-Tests
    ├── test_sdt_solver.py           # SDT-Worst-Case-, Monte-Carlo- & Kegelkontakt-Tests
    ├── test_ui_milestone1.py        # GUI-Tests (STEP-Import, Picking, Sperrflächen)
    └── test_ui_full.py              # End-to-End-GUI-Tests (DRF, Zonen, SDT-Solver)
```

## Einrichtung

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Anwendung starten

```bash
# Test-Geometrie (Aufnahmestift) neu erzeugen
python scripts/generate_test_pin.py

# Desktop-Anwendung starten (leer)
gdt-analyzer

# Direkt mit Aufnahmestift + Bezugssystem + 3D-Toleranzzonen + SDT-Auswertung starten
gdt-analyzer --demo
```

## Tests & Linting

```bash
pytest -v
# (Auf Linux ohne Display: xvfb-run -a pytest -v)
ruff check src scripts tests
```
