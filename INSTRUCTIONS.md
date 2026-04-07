# Instructions de Compilation et Utilisation

## Compilation

### Linux / WSL
```bash
make all
```

### Windows (Developer Command Prompt for VS 2022)
```cmd
nvcc -arch=sm_86 -Iinclude -I"C:\opencv\build\include" src\boxblur.cu src\gaussian.cu src\sobel.cu src\laplacian_gaussian.cu src\utils.cu src\timing.cpp src\main.cpp -o filter_app.exe -L"C:\opencv\build\x64\vc16\lib" -lopencv_world480
```

## Utilisation

### Appliquer un filtre
```bash
./filter_app images/test.jpg boxblur
./filter_app images/test.jpg gaussian
./filter_app images/test.jpg sobel
./filter_app images/test.jpg laplacian_gaussian
```

### Lancer les benchmarks
```bash
./benchmark images/test.jpg
```

### Générer les graphiques
```bash
cd benchmarks
python3 generate_plots.py
```

## Structure des Résultats

- Images filtrées : `results/`
- Données de benchmark : `benchmarks/results.csv`
- Graphiques : `benchmarks/performance_analysis.png`

## Prérequis

- CUDA Toolkit 11.0+
- OpenCV 4.x
- GPU NVIDIA compute capability 6.0+
- Python 3.x (pour les graphiques)

## Problèmes Connus

Si vous rencontrez l'erreur `cudafe++' died with status 0xC0000005` sur Windows, utilisez WSL Ubuntu pour compiler le projet.
