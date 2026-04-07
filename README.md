# Projet CUDA - Filtres de Convolution d'Images

Projet de programmation haute performance implémentant des filtres de convolution d'images avec CUDA.

## Description

Ce projet implémente 4 filtres de convolution avec des versions CPU et GPU optimisées :
- BoxBlur (flou par moyenne)
- Gaussian Blur (flou gaussien)
- Sobel (détection de contours)
- Laplacian of Gaussian (détection de bords)

Chaque filtre est implémenté en 3 versions :
- CPU (version séquentielle de référence)
- GPU (parallélisation CUDA basique)
- GPU Optimisé (avec shared memory et constant memory)

## Structure du Projet

```
projet_cuda_final/
├── src/
│   ├── boxblur.cu
│   ├── gaussian.cu
│   ├── sobel.cu
│   ├── laplacian_gaussian.cu
│   ├── utils.cu
│   ├── timing.cpp
│   ├── main.cpp
│   └── benchmark.cpp
├── include/
│   ├── filters.h
│   └── timing.h
├── images/
├── results/
├── benchmarks/
├── Makefile
└── README.md
```

## Prérequis

- CUDA Toolkit (version 11.0 ou supérieure)
- OpenCV (version 4.x)
- Compilateur C++ compatible CUDA (g++ ou MSVC)
- GPU NVIDIA avec compute capability 6.0 ou supérieure

## Compilation

### Linux / WSL
```bash
make all
```

### Windows (Developer Command Prompt)
```cmd
nvcc -arch=sm_86 -Iinclude -I"C:\opencv\build\include" src\*.cu src\*.cpp -o filter_app.exe -L"C:\opencv\build\x64\vc16\lib" -lopencv_world480
```

## Utilisation

### Application principale
```bash
./filter_app <image_input> <filtre>
```

Filtres disponibles : `boxblur`, `gaussian`, `sobel`, `laplacian_gaussian`

Exemple :
```bash
./filter_app images/test.jpg boxblur
```

### Benchmarking
```bash
./benchmark images/test.jpg
```

## Optimisations Implémentées

### Shared Memory
Utilisée dans tous les filtres pour réduire les accès à la mémoire globale.
Les données sont chargées en mémoire partagée par bloc de threads.

### Constant Memory
Les noyaux de convolution sont stockés en mémoire constante pour un accès rapide.

### Coalescence Mémoire
Les accès mémoire sont organisés pour maximiser la bande passante.

### Configuration Optimale
Blocs de 16×16 threads pour un bon équilibre entre occupancy et ressources partagées.

## Résultats Attendus

Les speedups GPU Optimisé vs CPU varient entre 15x et 100x selon :
- La taille de l'image
- La complexité du filtre
- L'architecture du GPU

## Difficultés Rencontrées

- Incompatibilité CUDA 13.2 avec certaines configurations Windows (bug cudafe++)
- Driver CUDA dans WSL incompatible avec CUDA 13.2
- Solution : compilation réussie dans WSL Ubuntu

## Auteur

Projet réalisé dans le cadre du cours de Programmation Haute Performance.
